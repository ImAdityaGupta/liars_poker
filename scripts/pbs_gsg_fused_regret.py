"""Fused segmented CFR+ regret update; numerical equivalence is gated separately."""
import torch
import triton
import triton.language as tl
from scripts.pbs_gsg_search import GSGEngine


@triton.jit
def update_kernel(Q,P,R,Starts,Degrees,H:tl.constexpr,BH:tl.constexpr,BA:tl.constexpr):
    node=tl.program_id(0);h=tl.program_id(1)*BH+tl.arange(0,BH)
    start=tl.load(Starts+node);n=tl.load(Degrees+node)
    a=tl.arange(0,BA);idx=(start+a[:,None])*H+h[None,:]
    mask=(a[:,None]<n)&(h[None,:]<H)
    q=tl.load(Q+idx,mask,0.);p=tl.load(P+idx,mask,0.);r=tl.load(R+idx,mask,0.)
    anchor=tl.load(Q+start*H+h,h<H,0.)
    delta=q-anchor[None,:]
    mass=tl.sum(p,axis=0)
    average=tl.sum(delta*p,axis=0)/tl.maximum(mass,1.1754943508222875e-38)
    adv=delta-average[None,:]
    scale=tl.max(tl.abs(q),axis=0)
    adv=tl.where(tl.abs(adv)>9.5367431640625e-7*scale[None,:],adv,0.)
    newr=tl.where(mask,tl.maximum(r+adv,0.),0.)
    total=tl.sum(newr,axis=0)
    newp=tl.where(total[None,:]>0,newr/tl.maximum(total[None,:],1.1754943508222875e-38),1./n)
    tl.store(R+idx,newr,mask);tl.store(P+idx,newp,mask)


class FusedGSGEngine(GSGEngine):
    def __init__(self,*args,fused_hand_block=8,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.batch==1
        self.fused_hand_block=fused_hand_block;self.fused_layout=[]
        for seat in (0,1):
            nodes,counts=torch.unique_consecutive(self.tree.parents[seat],return_counts=True)
            starts=counts.cumsum(0)-counts
            self.fused_layout.append((starts,counts,triton.next_power_of_2(int(counts.max()))))

    def step(self,observer=None):
        tr=self.tree;t=self.counter+1
        for seat in (0,1):
            reach=tr.reaches(self.p,*self.ones)
            if seat==0:
                for s in (0,1):self.sums[s].add_(t*reach[s][:,tr.parents[s]]*self.p[s])
                if observer is not None:observer(self.p,tuple(self.sums) if getattr(self,'raw_beliefs',False) else self.average())
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            leaves=self.leaves(reach,seat) if len(tr.boundary) else None
            values,q=self.backup(self.p,reach,seat,leaves)
            del values,leaves,reach
            starts,counts,ba=self.fused_layout[seat];h=self.hands[seat];bh=self.fused_hand_block
            update_kernel[(len(starts),triton.cdiv(h,bh))](q,self.p[seat],self.reg[seat],starts,counts,h,bh,ba,
                                                        num_warps=4,enable_fp_fusion=False)
            del q
        self.counter.add_(1)
