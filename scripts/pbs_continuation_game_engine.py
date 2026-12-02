"""Joint outer CFR for CALL/A/B versus hidden X/Y at every frontier.

No nested leaf solve, PBS gate, or opponent observation of the actor's mode.
Both latent strategies are averaged with their own realization reach.
"""
import gc
import torch
from torch import nn
from scripts.pbs_large_choice import LargeChoiceEngine, tr, tl
from scripts.pbs_sog import SOGEngine
from scripts.pbs_sog_committed import CommittedPlan


class ContinuationGameBank(nn.Module):
    kind = 'continuation_game_2x2'

    def __init__(self, d, truth, experts):
        super().__init__()
        assert experts.shape == (truth.shape[-1], 2, 2, len(d), len(d))
        self.register_buffer('deal', d)
        self.register_buffer('call_utility', 1-2*truth.permute(2, 0, 1))
        self.register_buffer('experts', experts.detach().clamp(-1, 1))
        self.prepare()

    def prepare(self):
        # Parent construction placeholder only; every nonterminal frontier
        # below uses the full game, never this representative matrix.
        self.call_payoff = self.experts.mean((1, 2))*self.deal


if tr is not None:
    @tr.jit
    def _game_inputs(Ra,Rb,A,AS,B,BS,Ids,Nodes,Counter,Out,L,N,H:tl.constexpr,ROWS,
                     ACTOR:tl.constexpr,AVERAGE:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Nodes+idx%L,ok,0);batch=idx//L;off=(batch*N+node)*H+h
        x=tl.load(Ra+off,ok,0);y=tl.load(Rb+off,ok,0)
        a0=tl.load(A+idx*3*H+h,ok,0);a1=tl.load(A+idx*3*H+H+h,ok,0);a2=tl.load(A+idx*3*H+2*H+h,ok,0)
        b0=tl.load(B+idx*2*H+h,ok,0);b1=tl.load(B+idx*2*H+H+h,ok,0)
        za=a0+a1+a2;zb=b0+b1
        p0=tl.where(za>1e-30,a0/tl.maximum(za,1e-30),1./3)
        p1=tl.where(za>1e-30,a1/tl.maximum(za,1e-30),1./3)
        p2=tl.where(za>1e-30,a2/tl.maximum(za,1e-30),1./3)
        q0=tl.where(zb>1e-30,b0/tl.maximum(zb,1e-30),.5)
        q1=tl.where(zb>1e-30,b1/tl.maximum(zb,1e-30),.5)
        if AVERAGE:
            w=tl.load(Counter)+1
            tl.store(AS+idx*3*H+h,tl.load(AS+idx*3*H+h,ok,0)+(w*x)*p0,ok)
            tl.store(AS+idx*3*H+H+h,tl.load(AS+idx*3*H+H+h,ok,0)+(w*x)*p1,ok)
            tl.store(AS+idx*3*H+2*H+h,tl.load(AS+idx*3*H+2*H+h,ok,0)+(w*x)*p2,ok)
            tl.store(BS+idx*2*H+h,tl.load(BS+idx*2*H+h,ok,0)+(w*y)*q0,ok)
            tl.store(BS+idx*2*H+H+h,tl.load(BS+idx*2*H+H+h,ok,0)+(w*y)*q1,ok)
        if ACTOR:
            v0=y;v1=y*q0;v2=y*q1;v3=v1;v4=v2
        else:
            v0=x*p0;v1=x*p1;v2=v1;v3=x*p2;v4=v3
        tl.store(Out+i,v0,ok);tl.store(Out+ROWS*H+i,v1,ok)
        tl.store(Out+2*ROWS*H+i,v2,ok);tl.store(Out+3*ROWS*H+i,v3,ok)
        tl.store(Out+4*ROWS*H+i,v4,ok)

    @tr.jit
    def _game_outputs(Q,Reg,Ids,Nodes,V,L,N,H:tl.constexpr,ROWS,ACTOR:tl.constexpr,
                      EPS:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Nodes+idx%L,ok,0);batch=idx//L
        v0=tl.load(Q+i,ok,0);v1=tl.load(Q+ROWS*H+i,ok,0)
        v2=tl.load(Q+2*ROWS*H+i,ok,0);v3=tl.load(Q+3*ROWS*H+i,ok,0);v4=tl.load(Q+4*ROWS*H+i,ok,0)
        if ACTOR:
            q0=v0;q1=v1+v2;q2=v3+v4
            r0=tl.load(Reg+idx*3*H+h,ok,0);r1=tl.load(Reg+idx*3*H+H+h,ok,0);r2=tl.load(Reg+idx*3*H+2*H+h,ok,0)
            z=r0+r1+r2;p0=tl.where(z>1e-30,r0/tl.maximum(z,1e-30),1./3)
            p1=tl.where(z>1e-30,r1/tl.maximum(z,1e-30),1./3);p2=tl.where(z>1e-30,r2/tl.maximum(z,1e-30),1./3)
            value=q0*p0+q1*p1+q2*p2
            d1=q1-q0;d2=q2-q0;mean=d1*p1+d2*p2
            g0=-mean;g1=d1-mean;g2=d2-mean
            floor=8*EPS*tl.maximum(tl.abs(q0),tl.maximum(tl.abs(q1),tl.abs(q2)))
            g0=tl.where(tl.abs(g0)>floor,g0,0.);g1=tl.where(tl.abs(g1)>floor,g1,0.);g2=tl.where(tl.abs(g2)>floor,g2,0.)
            tl.store(Reg+idx*3*H+h,tl.maximum(r0+g0,0.),ok)
            tl.store(Reg+idx*3*H+H+h,tl.maximum(r1+g1,0.),ok)
            tl.store(Reg+idx*3*H+2*H+h,tl.maximum(r2+g2,0.),ok)
        else:
            q0=-(v1+v3);q1=-(v2+v4)
            r0=tl.load(Reg+idx*2*H+h,ok,0);r1=tl.load(Reg+idx*2*H+H+h,ok,0);z=r0+r1
            p0=tl.where(z>1e-30,r0/tl.maximum(z,1e-30),.5);p1=tl.where(z>1e-30,r1/tl.maximum(z,1e-30),.5)
            value=-v0+q0*p0+q1*p1
            delta=q1-q0;mean=delta*p1;g0=-mean;g1=delta-mean
            floor=8*EPS*tl.maximum(tl.abs(q0),tl.abs(q1))
            g0=tl.where(tl.abs(g0)>floor,g0,0.);g1=tl.where(tl.abs(g1)>floor,g1,0.)
            tl.store(Reg+idx*2*H+h,tl.maximum(r0+g0,0.),ok)
            tl.store(Reg+idx*2*H+H+h,tl.maximum(r1+g1,0.),ok)
        tl.store(V+(batch*N+node)*H+h,value,ok)


class ContinuationGameEngine(LargeChoiceEngine):
    fused_responses=True

    @property
    def choice_p(self):
        if getattr(self,'_choice_p',None) is not None:return self._choice_p
        if self.choice_reg is None:return None
        return self.probabilities(self.choice_reg)

    @choice_p.setter
    def choice_p(self,value):self._choice_p=value

    def update_choice_policy(self):
        if not self.fused and self._choice_p is not None:
            self._choice_p.copy_(self.probabilities(self.choice_reg))

    def __init__(self,*args,net,**kwargs):
        net.prepare();super().__init__(*args,net=net,**kwargs)
        size=self.batch*len(self.tree.boundary);h=len(self.d)
        self.choice_reg=self.d.new_zeros(size,3,h);self.choice_sum=torch.zeros_like(self.choice_reg)
        self.response_reg=self.d.new_zeros(size,2,h);self.response_sum=torch.zeros_like(self.response_reg)
        self.choice_p=None if self.fused else self.d.new_full((size,3,h),1/3)
        self.response_groups=[];self.response_packed=[];self.response_workspace=None
        for ids,exact,_ in self.choice_leaf.groups:
            claim=int(self.tree.lasts[self.tree.boundary[ids[0]%len(self.tree.boundary)]])
            m=net.experts[claim].detach()*self.d
            matrices=torch.cat((exact[None],m.reshape(4,h,h)),0).contiguous()
            self.response_groups.append(matrices)
            self.response_packed.append((matrices.transpose(1,2).contiguous(),matrices))
        self.packed_groups=[]

    @staticmethod
    def probabilities(reg):
        mass=reg.sum(1,keepdim=True)
        return torch.where(mass>1e-30,reg/mass.clamp_min(1e-30),1/reg.shape[1])

    def choice_average(self):return self.probabilities(self.choice_sum)

    def reset(self,x,y):
        SOGEngine.reset(self,x,y)
        self.choice_reg.zero_();self.choice_sum.zero_()
        if getattr(self,'_choice_p',None) is not None:self._choice_p.fill_(1/self.choice_reg.shape[1])
        if hasattr(self,'response_reg'):self.response_reg.zero_();self.response_sum.zero_()

    def close(self):
        super().close();self.response_workspace=None

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if not count:return None
        if self.fused and self.fused_responses and self.updating and initial_values is not None:
            self._fused_leaves(reaches,seat,initial_values);return None
        value=self.d.new_empty(self.batch*count,h) if initial_values is None else initial_values
        for (ids,_,_),mat in zip(self.choice_leaf.groups,self.response_groups):
            call,ax,ay,bx,by=mat
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];nodes=self.tree.boundary[ii%count];batch=ii//count
                own,other=reaches[actor][batch,nodes],reaches[1-actor][batch,nodes]
                pa=self.probabilities(self.choice_reg[ii] if self.updating else self.choice_sum[ii])
                pb=self.probabilities(self.response_reg[ii] if self.updating else self.response_sum[ii])
                if self.updating and seat==0:
                    self.choice_sum[ii]+=(self.counter+1)*own[:,None]*pa
                    self.response_sum[ii]+=(self.counter+1)*other[:,None]*pb
                if seat==actor:
                    yc=other;yx=other*pb[:,0];yy=other*pb[:,1]
                    q=torch.stack((yc@call.T,yx@ax.T+yy@ay.T,yx@bx.T+yy@by.T),1)
                    out=q.max(1).values if best_response else (q*pa).sum(1)
                    reg=self.choice_reg;p=pa
                else:
                    xc=own*pa[:,0];xa=own*pa[:,1];xb=own*pa[:,2]
                    common=-(xc@call)
                    q=-torch.stack((xa@ax+xb@bx,xa@ay+xb@by),1)
                    out=common+(q.max(1).values if best_response else (q*pb).sum(1))
                    reg=self.response_reg;p=pb
                if self.updating:
                    delta=q-q[:,:1];adv=delta-(delta*p).sum(1,keepdim=True)
                    floor=8*torch.finfo(q.dtype).eps*q.abs().amax(1,keepdim=True)
                    reg[ii]=(reg[ii]+torch.where(adv.abs()>floor,adv,0.)).clamp_min(0)
                if initial_values is None:value[ii]=out
                else:value[batch,nodes]=out
        return value.reshape(self.batch,count,h) if initial_values is None else None

    def _fused_leaves(self,reaches,seat,value):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if self.response_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.response_workspace=[self.d.new_empty(5*rows*h) for _ in range(2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                inp=self.response_workspace[0][:5*n*h].view(5,n,h);q=self.response_workspace[1][:5*n*h].view(5,n,h)
                _game_inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],self.choice_reg,self.choice_sum,
                    self.response_reg,self.response_sum,ii,self.tree.boundary,self.counter,inp,count,self.tree.n,h,n,
                    seat==actor,seat==0,256,enable_fp_fusion=False)
                torch.bmm(inp,self.response_packed[group][0 if seat==actor else 1],out=q)
                _game_outputs[(tr.cdiv(n*h,256),)](q,self.choice_reg if seat==actor else self.response_reg,
                    ii,self.tree.boundary,value,count,self.tree.n,h,n,seat==actor,torch.finfo(self.d.dtype).eps,256,
                    enable_fp_fusion=False)

    @torch.no_grad()
    def inspect(self):
        p=self.average();roots=self.entered(average=True);reach=self.reaches(p,*roots);values=[];br=[]
        for seat in (0,1):
            leaf=self.leaves(reach,seat) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,seat,leaf)[0])
            brleaf=self.leaves(reach,seat,best_response=True) if len(self.tree.boundary) else None
            br.append(self.backup(p,reach,seat,brleaf,best_response=True)[0])
        return p,reach,values,br


@torch.no_grad()
def export_game_engine(e,history,metrics):
    """Bounded export: latent best responses for BOTH seats inform handoffs."""
    e.close();e.reg.clear();e.p.clear();e.choice_reg=None;e.response_reg=None;e.choice_p=None;gc.collect()
    p=e.average();e.sums.clear();roots=e.entered(average=True);reach=e.reaches(p,*roots)
    out=CommittedPlan(e.tree,history,metrics);out.root_own=[r.cpu().clone() for r in roots]
    out.p=[v.cpu() for v in p];root_br=[]
    for seat in (0,1):
        opponent=1-seat;ids=out.anchor_nodes[seat]
        initial=e.d.new_empty(e.batch,e.tree.n,len(e.d))
        if len(e.tree.boundary):e.leaves(reach,opponent,initial_values=initial,best_response=True)
        br,_=e.backup(p,reach,opponent,None,best_response=True,initial_values=initial,return_q=False)
        del initial
        root_br.append(br[:,0].cpu());parts=[]
        for begin in range(0,len(ids),4096):
            ii=ids[begin:begin+4096];mass=reach[seat][:,ii]@(e.d if seat==0 else e.d.T)
            parts.append((br[:,ii]/mass.clamp_min(1e-30)).cpu())
        empty=e.d.new_empty((e.batch,0,len(e.d)),device='cpu');out.own.append(empty)
        out.bounds.append(torch.cat(parts,1) if parts else empty.clone());del br,parts
    joint=((roots[0]@e.d)*roots[1]).sum(-1).cpu()
    out.metrics['entered_leaf_game_gap_mean']=float((sum((root_br[1-s]*roots[s].cpu()).sum(-1) for s in (0,1))/joint).mean())
    return out
