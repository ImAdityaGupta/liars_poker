"""Joint CFR for real search and a fixed two-sided latent continuation game.

No nested inner solve and no changing payoff gate during outer CFR. The
opponent's two choices are information sets indexed by its own private hand.
This research engine is deliberately isolated from all frozen policies.
"""
import torch
from scripts.pbs_large_choice import LargeChoiceEngine,tr,tl


if tr is not None:
    @tr.jit
    def _inputs(Ra,Rb,A,AS,B,BS,Ids,Nodes,Counter,Out,L,N,H:tl.constexpr,ROWS,
                ACTOR:tl.constexpr,AVERAGE:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Nodes+idx%L,ok,0);batch=idx//L;off=(batch*N+node)*H+h
        x=tl.load(Ra+off,ok,0);y=tl.load(Rb+off,ok,0)
        a0=tl.load(A+idx*2*H+h,ok,0);a1=tl.load(A+idx*2*H+H+h,ok,0)
        b0=tl.load(B+idx*2*H+h,ok,0);b1=tl.load(B+idx*2*H+H+h,ok,0)
        za=a0+a1;zb=b0+b1
        p0=tl.where(za>1e-30,a0/tl.maximum(za,1e-30),.5);p1=tl.where(za>1e-30,a1/tl.maximum(za,1e-30),.5)
        q0=tl.where(zb>1e-30,b0/tl.maximum(zb,1e-30),.5);q1=tl.where(zb>1e-30,b1/tl.maximum(zb,1e-30),.5)
        if AVERAGE:
            w=tl.load(Counter)+1
            tl.store(AS+idx*2*H+h,tl.load(AS+idx*2*H+h,ok,0)+(w*x)*p0,ok)
            tl.store(AS+idx*2*H+H+h,tl.load(AS+idx*2*H+H+h,ok,0)+(w*x)*p1,ok)
            tl.store(BS+idx*2*H+h,tl.load(BS+idx*2*H+h,ok,0)+(w*y)*q0,ok)
            tl.store(BS+idx*2*H+H+h,tl.load(BS+idx*2*H+H+h,ok,0)+(w*y)*q1,ok)
        if ACTOR:v0=y;v1=y*q0;v2=y*q1
        else:v0=x*p0;v1=x*p1;v2=x*p1
        tl.store(Out+i,v0,ok);tl.store(Out+ROWS*H+i,v1,ok);tl.store(Out+2*ROWS*H+i,v2,ok)

    @tr.jit
    def _outputs(Q,Reg,Ids,Nodes,V,L,N,H:tl.constexpr,ROWS,ACTOR:tl.constexpr,EPS:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Nodes+idx%L,ok,0);batch=idx//L
        v0=tl.load(Q+i,ok,0);v1=tl.load(Q+ROWS*H+i,ok,0);v2=tl.load(Q+2*ROWS*H+i,ok,0)
        r0=tl.load(Reg+idx*2*H+h,ok,0);r1=tl.load(Reg+idx*2*H+H+h,ok,0);z=r0+r1
        p0=tl.where(z>1e-30,r0/tl.maximum(z,1e-30),.5);p1=tl.where(z>1e-30,r1/tl.maximum(z,1e-30),.5)
        if ACTOR:q0=v0;q1=v1+v2;common=0.
        else:q0=-v1;q1=-v2;common=-v0
        value=common+q0*p0+q1*p1
        delta=q1-q0;mean=delta*p1;g0=-mean;g1=delta-mean
        floor=8*EPS*tl.maximum(tl.abs(q0),tl.abs(q1))
        g0=tl.where(tl.abs(g0)>floor,g0,0.);g1=tl.where(tl.abs(g1)>floor,g1,0.)
        tl.store(Reg+idx*2*H+h,tl.maximum(r0+g0,0.),ok)
        tl.store(Reg+idx*2*H+H+h,tl.maximum(r1+g1,0.),ok)
        tl.store(V+(batch*N+node)*H+h,value,ok)


class BayesianEngine(LargeChoiceEngine):
    fused_responses=True
    def __init__(self,*args,net,**kwargs):
        # Parent setup needs a representative matrix, but our leaves below
        # use both fixed matrices and never use that representative payoff.
        net.prepare()
        super().__init__(*args,net=net,**kwargs)
        self.response_reg=torch.zeros_like(self.choice_reg)
        self.response_sum=torch.zeros_like(self.choice_sum)
        self.response_groups=[];self.response_packed=[];self.response_workspace=None
        for ids,exact,_ in self.choice_leaf.groups:
            claim=int(self.tree.lasts[self.tree.boundary[ids[0]%len(self.tree.boundary)]])
            m=net.experts[claim].detach().clamp(-1,1)*self.d
            self.response_groups.append((exact,m[0].contiguous(),m[1].contiguous()))
            self.response_packed.append((torch.stack((exact.T,m[0].T,m[1].T)).contiguous(),
                                         torch.stack((exact,m[0],m[1])).contiguous()))

    def close(self):
        super().close();self.response_workspace=None

    def reset(self,x,y):
        super().reset(x,y)
        if hasattr(self,'response_reg'):
            self.response_reg.zero_();self.response_sum.zero_()

    @staticmethod
    def probabilities(reg):
        mass=reg.sum(1,keepdim=True)
        return torch.where(mass>1e-30,reg/mass.clamp_min(1e-30),.5)

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        if not len(self.tree.boundary):return None
        if self.fused and self.fused_responses and self.updating and initial_values is not None:
            self._fused_leaves(reaches,seat,initial_values)
            return None
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        value=self.d.new_empty(self.batch*count,h) if initial_values is None else initial_values
        for (ids,_,_),(exact,m0,m1) in zip(self.choice_leaf.groups,self.response_groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];nodes=self.tree.boundary[ii%count];batch=ii//count
                own,other=reaches[actor][batch,nodes],reaches[1-actor][batch,nodes]
                pa=self.probabilities(self.choice_reg[ii] if self.updating else self.choice_sum[ii])
                pb=self.probabilities(self.response_reg[ii] if self.updating else self.response_sum[ii])
                if self.updating and seat==0:
                    weight=self.counter+1
                    self.choice_sum[ii]+=weight*own[:,None]*pa
                    self.response_sum[ii]+=weight*other[:,None]*pb
                if seat==actor:
                    qc=self.mm(other,exact.T)
                    qm=self.mm(other*pb[:,0],m0.T)+self.mm(other*pb[:,1],m1.T)
                    out=torch.maximum(qc,qm) if best_response else qc*pa[:,0]+qm*pa[:,1]
                    if self.updating:
                        delta=qm-qc;mean=delta*pa[:,1]
                        advantage=torch.stack((-mean,delta-mean),1)
                        scale=torch.maximum(qc.abs(),qm.abs())[:,None]
                        advantage=torch.where(advantage.abs()>8*torch.finfo(value.dtype).eps*scale,advantage,0.)
                        self.choice_reg[ii]=(self.choice_reg[ii]+advantage).clamp_min(0)
                else:
                    common=-self.mm(own*pa[:,0],exact)
                    q0=-self.mm(own*pa[:,1],m0);q1=-self.mm(own*pa[:,1],m1)
                    out=common+(torch.maximum(q0,q1) if best_response else q0*pb[:,0]+q1*pb[:,1])
                    if self.updating:
                        delta=q1-q0;mean=delta*pb[:,1]
                        advantage=torch.stack((-mean,delta-mean),1)
                        scale=torch.maximum(q0.abs(),q1.abs())[:,None]
                        advantage=torch.where(advantage.abs()>8*torch.finfo(value.dtype).eps*scale,advantage,0.)
                        self.response_reg[ii]=(self.response_reg[ii]+advantage).clamp_min(0)
                if initial_values is None:value[ii]=out
                else:value[batch,nodes]=out
        return value.reshape(self.batch,count,h) if initial_values is None else None

    def _fused_leaves(self,reaches,seat,value):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if self.response_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.response_workspace=[self.d.new_empty(3*rows*h) for _ in range(2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                inputs=self.response_workspace[0][:3*n*h].view(3,n,h)
                q=self.response_workspace[1][:3*n*h].view(3,n,h)
                _inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],self.choice_reg,self.choice_sum,
                    self.response_reg,self.response_sum,ii,self.tree.boundary,self.counter,inputs,
                    count,self.tree.n,h,n,seat==actor,seat==0,256,enable_fp_fusion=False)
                torch.bmm(inputs,self.response_packed[group][0 if seat==actor else 1],out=q)
                _outputs[(tr.cdiv(n*h,256),)](q,self.choice_reg if seat==actor else self.response_reg,
                    ii,self.tree.boundary,value,count,self.tree.n,h,n,seat==actor,torch.finfo(self.d.dtype).eps,256,enable_fp_fusion=False)

    @torch.no_grad()
    def inspect(self):
        p=self.average();roots=self.entered(average=True);reach=self.reaches(p,*roots)
        values=[];br=[]
        for seat in (0,1):
            leaf=self.leaves(reach,seat) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,seat,leaf)[0])
            # Both seats now have genuine strategic decisions at the leaf.
            brleaf=self.leaves(reach,seat,best_response=True) if len(self.tree.boundary) else None
            br.append(self.backup(p,reach,seat,brleaf,best_response=True)[0])
        return p,reach,values,br
