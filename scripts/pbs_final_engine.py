"""Exact float32 continuation games with bounded GPU averaging storage.

Opening-only host averaging uses pinned, contiguous claim groups. CUDA graphs
capture the copies and arithmetic; no CPU arithmetic occurs between iterations.
Later solves retain the faster fully resident engine and G50's reference branch.
"""
import torch
from scripts.pbs_large_choice import LargeChoiceEngine,tr,tl
from scripts.pbs_continuation_game_engine import ContinuationGameEngine,_game_outputs
from scripts.pbs_regularized_gadget import RegularizedEngine,RegularizedSearch,RegularizedSummary

if tr is not None:
    @tr.jit
    def _inputs(Ra,Rb,A,AS,B,BS,Ids,Nodes,Counter,Out,L,N,H:tl.constexpr,ROWS,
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
            tl.store(AS+row*3*H+h,tl.load(AS+row*3*H+h,ok,0)+(w*x)*p0,ok)
            tl.store(AS+row*3*H+H+h,tl.load(AS+row*3*H+H+h,ok,0)+(w*x)*p1,ok)
            tl.store(AS+row*3*H+2*H+h,tl.load(AS+row*3*H+2*H+h,ok,0)+(w*x)*p2,ok)
            tl.store(BS+row*2*H+h,tl.load(BS+row*2*H+h,ok,0)+(w*y)*q0,ok)
            tl.store(BS+row*2*H+H+h,tl.load(BS+row*2*H+H+h,ok,0)+(w*y)*q1,ok)
        if ACTOR:v0=y;v1=y*q0;v2=y*q1;v3=v1;v4=v2
        else:v0=x*p0;v1=x*p1;v2=v1;v3=x*p2;v4=v3
        tl.store(Out+i,v0,ok);tl.store(Out+ROWS*H+i,v1,ok)
        tl.store(Out+2*ROWS*H+i,v2,ok);tl.store(Out+3*ROWS*H+i,v3,ok);tl.store(Out+4*ROWS*H+i,v4,ok)

class HostAverageGameEngine(ContinuationGameEngine):
    def __init__(self,*args,net,**kwargs):
        net.prepare();LargeChoiceEngine.__init__(self,*args,net=net,**kwargs)
        assert self.fused,'Pinned averaging is a CUDA float32 engine'
        size=self.batch*len(self.tree.boundary);h=len(self.d)
        # Release the parent's two-action arrays before allocating larger ones.
        self.choice_reg=None;self.choice_sum=None;self.choice_p=None
        self.choice_reg=self.d.new_zeros(size,3,h);self.response_reg=self.d.new_zeros(size,2,h)
        self.response_sum=None;self.response_groups=[];self.response_packed=[];self.host_sums=[]
        for ids,exact,_ in self.choice_leaf.groups:
            claim=int(self.tree.lasts[self.tree.boundary[ids[0]%len(self.tree.boundary)]])
            m=net.experts[claim].detach()*self.d
            matrices=torch.cat((exact[None],m.reshape(4,h,h)),0).contiguous()
            self.response_groups.append(matrices)
            self.response_packed.append((matrices.transpose(1,2).contiguous(),matrices))
            self.host_sums.append([torch.zeros((len(ids),a,h),dtype=self.d.dtype,pin_memory=True) for a in (3,2)])
        self.packed_groups=[];self.response_workspace=None;self.sum_workspace=None

    def reset(self,x,y):
        from scripts.pbs_sog import SOGEngine
        torch.cuda.synchronize();SOGEngine.reset(self,x,y)
        self.choice_reg.zero_();self.response_reg.zero_()
        for pair in self.host_sums:
            for z in pair:z.zero_()

    def close(self):
        super().close();self.sum_workspace=None

    def _workspace(self):
        if self.workspace is None:torch.cuda.empty_cache()
        return super()._workspace()

    def _fused_leaves(self,reaches,seat,value):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if self.response_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.response_workspace=[self.d.new_empty(5*rows*h) for _ in range(2)]
            self.sum_workspace=[self.d.new_empty(rows,a,h) for a in (3,2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                aa,bb=[z[:n] for z in self.sum_workspace]
                if seat==0:
                    for dst,src in zip((aa,bb),self.host_sums[group]):dst.copy_(src[begin:begin+n],non_blocking=True)
                inp=self.response_workspace[0][:5*n*h].view(5,n,h);q=self.response_workspace[1][:5*n*h].view(5,n,h)
                _inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],self.choice_reg,aa,
                    self.response_reg,bb,ii,self.tree.boundary,self.counter,inp,count,self.tree.n,h,n,seat==actor,seat==0,256,enable_fp_fusion=False)
                if seat==0:
                    for dst,src in zip(self.host_sums[group],(aa,bb)):dst[begin:begin+n].copy_(src,non_blocking=True)
                torch.bmm(inp,self.response_packed[group][0 if seat==actor else 1],out=q)
                _game_outputs[(tr.cdiv(n*h,256),)](q,self.choice_reg if seat==actor else self.response_reg,
                    ii,self.tree.boundary,value,count,self.tree.n,h,n,seat==actor,torch.finfo(self.d.dtype).eps,256,enable_fp_fusion=False)

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        if self.updating:return super().leaves(reaches,seat,initial_values=initial_values,best_response=best_response)
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if not count:return None
        torch.cuda.synchronize()
        value=self.d.new_empty(self.batch*count,h) if initial_values is None else initial_values
        for group,((ids,_,_),mat) in enumerate(zip(self.choice_leaf.groups,self.response_groups)):
            call,ax,ay,bx,by=mat
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii);nodes=self.tree.boundary[ii%count];batch=ii//count
                own,other=reaches[actor][batch,nodes],reaches[1-actor][batch,nodes]
                pa,pb=[self.probabilities(z[begin:begin+n].to(self.d.device)) for z in self.host_sums[group]]
                if seat==actor:
                    yx=other*pb[:,0];yy=other*pb[:,1]
                    q=torch.stack((other@call.T,yx@ax.T+yy@ay.T,yx@bx.T+yy@by.T),1)
                    out=q.max(1).values if best_response else (q*pa).sum(1)
                else:
                    xc=own*pa[:,0];xa=own*pa[:,1];xb=own*pa[:,2]
                    q=-torch.stack((xa@ax+xb@bx,xa@ay+xb@by),1)
                    out=-(xc@call)+(q.max(1).values if best_response else (q*pb).sum(1))
                if initial_values is None:value[ii]=out
                else:value[batch,nodes]=out
        return value.reshape(self.batch,count,h) if initial_values is None else None

class RegularizedGameEngine(RegularizedEngine,ContinuationGameEngine):
    """MRO combines the unchanged G50 gadget with the resident 2x2 leaf game."""
    pass

class FinalSearch(RegularizedSearch):
    def solve(self,history,x,y,*,summary=None,**kwargs):
        from scripts import pbs_large_search as module
        assert isinstance(summary,RegularizedSummary)
        original=module.LargeChoiceEngine
        cls=RegularizedGameEngine if getattr(self.net,'kind',None)=='continuation_game_2x2' else RegularizedEngine
        module.LargeChoiceEngine=lambda *a,**kw:cls(*a,reference=summary.opponent_reference,alpha=self.alpha,**kw)
        try:
            result=module.LargeChoiceSearch.solve(self,history,x,y,summary=summary,**kwargs)
            result.metrics.update(gadget_alpha=self.alpha,reference_fallback=summary.reference_fallback)
            return result
        finally:module.LargeChoiceEngine=original
