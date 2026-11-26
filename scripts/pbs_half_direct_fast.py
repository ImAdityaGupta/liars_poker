"""Unchanged current-belief HALF0 values, omitting the unused seat's work.

No learned residual, stale beliefs or alternative continuation policy. Keep
the arithmetic of every retained expression identical to SimplePersistentLeaf.
"""
import torch
from scripts.pbs_current_half_learning import CurrentHalfBroadEngine
from scripts.pbs_simple_leaf_search import SimplePersistentLeaf,HalfStencil
from scripts.pbs18_value_v2 import valid_range


class SeatHalfLeaf(SimplePersistentLeaf):
    def __init__(self,net,last,actor,chunk=2048,packed=False):
        super().__init__(net,last,actor,chunk=chunk,learned=False)
        if packed:
            self.parts=[]
            for ids in torch.argsort(last,stable=True).split(chunk):
                self.parts.append((ids,HalfStencil(net.deal,self.call,last[ids],actor,canonical_call=True)))

    def only(self,rx,ry,need=None):
        outputs=[torch.zeros_like(rx),torch.zeros_like(ry)]
        canonical=None if need is None else int(need!=self.actor)
        for ids,s in self.parts:
            xx,yy=rx[ids],ry[ids];x,y=valid_range(xx),valid_range(yy)
            # The existing wrapper and HalfStencil each normalize. Preserve
            # that rounding as well as the mathematical value for this test.
            x,y=valid_range(x),valid_range(y)
            if s.actor:x,y=y,x
            m0=y@s.d.T
            q=(y[None]@s.call.transpose(1,2)).transpose(0,1)
            q=(q*s.sign)/m0[:,None].clamp_min(1e-30)
            q=q.masked_fill(~s.legal,-torch.inf);choice=q.argmax(1)
            if canonical in (None,0):
                best=q.gather(1,choice[:,None]).squeeze(1)
                forced=q.gather(1,s.last[:,None,None].expand(-1,1,x.shape[1])).squeeze(1)
                a=.5*(forced+best)
                mass=yy@self.net.deal.T if self.actor==0 else xx@self.net.deal
                outputs[self.actor][ids]=a*mass
            if canonical in (None,1):
                m1=x@s.d
                weights=torch.zeros_like(q).scatter_(1,choice[:,None],x[:,None])*s.sign
                other=-(weights.flatten(1)@s.flat)/m1.clamp_min(1e-30)
                wcall=torch.zeros_like(weights).scatter_(1,s.last[:,None,None].expand(-1,1,x.shape[1]),x[:,None])
                forced=-(wcall.flatten(1)@s.flat)/m1.clamp_min(1e-30)
                b=.5*(forced+other)
                mass=xx@self.net.deal if self.actor==0 else yy@self.net.deal.T
                outputs[1-self.actor][ids]=b*mass
        return tuple(outputs)


class SeatHalfEngine(CurrentHalfBroadEngine):
    def __init__(self,tree,net,batch=1,packed=False,leaf_chunk=2048,**kw):
        assert getattr(net,'zero_residual',False),'This optimization is only for HALF0'
        super().__init__(tree,net,batch,**kw)
        last=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        self.leaf=SeatHalfLeaf(net,last,(tree.actor+tree.depth)%2,leaf_chunk,packed=packed)

    def counterfactual(self,last,x,y,actor):
        return self.leaf.only(x,y,self.phase if self.correcting else None)

    def prepare_graphs(self,x,y):
        # No neural refresh branch: use one graph for both inherited slots.
        if not self.graph_requested or self.graphs or x.device.type!='cuda':return
        self.reset(x,y);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self.step()
        torch.cuda.current_stream().wait_stream(stream);self.reset(x,y)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):self.step()
        self.graphs={True:graph,False:graph};self.reset(x,y)
