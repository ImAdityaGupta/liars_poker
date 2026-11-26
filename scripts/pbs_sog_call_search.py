"""Mathematically exact forced-CALL frontier, with no neural/PBS transforms.

Only for analytical CALL experiments. Does not replace a learned continuation.
The engine override is process-local, sequential and restored in finally.
"""
import torch
from scripts import pbs_sog as sog

class DirectCallLeaf:
    grouped=False
    def __init__(self,net,last,actor):
        self.sign=1-2*actor;self.h=len(net.deal)
        self.groups=[(torch.where(last==c)[0],net.call_payoff[c]) for c in last.unique().tolist()]
        width=max((len(ids) for ids,u in self.groups),default=0)
        self.shape=(len(self.groups),width,self.h)
        self.padded=len(self.groups)*width<=2.5*max(1,len(last))
        if self.padded and len(last):
            self.positions=torch.empty_like(last)
            for i,(ids,u) in enumerate(self.groups):self.positions[ids]=i*width+torch.arange(len(ids),device=last.device)
            self.payoffs=torch.stack([u for ids,u in self.groups])
    def value(self,rx,ry,seat):
        # The conditional CALL expectation multiplied by opponent compatibility
        # cancels both normalization and the conditional-value denominator.
        r=ry if seat==0 else rx;sign=self.sign if seat==0 else -self.sign
        if self.padded and len(r):
            padded=r.new_zeros(self.shape);padded.reshape(-1,self.h)[self.positions]=r
            u=self.payoffs.transpose(1,2) if seat==0 else self.payoffs
            return sign*torch.bmm(padded,u).reshape(-1,self.h)[self.positions]
        out=torch.empty_like(r)
        for ids,u in self.groups:out[ids]=sign*(r[ids]@(u.T if seat==0 else u))
        return out

class DirectCallEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net,**kwargs):
        super().__init__(tree,d,truth,batch,net=net,**kwargs)
        self.leaf=DirectCallLeaf(net,tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),tree.actor)
        self.learned=False

class DirectCallSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=DirectCallEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original
