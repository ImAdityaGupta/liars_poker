"""Candidate search dispatch improvements; validated separately before use."""
import math
import torch
from scripts.pbs69_runtime import EvaluationSearch
from scripts.pbs30_runtime import Engine


class SamplingEngine(Engine):
    """Same regret sequence; omit unused average-policy accumulation in matches."""
    def step(self):
        if self.values:return super().step()
        tree=self.tree;model=self.net if len(tree.boundary) else None
        for s in (0,1):
            r=tree.reaches(self.p,self.x,self.y);v,q=tree.backup(self.p,r,model=model)
            ix=self.masks[s]
            regret_q=tree.regret_q(q[s]) if hasattr(tree,'regret_q') else q[s]
            self.reg[:,ix]=(self.reg[:,ix]+regret_q[:,ix]-v[s][:,tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)
        self.chosen.copy_(torch.where((self.counter==self.draws)[:,None,None],self.p,self.chosen))


class DispatchSearch(EvaluationSearch):
    engine_class=SamplingEngine
    def __init__(self,*args,adaptive=False,sort_draws=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.adaptive=adaptive;self.sort_draws=sort_draws;self.request_size=None;self.level=0

    def numerical_batch(self,last,actor):
        base=super().numerical_batch(last,actor)
        if self.adaptive and self.request_size and last>=0:
            return min(base,1 << (self.request_size-1).bit_length())
        return base

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        outer=self.level==0;self.level+=1
        old=self.request_size
        self.request_size=len(x)
        order=None
        if outer and self.sort_draws and draws is not None and len(x)>self.canonical_batch:
            order=torch.argsort(draws,stable=True)
            x,y,draws=x[order],y[order],draws[order]
        try:
            result=super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
            if order is not None:
                inverse=torch.argsort(order)
                result['sampled_policy']=result['sampled_policy'][inverse]
                result['values']=tuple(v[inverse] for v in result['values'])
                if 'policy' in result:result['policy']=result['policy'][inverse]
            return result
        finally:self.request_size=old;self.level-=1
