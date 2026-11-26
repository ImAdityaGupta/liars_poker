"""Batched complete-tail CFR+, exact terminal payoffs, no value network.

Grouped CALL contractions are shared across all depths. Average strategy uses
own realization reach, excluding fixed root factors, and pre-update iterates
with linear weights, matching BroadAvgEngine's phase-zero average convention.
This solves a conditional public-belief game; it does not itself provide a
safe replacement guarantee at an arbitrary whole-game history.
"""
import time
from functools import wraps
import torch
from scripts.pbs_cfr_avg_numerics import tree_advantages


def full_precision_matmul(function):
    """Terminal values/BR certificates must not inherit neural TF32 settings.

    Scope includes CUDA graph construction and scoring. Restore the caller's
    setting even on failure; neural-backed historical searches are unchanged.
    """
    @wraps(function)
    def wrapped(*args,**kwargs):
        previous=torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        try:return function(*args,**kwargs)
        finally:torch.set_float32_matmul_precision(previous)
    return wrapped


class TerminalEngine:
    def __init__(self, tree, batch=1, graph=True, grouped=True):
        if len(tree.boundary):raise ValueError('TerminalEngine requires complete terminal tree')
        if hasattr(tree,'root_nodes'):raise ValueError('Use independent PBS batches, not forest packing')
        self.tree=tree;self.batch=batch;self.grouped=grouped;self.graph_requested=graph
        self.x=tree.d.new_zeros((batch,tree.h));self.y=torch.zeros_like(self.x)
        self.ones=torch.ones_like(self.x)
        self.p=tree.uniform.expand(batch,-1,-1).to(tree.d.dtype).clone()
        self.reg=torch.zeros_like(self.p);self.sums=torch.zeros_like(self.p)
        self.counter=tree.d.new_zeros(());self.graph=None
        self.masks=[(tree.actors[tree.parent]==s).nonzero().flatten() for s in (0,1)]
        self.actor_mask=(tree.actors[tree.parent]==0)[None,:,None]
        calls=(tree.column==0).nonzero().flatten()
        self.call_groups=[(int(c),calls[tree.lasts[tree.parent[calls]]==c])
                          for c in tree.lasts[tree.parent[calls]].unique().cpu().tolist()]

    def reset(self,x,y):
        self.x.copy_(x);self.y.copy_(y);self.p.copy_(self.tree.uniform)
        self.reg.zero_();self.sums.zero_();self.counter.zero_()

    def opponent_reach(self,p,seat):
        tree=self.tree;r=p.new_zeros((len(p),tree.n,tree.h))
        r[:,0]=self.y if seat==0 else self.x
        for level in tree.levels:
            edges=level['raises'];par=tree.parent[edges];child=tree.child[edges]
            r[:,child]=r[:,par]*(p[:,edges] if level['actor']!=seat else 1)
        return r

    def backup(self,p,r,seat):
        tree=self.tree;v=p.new_zeros((len(p),tree.n,tree.h));q=torch.zeros_like(p)
        if self.grouped:
            for claim,ids in self.call_groups:
                par=tree.parent[ids];caller=tree.actors[par]
                factor=r[:,par]*torch.where((caller!=seat)[None,:,None],p[:,ids],1.)
                u=tree.claim_u[claim]
                value=factor@u.T if seat==0 else -(factor@u)
                q[:,ids]=value*(2*caller-1)[None,:,None]
        for depth in range(len(tree.levels)-1,-1,-1):
            level=tree.levels[depth];actor=level['actor']
            if not self.grouped:
                for claim,ids in tree.call_groups[depth]:
                    factor=r[:,tree.parent[ids]]*(p[:,ids] if actor!=seat else 1)
                    u=tree.claim_u[claim]*(1 if actor==1 else -1)
                    q[:,ids]=factor@u.T if seat==0 else -(factor@u)
            raises,edges=level['raises'],level['edges']
            q[:,raises]=v[:,tree.child[raises]]
            v.index_add_(1,tree.parent[edges],q[:,edges]*(p[:,edges] if actor==seat else 1))
        return v,q

    def step(self):
        tree=self.tree;t=self.counter+1
        r=tree.reaches(self.p,self.ones,self.ones)
        own=torch.where(self.actor_mask,r[0][:,tree.parent],r[1][:,tree.parent])
        self.sums.add_(t*own*self.p)
        # Phase zero can reuse these reaches. Phase one needs the new P1 policy.
        r[1].mul_(self.y[:,None])
        for seat in (0,1):
            opp=r[1] if seat==0 else self.opponent_reach(self.p,seat)
            _,q=self.backup(self.p,opp,seat)
            adv=tree_advantages(tree,q,self.p);ids=self.masks[seat]
            self.reg[:,ids]=(self.reg[:,ids]+adv[:,ids]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)

    @full_precision_matmul
    def prepare(self,x,y):
        if self.graph is not None or not self.graph_requested or x.device.type!='cuda':return
        self.reset(x,y)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset(x,y);self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.step()
        self.reset(x,y)

    @torch.no_grad()
    @full_precision_matmul
    def run(self,x,y,updates=512,evaluate=True):
        if len(x)!=self.batch or updates<1:raise ValueError('Bad batch size/update count')
        if not bool(torch.isfinite(x).all() & torch.isfinite(y).all()) or bool((x<0).any() | (y<0).any()):
            raise ValueError('Public belief factors must be finite and nonnegative')
        if bool(((x*(y@self.tree.d.T)).sum(1)<=0).any()):raise ValueError('Impossible public belief')
        start=time.perf_counter();self.prepare(x,y);self.reset(x,y)
        if x.is_cuda:torch.cuda.synchronize()
        setup=time.perf_counter()-start;start=time.perf_counter()
        for _ in range(updates):
            if self.graph is None:self.step()
            else:self.graph.replay()
        if x.is_cuda:torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        start=time.perf_counter();average=self.tree.normalize_strategy(self.sums)
        result=self.tree.evaluate(average,x,y) if evaluate else {}
        if x.is_cuda:torch.cuda.synchronize()
        scoring=time.perf_counter()-start
        result.update(policy=average,updates=updates,seconds=seconds,setup_seconds=setup,
                      evaluation_seconds=scoring,total_seconds=setup+seconds+scoring)
        return result
