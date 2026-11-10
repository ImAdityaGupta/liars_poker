"""Depth-limited values paired with the terminal policies that produced them.

For small-game diagnostics only. No network approximation, no repeated resolve
at deployment, and no finite hidden-seed sampling in the integrated policy.
"""
import time
import torch
from scripts.pbs18_core import Tree,normalize
from scripts.pbs18_value_v2 import valid_range


class MatchedOracle:
    supports_cuda_graph=False

    def __init__(self,full,trunk,updates=256,max_updates=16384,tolerance=.02,log=None):
        self.full=full;self.trunk=trunk;self.updates=updates
        self.max_updates=max_updates;self.tolerance=tolerance;self.log=log or (lambda **kw:None)
        self.calls=0;self.hits=0;self.cache={};self.previous=None
        self.last_values=None;self.last_policies={};self.last_quality={}
        self.max_gap=0.;self.max_hand_regret=0.;self.seconds=0.;self.solve_work=0
        device=full.device
        inverse=torch.empty(1<<full.remaining,device=device,dtype=torch.long)
        inverse[torch.tensor(full.masks,device=device)]=torch.arange(full.n,device=device)
        masks=torch.tensor(trunk.masks,device=device)
        parent_global=inverse[masks[trunk.parent]]
        self.trunk_edges=full.offsets[parent_global]+torch.arange(trunk.e,device=device)-trunk.offsets[trunk.parent]
        self.groups={}
        actor=(trunk.actor+trunk.depth)%2
        covered=torch.zeros(full.e,device=device,dtype=torch.long)
        covered.index_add_(0,self.trunk_edges,torch.ones_like(self.trunk_edges))
        for last in trunk.lasts[trunk.boundary].unique().tolist():
            ix=(trunk.lasts[trunk.boundary]==last).nonzero().flatten()
            roots=trunk.boundary[ix];tree=Tree(full.d,full.t,last,actor)
            local=torch.tensor(tree.masks,device=device)
            nodes=inverse[masks[roots,None] | (local[None]<<(last-full.last))]
            edges=full.offsets[nodes[:,tree.parent]]+torch.arange(tree.e,device=device)-tree.offsets[tree.parent]
            covered.index_add_(0,edges.flatten(),torch.ones_like(edges.flatten()))
            self.groups[last]=(ix,tree,edges)
        if not bool((covered==1).all()):raise AssertionError('Every full-game edge must be covered exactly once')

    def terminal_solve(self,tree,x,y,updates):
        if tree.device.type=='cuda':
            from scripts.pbs18_terminal_gpu import solve_terminal
            return solve_terminal(tree,x,y,updates=updates,cache=self.cache)
        return tree.solve(x,y,updates=updates,graph=False)

    @torch.no_grad()
    def __call__(self,last,x,y,actor):
        if len(x)!=len(self.trunk.boundary):raise ValueError('This diagnostic expects one opening PBS')
        if actor!=(self.trunk.actor+self.trunk.depth)%2:raise ValueError('Wrong continuation actor')
        if not torch.equal(last,self.trunk.lasts[self.trunk.boundary]):raise ValueError('Wrong boundary order')
        x=valid_range(x);y=valid_range(y)
        if self.previous is not None and torch.equal(x,self.previous[0]) and torch.equal(y,self.previous[1]):
            self.hits+=1
            return self.last_values
        started=time.perf_counter();values=[torch.empty_like(x),torch.empty_like(y)]
        policies={};quality={}
        for last,(ix,tree,edges) in self.groups.items():
            xx=x[ix];yy=y[ix];count=len(ix)
            policy=xx.new_empty((count,tree.e,tree.h))
            gaps=xx.new_full((count,),float('inf'));cost=torch.zeros(count,device=xx.device,dtype=torch.long)
            hand_regret=xx.new_zeros(count)
            pending=torch.arange(count,device=xx.device);updates=self.updates
            while len(pending):
                result=self.terminal_solve(tree,xx[pending],yy[pending],updates)
                gap=result['gap_percent'];gaps[pending]=gap;cost[pending]=updates
                if not bool(torch.isfinite(gap).all()) or not all(bool(torch.isfinite(v).all()) for v in result['br_values']):
                    raise RuntimeError(f'Nonfinite oracle result at last={last}')
                policy[pending]=result['policy']
                for seat in (0,1):values[seat][ix[pending]]=result['br_values'][seat]
                # A diagnostic, not an acceptance criterion: zero-own-reach
                # hands need BR values, not optimal on-policy play.
                hand_regret[pending]=torch.stack([(result['br_values'][s]-result['values'][s]).amax(1) for s in (0,1)]).amax(0)
                self.solve_work+=len(pending)*updates
                failed=gap>self.tolerance
                if not bool(failed.any()):break
                self.log(kind='oracle_retry',call=self.calls+1,last=last,roots=len(pending),
                         failed=int(failed.sum()),updates=updates,max_gap=float(gap.max()))
                if updates>=self.max_updates:
                    raise RuntimeError(f'Oracle last={last}: max gap {float(gap.max())} exceeds {self.tolerance}pp at {updates} updates')
                pending=pending[failed];updates=min(self.max_updates,4*updates)
                del result
            policies[last]=policy
            quality[last]=dict(roots=count,gap_max=float(gaps.max()),gap_mean=float(gaps.mean()),
                               updates_max=int(cost.max()),updates_sum=int(cost.sum()),hand_regret_max=float(hand_regret.max()))
            self.max_gap=max(self.max_gap,float(gaps.max()))
            self.max_hand_regret=max(self.max_hand_regret,float(hand_regret.max()))
        self.calls+=1;elapsed=time.perf_counter()-started;self.seconds+=elapsed
        self.previous=(x.clone(),y.clone());self.last_values=tuple(values)
        self.last_policies=policies;self.last_quality=quality
        if self.calls==1 or self.calls%8==0:
            self.log(kind='oracle_progress',calls=self.calls,cache_hits=self.hits,seconds=self.seconds,
                     last_seconds=elapsed,accepted_gap_max=self.max_gap,quality=quality)
        return self.last_values

    @torch.no_grad()
    def extend(self,opening,x,y):
        """Copy this exact opening and its matching terminal continuations."""
        reaches=self.trunk.reaches(opening,x,y);ids=self.trunk.boundary
        values=self(self.trunk.lasts[ids],reaches[0][0,ids],reaches[1][0,ids],
                    (self.trunk.actor+self.trunk.depth)%2)
        full=self.full.uniform.clone();full[:,self.trunk_edges]=opening
        for last,(_,tree,edges) in self.groups.items():
            full[:,edges.flatten()]=self.last_policies[last].reshape(1,-1,tree.h)
        return full,values


def conditional_error(d,x,y,pred,truth):
    x=valid_range(x);y=valid_range(y)
    m=[normalize(x*(y@d.T)),normalize(y*(x@d))]
    return dict(weighted_rmse=float(torch.stack([((a-b).square()*w).sum(1) for a,b,w in zip(pred,truth,m)]).mean().sqrt()),
                all_hand_rmse=float(torch.stack([(a-b).square() for a,b in zip(pred,truth)]).mean().sqrt()),
                max_abs=float(torch.stack([(a-b).abs().max() for a,b in zip(pred,truth)]).max()))
