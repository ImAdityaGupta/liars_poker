"""Experimental half-mixture search with exact average/current reweighting.

No neural values. Continuation actions are optimized at average beliefs, then
their fixed-payoff values are contracted with current counterfactual factors.
Unlike modified CFR-AVG, this needs no finite difference of moving values.
"""
from functools import partial
import torch
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_baseline_learning import HalfBroadSearch
from scripts.pbs_simple_leaf_search import HalfStencil
from scripts.pbs_half_oracle_audit import HalfOracleEngine,score_half_choice
from scripts.pbs_cfr_avg_numerics import tree_advantages


class ExactHalfLeaf:
    def __init__(self,net,last,actor,chunk=2048):
        self.actor=actor;self.parts=[]
        call=(net.call_payoff if actor==0 else net.call_payoff.transpose(1,2)).contiguous()
        for claim in sorted(set(last.tolist())):
            for ids in torch.where(last==claim)[0].split(chunk):
                self.parts.append((ids,HalfStencil(net.deal,call,last[ids],actor,canonical_call=True)))

    def values(self,average,current,need=None):
        ax,ay=average if self.actor==0 else average[::-1]
        x,y=current if self.actor==0 else current[::-1]
        needed=None if need is None else (0 if need==self.actor else 1)
        result=[torch.zeros_like(x),torch.zeros_like(y)]
        for ids,stencil in self.parts:
            values=score_half_choice(stencil,ay[ids],x[ids],y[ids],needed)
            for seat in (0,1):
                if values[seat] is not None:result[seat][ids]=values[seat]
        return tuple(result) if self.actor==0 else tuple(result[::-1])


class ExactHalfBroadEngine(BroadAvgEngine):
    def __init__(self,tree,net,batch=1,**kw):
        super().__init__(tree,net,batch,**kw)
        last=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        self.oracle=ExactHalfLeaf(net,last,(tree.actor+tree.depth)%2,chunk=kw.get('chunk',2048))

    def counterfactual(self,last,x,y,actor):
        # Used only for final-average value reporting, not CFR updates.
        return self.oracle.values((x,y),(x,y))

    def step(self,observer=None,query=False):
        tree=self.tree;t=self.counter+1
        for seat in (0,1):
            self.phase=seat
            reach=tree.reaches(self.p,self.ones,self.ones)
            own=torch.where(self.actor_mask,reach[0][:,tree.parent],reach[1][:,tree.parent])
            self.sums[seat].add_(t*own*self.p);del own
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            average=tree.normalize_strategy(self.sums[seat])
            if seat==0 and observer is not None:observer(self.p,average)
            average_reach=tree.reaches(average,self.x,self.y);del average
            if query:self._queries(average_reach)
            leaves=None
            if len(tree.boundary):
                raw_average=tuple(r[:,tree.boundary].reshape(-1,tree.h) for r in average_reach)
                raw_current=tuple(r[:,tree.boundary].reshape(-1,tree.h) for r in reach)
                leaves=self.oracle.values(raw_average,raw_current,seat)[seat].reshape(self.batch,-1,tree.h)
            del average_reach
            _,q=self.backup_seat(self.p,reach,seat,leaves);del reach,leaves
            advantage=tree_advantages(tree,q,self.p);ix=self.masks[seat]
            self.reg[:,ix]=(self.reg[:,ix]+advantage[:,ix]).clamp_min(0)
            del advantage,q
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)


class ExactHalfSearch(HalfBroadSearch):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.engine_type=partial(HalfOracleEngine,oracle_mode='average_exact',refresh=self.refresh_interval,
                                 capture=self.capture,stable_numerics=True)

    def _engine(self,last,actor,n):
        if self.terminal(last):return super()._engine(last,actor,n)
        key=last,actor,n
        if key!=self.deep_key:
            self.clear()
            self.deep_engine=ExactHalfBroadEngine(self.tree(last,actor),self.net,n,refresh=1,
                graph=last>=0,chunk=2048,stable_numerics=True)
            self.deep_engine.log_every=16;self.deep_engine.opening_query_shots=64;self.deep_key=key
        return self.deep_engine
