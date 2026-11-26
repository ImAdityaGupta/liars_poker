"""Current-belief CFR+ backups for half-mixture residual learning.

The value model predicts conditional P1/P2 utilities at the CURRENT PBS.
Multiply by current opponent counterfactual mass exactly once. No temporal
finite difference of values and no multiplication by the CFR iteration count.
Pre-update linear sampling and average-policy whole-block handoff are retained.
"""
from functools import partial
import torch
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,SimplePersistentLeaf
from scripts.pbs_baseline_learning import HalfBroadSearch
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs55_query_learning import frontier_queries
from scripts.pbs_cfr_avg_numerics import centered_advantages,tree_advantages


class CurrentHalfEngine(SimpleLeafEngine):
    def __init__(self,tree,net,*args,**kw):
        super().__init__(tree,net,*args,mode='half' if getattr(net,'zero_residual',False) else 'learned',**kw)

    def leaf_values(self,ranges,need):return self.direct_values(ranges,need)

    def step(self):
        if not self.avg_ready:return
        t=self.counter+1;weight=t*(t+1)/2
        self.iterate[0].copy_(self.p0);self.iterate[1].copy_(self.p1)
        for seat in (0,1):
            self.phase=seat
            for total,avg,p in zip(self.sums[seat],self.averages[seat],(self.p0,self.p1)):
                total.add_(t*p);avg.copy_(total/weight)
            if seat==0:
                chosen=t==self.draws
                for dst,p in zip((self.chosen0,self.chosen1),(self.p0,self.p1)):
                    dst.copy_(torch.where(chosen.reshape((len(chosen),)+(1,)*(p.ndim-1)),p,dst))
                for dst,p in zip(self.sample_belief,self.averages[0]):
                    dst.copy_(torch.where(chosen.reshape((len(chosen),)+(1,)*(p.ndim-1)),p,dst))
            if self.observing:
                q=frontier_queries(self,self.real_rows,self.capture.generator)
                if q is not None:
                    q['query_phase']=torch.full_like(q['last'],seat);self.capture.record(q)
            q0,q1,_=self.backup(seat)
            if seat==self.a:
                adv=centered_advantages(q0,self.p0,1,self.legal0)
                self.reg0.add_(adv).clamp_min_(0)
                self.p0.copy_(self.normalize(self.reg0,self.legal0,self.uniform0,1))
            else:
                adv=centered_advantages(q1,self.p1,2,self.legal1)
                self.reg1.add_(adv).clamp_min_(0)
                self.p1.copy_(self.normalize(self.reg1,self.legal1,self.uniform1,2))
        self.counter.add_(1)


class CurrentHalfBroadEngine(BroadAvgEngine):
    def __init__(self,tree,net,batch=1,**kw):
        super().__init__(tree,net,batch,**kw)
        lasts=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        self.leaf=SimplePersistentLeaf(net,lasts,(tree.actor+tree.depth)%2,chunk=kw.get('chunk',2048),learned=not getattr(net,'zero_residual',False))
        self.share_graph_pool=True

    def counterfactual(self,last,x,y,actor):return self.leaf(x,y,self.phase,self.fresh)

    def step(self,observer=None,query=False):
        tree=self.tree;t=self.counter+1
        for seat in (0,1):
            self.phase=seat;reach=tree.reaches(self.p,self.ones,self.ones)
            own=torch.where(self.actor_mask,reach[0][:,tree.parent],reach[1][:,tree.parent])
            self.sums[seat].add_(t*own*self.p);del own
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            if seat==0 and observer is not None:observer(self.p,tree.normalize_strategy(self.sums[0]))
            if query:self._queries(reach)
            leaves=tree.leaves(reach,self) if len(tree.boundary) else None
            _,q=self.backup_seat(self.p,reach,seat,None if leaves is None else leaves[seat]);del leaves,reach
            adv=tree_advantages(tree,q,self.p);ix=self.masks[seat]
            self.reg[:,ix]=(self.reg[:,ix]+adv[:,ix]).clamp_min(0);del adv,q
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)


class CurrentHalfSearch(HalfBroadSearch):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.engine_type=partial(CurrentHalfEngine,refresh=self.refresh_interval,capture=self.capture,stable_numerics=True,
                                 share_graph_pool=True)

    def batch(self,last,actor):
        if last>=0 and not self.terminal(last):
            depth=self.depth(last)
            anchors=sorted((int(k.split(':')[1]),v) for k,v in self.batch_tuning.items()
                           if int(k.split(':')[0])==depth and int(k.split(':')[1])<=last)
            if anchors:return anchors[-1][1]
        return super().batch(last,actor)

    def _engine(self,last,actor,n):
        if self.terminal(last):return super()._engine(last,actor,n)
        key=last,actor,n
        if key!=self.deep_key:
            self.clear();self.deep_engine=CurrentHalfBroadEngine(self.tree(last,actor),self.net,n,
                refresh=self.refresh_interval,graph=last>=0,chunk=2048,stable_numerics=True)
            self.deep_engine.log_every=32;self.deep_engine.opening_query_shots=64;self.deep_key=key
        return self.deep_engine
