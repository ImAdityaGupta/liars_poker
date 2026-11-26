"""Grow-solve-grow at every public block, including the shared opening.

Selection uses only public beliefs. Final iterate sampling starts afresh on the
fixed final topology; growth iterates never enter the played mixture.
"""
from math import comb
import gc
import time
import numpy as np
import torch
from scripts.pbs_rectangular_search import PublicTree, RectEngine, compact_root
from scripts.pbs_recursive_growth import FullHandRows, synchronize


def edge_count(remaining, depth=4, opening=False):
    """Match PublicTree, including forced CALL at a maximum-claim frontier."""
    raises = sum(comb(remaining, j) for j in range(1, min(depth, remaining)+1))
    calls = int(not opening)+sum(comb(remaining, j) for j in range(1, min(depth-1, remaining)+1))
    if remaining >= depth: calls += comb(remaining-1, depth-1)
    return raises+calls


def select_growth(tree, reach, deviation, budget, max_depth, share=.25):
    ids = tree.boundary.cpu().tolist()
    masks = [tree.masks[i] for i in ids]
    remaining = (tree.k-tree.lasts[tree.boundary]-1).cpu().numpy()
    costs = remaining*(remaining+5)//2
    ordinary = reach.mean(0).cpu().numpy()
    threat = deviation.mean(0).cpu().numpy()
    eligible = np.array([m.bit_count()+2 <= max_depth and costs[i] > 0 for i,m in enumerate(masks)])
    selected = set(); used = 0
    for score, cap in ((threat, int(budget*share)), (ordinary, budget)):
        # Stable sort preserves the original deterministic topology tie order.
        for i in np.argsort(-score, kind='stable'):
            if not eligible[i] or i in selected or score[i] <= 0: continue
            cost = int(costs[i])
            if used+cost <= cap: selected.add(int(i)); used += cost
    chosen = sorted(selected)
    return [masks[i] for i in chosen], used, dict(
        selected=len(chosen), ordinary_reach=float(ordinary[chosen].sum()),
        deviation_reach=float(threat[chosen].sum()),
        frontier_ordinary_reach=float(ordinary.sum()),
        # max of two unilateral distributions; its total need not be <=1.
        frontier_deviation_score=float(threat.sum()))


class GSGTree(PublicTree):
    """Normalize only at acting decision nodes, never allocate for leaf nodes."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.decision_nodes=[];self.decision_parent=[]
        for seat in (0,1):
            nodes,inverse=torch.unique(self.parents[seat],sorted=True,return_inverse=True)
            self.decision_nodes.append(nodes);self.decision_parent.append(inverse)

    def normalize(self,z,seat):
        parents=self.decision_parent[seat]
        mass=z.new_zeros(len(z),len(self.decision_nodes[seat]),z.shape[-1])
        mass.index_add_(1,parents,z);total=mass[:,parents]
        return torch.where(total>0,z/total.clamp_min(torch.finfo(z.dtype).tiny),
            (1/self.degrees[self.parents[seat]].to(z.dtype))[None,:,None])


class GSGEngine(RectEngine):
    def step(self,observer=None):
        tr=self.tree;t=self.counter+1
        if not isinstance(tr,GSGTree):return super().step(observer)
        for seat in (0,1):
            reach=tr.reaches(self.p,*self.ones)
            if seat==0:
                for s in (0,1):self.sums[s].add_(t*reach[s][:,tr.parents[s]]*self.p[s])
                if observer is not None:
                    observer(self.p,tuple(self.sums) if getattr(self,'raw_beliefs',False) else self.average())
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            leaves=self.leaves(reach,seat) if len(tr.boundary) else None
            values,q=self.backup(self.p,reach,seat,leaves)
            del values,leaves,reach
            parents=tr.decision_parent[seat];groups=len(tr.decision_nodes[seat])
            delta=q-q[:,tr.anchor[seat]]
            mass=q.new_zeros(self.batch,groups,self.hands[seat]);weighted=torch.zeros_like(mass)
            mass.index_add_(1,parents,self.p[seat]);weighted.index_add_(1,parents,delta*self.p[seat])
            advantage=delta-(weighted/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,parents]
            del delta,weighted
            scale=torch.zeros_like(mass);del mass
            scale.scatter_reduce_(1,parents[None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
            advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:,parents],advantage,0.)
            del scale,q
            self.reg[seat].add_(advantage).clamp_min_(0);del advantage
            self.p[seat].copy_(tr.normalize(self.reg[seat],seat))
        self.counter.add_(1)

    @torch.no_grad()
    def stream(self, x, y, updates, requests, consume, log=None, raw_beliefs=False):
        """Stream selected pre-update iterates without storing full traces."""
        self.prepare_graph(x,y); self.reset(x,y);self.raw_beliefs=raw_beliefs
        requests = {int(k):v for k,v in requests.items()}
        assert all(1 <= k <= updates for k in requests)
        began = time.perf_counter()
        for it in range(1, updates+1):
            if it in requests:
                self.step(lambda p,b: consume(it, requests[it], p,b))
            elif self.graph is not None: self.graph.replay()
            else: self.step()
            if log and (it == 1 or it % 16 == 0 or it == updates):
                synchronize(x.device)
                log(kind='final_solve', update=it, updates=updates, seconds=time.perf_counter()-began)


class GSGSearch:
    def __init__(self, d, truth, *, growth_ratio=1., passes=3, selection_updates=32,
                 max_depth=8, mass_budget=1e-4, deviation_share=.25,
                 terminal_cutoff=12, graph=True, leaf_chunk=1024, log=None):
        self.d,self.t=d,truth
        self.growth_ratio=growth_ratio;self.passes=passes;self.selection_updates=selection_updates
        self.max_depth=max_depth;self.mass_budget=mass_budget;self.deviation_share=deviation_share
        self.terminal_cutoff=terminal_cutoff;self.graph=graph;self.leaf_chunk=leaf_chunk
        self.log=log or (lambda **kw:None)
        self.last_metrics=None

    @torch.no_grad()
    def prepare(self, last, actor, x, y, *, extensions=None):
        start=time.perf_counter(); remaining=self.t.shape[-1]-last-1
        # Initial PBS has no support pruning. Later compression is conditional
        # on the carried PBS and is not a whole-game safety guarantee.
        budget=0. if last < 0 else self.mass_budget
        cd,ct,cx,cy,mapping=compact_root(self.d,self.t,x,y,budget)
        terminal=remaining <= self.terminal_cutoff
        depth=max(2,2*((remaining+1)//2)) if terminal else 4
        base=edge_count(remaining,depth,last < 0)
        extra=int(base*self.growth_ratio)
        stages=[]; used=0
        frozen=extensions is not None; extensions=list(extensions or [])
        passes=0 if terminal or frozen else self.passes
        for stage in range(passes):
            self.log(kind='growth_setup', last=last, stage=stage, stages=passes, base_edges=base,
                     target_edges=base+extra, added_edges=used)
            t0=time.perf_counter()
            tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
            engine=GSGEngine(tree,cd,ct,len(cx),graph=self.graph and last>=0,leaf_chunk=self.leaf_chunk)
            synchronize(self.d.device); setup=time.perf_counter()-t0;t0=time.perf_counter()
            engine.stream(cx,cy,self.selection_updates,{},lambda *args:None,
                log=lambda **kw:self.log(**(dict(last=last,stage=stage,stages=passes)|kw|dict(kind='growth_solve'))))
            synchronize(self.d.device); solve=time.perf_counter()-t0;t0=time.perf_counter()
            reach,deviation=engine.frontier_scores(self.deviation_share>0)
            new,cost,coverage=select_growth(tree,reach,deviation,
                extra*(stage+1)//passes-used,self.max_depth,self.deviation_share)
            extensions.extend(new);used+=cost
            synchronize(self.d.device)
            row=dict(stage=stage,edges=tree.e,added_edges=used,setup_seconds=setup,
                     solve_seconds=solve,selection_seconds=time.perf_counter()-t0,**coverage)
            stages.append(row);self.log(kind='growth_complete',last=last,**row)
            del reach,deviation,engine,tree
            # Release completed CUDA graphs before allocating a larger tree.
            gc.collect()
            if self.d.is_cuda:torch.cuda.empty_cache()
        self.log(kind='final_setup',last=last,base_edges=base,target_edges=base+extra)
        tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
        engine=GSGEngine(tree,cd,ct,len(cx),graph=self.graph and last>=0,leaf_chunk=self.leaf_chunk)
        metrics=dict(last=last,actor=actor,base_edges=base,edges=tree.e,nodes=tree.n,
            extensions=extensions,depth=tree.depth,hands=list(cd.shape),
            discarded_mass=mapping['discarded_mass'].cpu().tolist(),stages=stages,
            setup_growth_seconds=time.perf_counter()-start,
            boundary_depths=sorted({tree.masks[i].bit_count() for i in tree.boundary.cpu().tolist()}))
        self.last_metrics=metrics
        return engine,cx,cy,mapping,metrics

    @torch.no_grad()
    def sampled_block(self,last,actor,x,y,updates,draw):
        engine,cx,cy,mapping,metrics=self.prepare(last,actor,x,y)
        result={}
        def consume(it,unused,p,b):
            result.update(policy=tuple(z.clone() for z in p),belief=tuple(z.clone() for z in b))
        # Later updates cannot change the already chosen pre-update iterate.
        engine.stream(cx,cy,int(draw),{int(draw):None},consume,log=self.log)
        result.update(tree=engine.tree,mapping=mapping,metrics=metrics)
        result['rows']=FullHandRows(engine.tree,result['policy'],mapping,self.d,self.t,x,y)
        result['belief_rows']=FullHandRows(engine.tree,result['belief'],mapping,self.d,self.t,x,y)
        del engine;gc.collect()
        return result
