"""Adaptive public-frontier HALF0 search for a frozen-attacker diagnostic.

All legal actions remain. A public PBS determines the selected tree before
the private played iterate is drawn. Keep that entire selected block. This
wrapper does NOT claim compatibility with BlockPopulation's fixed-depth own-D1
construction; use only against the unchanged N006 attacker for now.
"""
import gc
import torch
from scripts.pbs_dense_collection import DenseDataSearch
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree,frontier_features,select_frontiers,filter_frontiers


@torch.no_grad()
def choose_growing_tree(d,t,net,last,actor,x,y,*,fraction=.1,probe_updates=128,passes=2,log=None):
    assert len(x)==1 and passes>=1
    extensions=[];total_budget=None;used=0;diagnostics=[]
    for i in range(passes):
        tree=SelectiveFrontierTree(d,t,last,actor,extensions=extensions)
        engine=SeatHalfEngine(tree,net,1,graph=x.is_cuda,stable_numerics=True)
        engine.run(x,y,probe_updates,values=False,log=log)
        p=tree.normalize_strategy(engine.sums[0])
        features=frontier_features(tree,p,x,y)
        features=filter_frontiers(features,lambda m:m.bit_count()==2)
        if total_budget is None:total_budget=int(features['cost'].sum()*fraction)
        target=total_budget*(i+1)//passes
        selected=select_frontiers(features,len(features['masks']),'reach',edge_budget=target-used)
        costs={m:int(c) for m,c in zip(features['masks'],features['cost'].tolist())}
        used+=sum(costs[m] for m in selected);extensions+=selected
        diagnostics.append(dict(pass_index=i,selected=len(selected),used_edges=used,target_edges=target))
        del engine,p,features,tree;gc.collect()
        if x.is_cuda:torch.cuda.empty_cache()
    return SelectiveFrontierTree(d,t,last,actor,extensions=extensions),diagnostics


class AdaptiveHalfSearch(DenseDataSearch):
    def __init__(self,*args,fraction=.1,probe_updates=128,passes=2,**kw):
        super().__init__(*args,**kw)
        self.fraction,self.probe_updates,self.passes=fraction,probe_updates,passes
        self.active_tree=None;self.last_selection=None

    def tree(self,last,actor):
        if self.active_tree is not None and (last,actor)==(self.active_tree.last,self.active_tree.actor):
            return self.active_tree
        return super().tree(last,actor)

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if self.terminal(last) or self.depth(last)>2:
            self.active_tree=None;self.last_selection=None
            return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        assert len(x)==1,'Per-PBS topology is not a fixed-depth batched attacker implementation'
        tree,diagnostics=choose_growing_tree(self.d,self.t,self.net,last,actor,x,y,
            fraction=self.fraction,probe_updates=self.probe_updates,passes=self.passes,log=kw.get('log'))
        self.active_tree=tree;self.last_selection=diagnostics
        engine=SeatHalfEngine(tree,self.net,1,graph=x.is_cuda,stable_numerics=True)
        result=engine.run(x,y,updates,draws,values,trace=trace,log=kw.get('log'))
        # clear() may release solver workspaces, but must retain the chosen
        # topology until the whole block is played. Never rebuild it mid-block.
        self.deep_engine=engine;self.deep_key=(last,actor,1)
        result['forest']=tree
        return result
