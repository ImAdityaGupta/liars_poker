"""Stream opening CFR iterates without retaining a full policy trace.

CALL payoff matrices are shared by claim. All legal raises remain present.
The observer must consume the current policy synchronously (it is mutated).
"""
import time
import torch
from scripts.pbs18_core import Tree


class OpeningEngine:
    def __init__(self, tree, net):
        self.tree=tree;self.net=net
        self.p=tree.uniform.clone();self.reg=torch.zeros_like(self.p)
        self.root=tree.d.new_full((1,tree.h),1/tree.h)
        self.masks=[(tree.actors[tree.parent]==s).nonzero().flatten() for s in (0,1)]

    @torch.no_grad()
    def step(self):
        tree=self.tree
        for s in (0,1):
            r=tree.reaches(self.p,self.root,self.root)
            v,q=tree.backup(self.p,r,model=self.net if len(tree.boundary) else None)
            ix=self.masks[s]
            self.reg[:,ix]=(self.reg[:,ix]+q[s][:,ix]-v[s][:,tree.parent[ix]]).clamp_min(0)
            # Release backups before allocating normalization temporaries.
            del r,v,q
            self.p.copy_(tree.normalize_strategy(self.reg))

    @torch.no_grad()
    def run(self, updates, observe, log=lambda **kw:None):
        start=time.perf_counter()
        for i in range(1,updates+1):
            self.step();observe(i,self.p)
            if i==1 or i%8==0 or i==updates:
                if self.tree.device.type=='cuda':torch.cuda.synchronize()
                log(kind='opening_cfr',iteration=i,updates=updates,
                    seconds=time.perf_counter()-start,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if self.tree.device.type=='cuda' else 0.)


def stream_opening(search,depth,updates,draws,advance,packed,log):
    """Advance preassigned trajectories under their sampled private iterate."""
    tree=Tree(search.d,search.t,-1,0,depth=depth,shared_calls=True)
    packed.cache[-1]={k:getattr(tree,k).cpu().numpy() for k in ('offsets','degrees','column','child')}
    packed.cache[-1]['e']=tree.e
    log(kind='opening_tree_ready',depth=depth,nodes=tree.n,edges=tree.e,leaves=len(tree.boundary))
    engine=OpeningEngine(tree,search.net)
    wanted=draws.cpu().numpy()
    import numpy as np
    groups={int(i):np.flatnonzero(wanted==i) for i in np.unique(wanted)}
    def observe(i,p):
        if i in groups:advance(groups[i],-1,p,steps=depth,shared=True)
    engine.run(updates,observe,log)
    del engine,tree
    if search.d.device.type=='cuda':torch.cuda.empty_cache()
