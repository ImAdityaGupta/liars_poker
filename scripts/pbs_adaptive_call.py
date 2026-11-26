"""Budgeted deterministic search; no learned or opponent policy proposal."""
import gc
from math import comb
import torch
from scripts.pbs_call_depth import CallTree, CallDepthSearch


def edge_count(remaining, depth, opening=False):
    return sum(comb(remaining,j)+comb(remaining,j+1) for j in range(min(depth-1,remaining)+1))-(1 if opening else 0)


def adaptive_depth(remaining, terminal_cutoff=12, edge_budget=80000):
    if remaining<=terminal_cutoff:return 2*((remaining+2)//2)
    depth=4
    for candidate in (6,8,10):
        if edge_count(remaining,candidate)<=edge_budget:depth=candidate
        else:break
    return depth


class AdaptiveCallSearch(CallDepthSearch):
    def __init__(self,*args,terminal_cutoff=12,edge_budget=80000,opening_extensions=(),**kw):
        super().__init__(*args,depth=4,**kw)
        self.terminal_cutoff=terminal_cutoff;self.edge_budget=edge_budget
        self.opening_extensions=tuple(opening_extensions)

    def tree(self,last,actor):
        key=last,actor
        if key not in self.trees:
            depth=4 if last<0 else adaptive_depth(self.t.shape[-1]-last-1,self.terminal_cutoff,self.edge_budget)
            self.trees[key]=CallTree(self.d,self.t,last,actor,depth,
                self.opening_extensions if last<0 else ())
        return self.trees[key]

    def cap(self,last):
        if last<0:return 1
        # Bound live edge-hand tensors, including extracted policies/graphs.
        edges=self.tree(last,0).e
        cap=max(1,min(256,300000//max(edges,1)))
        return 2**(cap.bit_length()-1)


@torch.no_grad()
def choose_opening_extensions(search,updates=128,max_extensions=256,extra_edge_budget=200000,seed=151551):
    """Rank frontier public reach under our own average shallow policy.

    Reserve one eighth of slots for random positive-reach alternatives.
    Selection is completed before the main solve, whose regrets start fresh.
    """
    root=search.d.new_full((1,len(search.d)),1/len(search.d))
    engine=search._engine(-1,0,1);engine.run(root,root,updates,values=False)
    tree=engine.tree;p=tree.normalize_strategy(engine.sums)
    reaches=tree.reaches(p,root,root)
    score=torch.zeros(tree.e,device=search.d.device)
    ends=((tree.child<0)&(tree.column>0)).nonzero().flatten()
    # Chunk the large opening frontier; never allocate edge x hand x hand.
    for ids in ends.split(4096):
        parent=tree.parent[ids];actor=tree.actors[parent]
        a=reaches[0][:,parent];b=reaches[1][:,parent]
        a=a*torch.where((actor==0)[None,:,None],p[:,ids],1.)
        b=b*torch.where((actor==1)[None,:,None],p[:,ids],1.)
        score[ids]=((a@search.d)*b).sum(-1)[0]
    candidates=ends[(score[ends]>0)&(tree.column[ends]<tree.k-1)]
    ordered=candidates[torch.argsort(score[candidates],descending=True)].tolist()
    rng=torch.Generator().manual_seed(seed)
    reserve=max_extensions//8;head=ordered[:max_extensions-reserve]
    tail=ordered[max_extensions-reserve:]
    if tail:head += [tail[i] for i in torch.randperm(len(tail),generator=rng)[:reserve].tolist()]
    chosen=[];cost=0;mass=0.
    for edge in head:
        claim=int(tree.column[edge])-1;remaining=tree.k-claim-1
        added=edge_count(remaining,2)
        if cost+added>extra_edge_budget:continue
        mask=tree.masks[int(tree.parent[edge])]|(1<<claim)
        chosen.append(mask);cost+=added;mass+=float(score[edge])
    result=dict(prefixes=chosen,extra_edges=cost,selected=len(chosen),
        reach_mass=mass/float((root*(root@search.d.T)).sum()),proposal_updates=updates)
    search.clear();del engine,p,reaches;gc.collect()
    if search.d.is_cuda:torch.cuda.empty_cache()
    return result
