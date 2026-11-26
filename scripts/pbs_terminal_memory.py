"""Memory-bounded finalization of complete terminal CFR+ diagnostics.

No policy sampling is needed for a local equilibrium certificate. Retain
linear, own-reach averaged totals, release CUDA solver graphs, normalize one
public layer at a time, then evaluate each best response separately.
"""
import gc
import time
import torch
from scripts.pbs18_core import Tree
from scripts.pbs_call_depth import LayerCallDepthEngine


@torch.no_grad()
def normalize_layers(totals,layers):
    policy=torch.empty_like(totals)
    for _,start,end,view in layers:
        policy[:,start:end]=Tree.normalize_strategy(view,totals[:,start:end])
    return policy


@torch.no_grad()
def single_reach(tree,p,root,seat):
    r=p.new_zeros((len(p),tree.n,tree.h));r[:,0]=root
    for level in tree.levels:
        edges=level['raises'];parents=tree.parent[edges];children=tree.child[edges]
        r[:,children]=r[:,parents]*(p[:,edges] if level['actor']==seat else 1.)
    return r


@torch.no_grad()
def terminal_certificate(tree,p,x,y):
    assert not len(tree.boundary)
    mass=(x*(y@tree.d.T)).sum(1)
    best=[];ev=None
    for seat in (0,1):
        own=x if seat==0 else y;other=y if seat==0 else x
        reach=single_reach(tree,p,other,1-seat)
        if seat==0:
            v,q=tree.backup_one(p,reach,seat)
            ev=(v[:,0]*own).sum(1)/mass
            del v,q
        v,q=tree.backup_one(p,reach,seat,br=True)
        best.append((v[:,0]*own).sum(1)/mass)
        del v,q,reach
    return dict(gap_percent=50*(best[0]+best[1]),
                p1_win=50*(1-best[1]),p2_win=50*(1-best[0]),ev=ev)


@torch.no_grad()
def solve_terminal_reference(tree,x,y,updates,log=None):
    engine=LayerCallDepthEngine(tree,len(x),graph=True)
    engine.prepare(x,y);engine.reset(x,y)
    started=time.perf_counter()
    for it in range(1,updates+1):
        if engine.graph is None:engine.step()
        else:
            engine.average_graph.replay();engine.graph.replay()
        if log and (it==1 or it%64==0):
            log(kind='terminal_reference',last=tree.last,update=it,updates=updates,
                seconds=time.perf_counter()-started)
    if x.is_cuda:torch.cuda.synchronize()
    totals=engine.sums;layers=engine.layers
    del engine;gc.collect()
    if x.is_cuda:torch.cuda.empty_cache()
    policy=normalize_layers(totals,layers)
    del totals,layers;gc.collect()
    if x.is_cuda:torch.cuda.empty_cache()
    return policy,terminal_certificate(tree,policy,x,y)
