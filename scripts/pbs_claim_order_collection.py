"""Topological collection: merge all arrivals before solving each public root.

Claims strictly increase. Reordering independent random draws preserves the
sampling law, but does not promise identical trajectories to stage scheduling.
Every sampled root (including duplicates) retains its target multiplicity.
"""
import time
import torch
from scripts.pbs18_block_learning import draw_iterations,row
from scripts.pbs30_sampling import advance_block

@torch.no_grad()
def collect(search,episodes,updates,log):
    started=time.perf_counter();h,k=len(search.d),search.t.shape[-1]
    root=search.d.new_full((1,h),1/h);pending={};records=[]
    states=0;fallbacks=0;impossible=0;groups=0
    def enqueue(child,last):
        nonlocal fallbacks,impossible
        fallbacks+=child['fallbacks'];impossible+=child['impossible_joint']
        keys=sorted(set(zip(child['last'].tolist(),child['actor'].tolist())))
        for claim,actor in keys:
            assert claim>last,'Collection must be topological'
            ids=((child['last']==claim)&(child['actor']==actor)).nonzero().flatten()
            pending.setdefault((claim,actor),[]).append((child['x'][ids],child['y'][ids]))
    tree=search.tree(-1,0);solved=search.solve(-1,0,root,root,updates,trace=True)
    records.append(row(tree,root,root,solved['values'],episodes));states=1
    draws=draw_iterations(episodes,updates,root.device)-1
    # Bound opening policy expansion: 246 hands doubles its memory footprint.
    for begin in range(0,episodes,64):
        ids=draws[begin:begin+64];n=len(ids)
        enqueue(advance_block(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1),.25),-1)
    del solved
    log(kind='collection_stage',stage=0,targets=states,pending=sum(len(x) for parts in pending.values() for x,y in parts),seconds=time.perf_counter()-started)
    for last in range(k):
        for actor in (0,1):
            parts=pending.pop((last,actor),None)
            if not parts:continue
            x=torch.cat([v[0] for v in parts]);y=torch.cat([v[1] for v in parts]);del parts
            tree=search.tree(last,actor);batch=search.batch(last,actor);begin_time=time.perf_counter()
            draws=draw_iterations(len(x),updates,root.device)
            for begin in range(0,len(x),batch):
                xx,yy=x[begin:begin+batch],y[begin:begin+batch]
                result=search.solve(last,actor,xx,yy,updates,draws[begin:begin+batch])
                assert all(bool(torch.isfinite(v).all()) for v in result['values'])
                records.append(row(tree,xx,yy,result['values']));states+=len(xx)
                enqueue(advance_block(tree,result['sampled_policy'],xx,yy,.25),last)
            groups+=1
            log(kind='collection_group',last=last,actor=actor,roots=len(x),batch=batch,targets=states,
                seconds=time.perf_counter()-begin_time,impossible_joint=impossible,
                pending=sum(len(a) for parts in pending.values() for a,b in parts))
    assert not pending
    return {key:torch.cat([r[key] for r in records]) for key in records[0]},dict(
        seconds=time.perf_counter()-started,targets=states,episodes=episodes,fallbacks=fallbacks,
        impossible_joint=impossible,groups=groups,scheduler='ascending latest claim',
        duplicate_belief_rows_reused=search.deduplicated_rows)
