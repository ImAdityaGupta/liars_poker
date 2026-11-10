"""Collection with separate action-sampling and CFR-AVG handoff beliefs."""
import time
import torch
from scripts.pbs18_block_learning import row,draw_iterations
from scripts.pbs30_sampling import advance_block
from scripts.pbs18_value_v2 import valid_range


def advance(tree,p,x,y,belief=None):
    result=advance_block(tree,p,x,y,.25)
    if belief is not None:
        # Paths were sampled using the selected current iterate. Only the
        # returned PBS changes: it is the reach under the matching average.
        reach=tree.reaches(belief,x,y);ids=result['indices'];nodes=result['nodes']
        xx=valid_range(reach[0][ids,nodes]);yy=valid_range(reach[1][ids,nodes])
        legal=(xx*(yy@tree.d.T)).sum(1)>0
        for k in ('indices','nodes','last','actor'):result[k]=result[k][legal]
        result['x']=xx[legal];result['y']=yy[legal];result['impossible_joint']+=int((~legal).sum())
    return result


@torch.no_grad()
def collect(search,episodes,updates,log,strong_updates=None,opening_updates=2048):
    start=time.perf_counter();h,k=len(search.d),search.t.shape[-1]
    root=search.d.new_full((1,h),1/h);pending={};records=[];fallback=impossible=groups=0
    def enqueue(child,last):
        nonlocal fallback,impossible
        fallback+=child['fallbacks'];impossible+=child['impossible_joint']
        for claim,actor in sorted(set(zip(child['last'].tolist(),child['actor'].tolist()))):
            assert claim>last
            ids=((child['last']==claim)&(child['actor']==actor)).nonzero().flatten()
            pending.setdefault((claim,actor),[]).append((child['x'][ids],child['y'][ids]))
    budget=lambda last,n:search.budget(last,n) if hasattr(search,'budget') else n
    count=budget(-1,opening_updates);draws=draw_iterations(episodes,count,root.device);tree=search.tree(-1,0)
    if hasattr(search,'stream_opening'):
        def observer(ids,p,b):
            # Expand only a small trajectory cohort, never the whole tree
            # multiplied by thousands of games.
            for chunk in ids.split(8):
                n=len(chunk);enqueue(advance(tree,p.expand(n,-1,-1),root.expand(n,-1),root.expand(n,-1)),-1)
        solved=search.stream_opening(draws,count,observer,values=True,log=log)
    else:
        unique,inverse=torch.unique(draws,sorted=True,return_inverse=True)
        solved=search.solve(-1,0,root,root,count,trace=True,trace_draws=unique.tolist())
        for begin in range(0,episodes,64):
            ids=inverse[begin:begin+64];n=len(ids)
            belief=solved.get('belief_trace')
            enqueue(advance(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1),None if belief is None else belief[ids]),-1)
    records.append(row(tree,root,root,solved['values'],episodes));del solved
    log(kind='collection_opening',updates=count,depth=tree.depth,seconds=time.perf_counter()-start)
    for last in range(k):
        for actor in (0,1):
            parts=pending.pop((last,actor),None)
            if not parts:continue
            x=torch.cat([p[0] for p in parts]);y=torch.cat([p[1] for p in parts]);del parts
            tree=search.tree(last,actor);batch=search.batch(last,actor);began=time.perf_counter();count=budget(last,updates)
            draws=draw_iterations(len(x),count,root.device)
            for begin in range(0,len(x),batch):
                xx,yy=x[begin:begin+batch],y[begin:begin+batch]
                result=search.solve(last,actor,xx,yy,count,draws[begin:begin+batch])
                records.append(row(tree,xx,yy,result['values']))
                enqueue(advance(tree,result['sampled_policy'],xx,yy,result.get('belief_policy')),last)
            groups+=1
            log(kind='collection_group',last=last,actor=actor,roots=len(x),batch=batch,updates=count,depth=tree.depth,seconds=time.perf_counter()-began)
    data={key:torch.cat([r[key] for r in records]) for key in records[0]}
    return data,dict(seconds=time.perf_counter()-start,targets=len(data['last']),episodes=episodes,groups=groups,
        fallbacks=fallback,impossible_joint=impossible,updates=updates,batches=search.batches)
