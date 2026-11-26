"""Collection with separate action-sampling and CFR-AVG handoff beliefs."""
import time
import torch
from scripts.pbs18_block_learning import row,draw_iterations
from scripts.pbs30_sampling import advance_block
from scripts.pbs18_value_v2 import valid_range


def advance(tree,p,x,y,belief=None,histories=None):
    roots=getattr(tree,'root_nodes',None)
    if roots is not None:
        p=p.expand(len(x),-1,-1)
        if belief is not None:belief=belief.expand(len(x),-1,-1)
    result=advance_block(tree,p,x,y,.25,root_nodes=roots)
    if belief is not None:
        # Paths were sampled using the selected current iterate. Only the
        # returned PBS changes: it is the reach under the matching average.
        ids=result['indices']; nodes=result['nodes']; rows=torch.arange(len(ids),device=x.device)
        # Reconstruct only sampled paths. A full reach tensor for an expanded
        # opening cohort would multiply hundreds of MB by the cohort size.
        if not hasattr(tree,'incoming_edge'):
            incoming=torch.zeros(tree.n,device=x.device,dtype=torch.long)
            raises=(tree.child>=0).nonzero().flatten()
            incoming[tree.child[raises]]=raises; tree.incoming_edge=incoming
        xx=x[ids].clone(); yy=y[ids].clone(); cursor=nodes.clone()
        for _ in range(tree.depth):
            active=cursor!=(0 if roots is None else roots[ids]); edge=tree.incoming_edge[cursor]; parent=tree.parent[edge]
            seat=tree.actors[parent]; probability=belief[ids,edge]
            xx*=torch.where((active&(seat==0))[:,None],probability,1.)
            yy*=torch.where((active&(seat==1))[:,None],probability,1.)
            cursor=torch.where(active,parent,cursor)
        xx=valid_range(xx); yy=valid_range(yy)
        legal=(xx*(yy@tree.d.T)).sum(1)>0
        for k in ('indices','nodes','last','actor'):result[k]=result[k][legal]
        result['x']=xx[legal];result['y']=yy[legal];result['impossible_joint']+=int((~legal).sum())
    if hasattr(tree,'full_masks'):hs=[tree.full_masks[i] for i in result['nodes'].cpu().tolist()]
    else:
        source=[0]*len(x) if histories is None else histories
        hs=[int(source[i])|(tree.masks[j]<<(tree.last+1)) for i,j in zip(result['indices'].cpu().tolist(),result['nodes'].cpu().tolist())]
    result['history_lo']=torch.tensor([h&((1<<62)-1) for h in hs],device=x.device,dtype=torch.long)
    result['history_hi']=torch.tensor([h>>62 for h in hs],device=x.device,dtype=torch.long)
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
            pending.setdefault((claim,actor),[]).append((child['x'][ids],child['y'][ids],child['history_lo'][ids],child['history_hi'][ids]))
    budget=lambda last,n:search.budget(last,n) if hasattr(search,'budget') else n
    count=budget(-1,opening_updates);draws=draw_iterations(episodes,count,root.device);tree=search.tree(-1,0)
    capture=getattr(search,'capture',None)
    if hasattr(capture,'set_context'):capture.set_context([0],count)
    if hasattr(search,'stream_opening'):
        def observer(ids,p,b):
            # Expand only a small trajectory cohort, never the whole tree
            # multiplied by thousands of games.
            for chunk in ids.split(8):
                n=len(chunk);enqueue(advance(tree,p.expand(n,-1,-1),root.expand(n,-1),root.expand(n,-1),None if b is None else b.expand(n,-1,-1)),-1)
        solved=search.stream_opening(draws,count,observer,values=True,log=log)
    else:
        unique,inverse=torch.unique(draws,sorted=True,return_inverse=True)
        solved=search.solve(-1,0,root,root,count,trace=True,trace_draws=unique.tolist())
        for begin in range(0,episodes,64):
            ids=inverse[begin:begin+64];n=len(ids)
            belief=solved.get('belief_trace')
            enqueue(advance(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1),None if belief is None else belief[ids]),-1)
    opening=row(tree,root,root,solved['values'],episodes)
    opening.update(history_lo=torch.zeros(1,dtype=torch.long),history_hi=torch.zeros(1,dtype=torch.long));records.append(opening);del solved
    log(kind='collection_opening',updates=count,depth=tree.depth,seconds=time.perf_counter()-start)
    for last in range(k):
        for actor in (0,1):
            parts=pending.pop((last,actor),None)
            if not parts:continue
            x=torch.cat([p[0] for p in parts]);y=torch.cat([p[1] for p in parts]);lo=torch.cat([p[2] for p in parts]);hi=torch.cat([p[3] for p in parts]);del parts
            tree=None if getattr(search,'requires_history',False) else search.tree(last,actor)
            batch=search.batch(last,actor);began=time.perf_counter();count=budget(last,updates)
            draws=draw_iterations(len(x),count,root.device)
            for begin in range(0,len(x),batch):
                xx,yy=x[begin:begin+batch],y[begin:begin+batch]
                hs=[int(l)|(int(h)<<62) for l,h in zip(lo[begin:begin+batch].tolist(),hi[begin:begin+batch].tolist())]
                if hasattr(search,'set_histories'):search.set_histories(hs)
                if hasattr(capture,'set_context'):capture.set_context(hs,count)
                result=search.solve(last,actor,xx,yy,count,draws[begin:begin+batch])
                tree=result.get('forest',tree)
                record=row(tree,xx,yy,result['values']);record.update(history_lo=lo[begin:begin+batch].cpu(),history_hi=hi[begin:begin+batch].cpu());records.append(record)
                enqueue(advance(tree,result['sampled_policy'],xx,yy,result.get('belief_policy'),hs),last)
            groups+=1
            log(kind='collection_group',last=last,actor=actor,roots=len(x),batch=batch,updates=count,depth=tree.depth,seconds=time.perf_counter()-began)
    data={key:torch.cat([r[key] for r in records]) for key in records[0]}
    return data,dict(seconds=time.perf_counter()-start,targets=len(data['last']),episodes=episodes,groups=groups,
        fallbacks=fallback,impossible_joint=impossible,updates=updates,batches=search.batches)
