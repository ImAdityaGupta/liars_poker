"""Topological self-play with sampled opening traces and optional strong targets."""
import gc,time
import torch
from scripts.pbs_two_action import TwoActionSearch
from scripts.pbs_compact_runtime import SharedMassTree,SharedCompactEngine
from scripts.pbs18_block_learning import row,draw_iterations
from scripts.pbs30_sampling import advance_block


class BatchedSearch(TwoActionSearch):
    def __init__(self,*args,batches=(16,32,64),adaptive=False,**kwargs):
        super().__init__(*args,**kwargs);self.batches=tuple(batches);self.adaptive=adaptive;self._batch_override=None
    def batch(self,last,actor):
        return self._batch_override or (1 if last<0 else self.batches[0 if last<23 else 1 if last<46 else 2])
    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if last==self.t.shape[-1]-1:
            tree=self.tree(last,actor);p=tree.uniform.to(x.dtype).expand(len(x),-1,-1).clone()
            if values:
                v,_=tree.backup(p,tree.reaches(p,x,y))
                targets=tuple(v[s][:,0]/mass.clamp_min(1e-30) for s,mass in enumerate((y@self.d.T,x@self.d)))
            else:targets=(torch.zeros_like(x),torch.zeros_like(y))
            size=len(set(kw['trace_draws'])) if kw.get('trace_draws') is not None else updates
            return dict(sampled_policy=p,values=targets,trace=p.repeat(size,1,1) if trace else None)
        if self.adaptive:
            capacity=self.batch(last,actor)
            self._batch_override=min(capacity,1<<(max(1,len(x))-1).bit_length())
        try:return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        finally:self._batch_override=None


@torch.no_grad()
def collect(search,episodes,updates,log,strong_updates=2048,strong_phase=0,opening_updates=None):
    start=time.perf_counter();h,k=len(search.d),search.t.shape[-1]
    root=search.d.new_full((1,h),1/h);pending={};records=[];states=1
    fallback=impossible=groups=0
    def enqueue(child,last):
        nonlocal fallback,impossible
        fallback+=child['fallbacks'];impossible+=child['impossible_joint']
        for claim,actor in sorted(set(zip(child['last'].tolist(),child['actor'].tolist()))):
            assert claim>last
            ids=((child['last']==claim)&(child['actor']==actor)).nonzero().flatten()
            pending.setdefault((claim,actor),[]).append((child['x'][ids],child['y'][ids]))
    root_updates=max(updates,strong_updates) if opening_updates is None else opening_updates
    draws=draw_iterations(episodes,root_updates,root.device)
    unique,inverse=torch.unique(draws,sorted=True,return_inverse=True)
    tree=search.tree(-1,0)
    solved=search.solve(-1,0,root,root,root_updates,trace=True,trace_draws=unique.tolist())
    records.append(row(tree,root,root,solved['values'],episodes))
    for begin in range(0,episodes,64):
        ids=inverse[begin:begin+64];n=len(ids)
        enqueue(advance_block(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1),.25),-1)
    del solved
    log(kind='collection_opening',targets=states,updates=root_updates,retained_iterates=len(unique),seconds=time.perf_counter()-start)
    for last in range(k):
        for actor in (0,1):
            parts=pending.pop((last,actor),None)
            if not parts:continue
            x=torch.cat([p[0] for p in parts]);y=torch.cat([p[1] for p in parts]);del parts
            tree=search.tree(last,actor);batch=search.batch(last,actor);started=time.perf_counter()
            # Predictable 1/4 public buckets receive longer solves. Independent
            # of either private hand; all root actions remain legal.
            count=strong_updates if (last+actor+strong_phase)%4==0 else updates
            draws=draw_iterations(len(x),count,root.device)
            for begin in range(0,len(x),batch):
                xx,yy=x[begin:begin+batch],y[begin:begin+batch]
                result=search.solve(last,actor,xx,yy,count,draws[begin:begin+batch])
                if not all(bool(torch.isfinite(v).all()) for v in result['values']):raise RuntimeError('Nonfinite collected values')
                records.append(row(tree,xx,yy,result['values']));states+=len(xx)
                enqueue(advance_block(tree,result['sampled_policy'],xx,yy,.25),last)
            groups+=1
            log(kind='collection_group',last=last,actor=actor,roots=len(x),batch=batch,updates=count,targets=states,
                seconds=time.perf_counter()-started,impossible_joint=impossible)
    assert not pending
    data={key:torch.cat([r[key] for r in records]) for key in records[0]}
    return data,dict(seconds=time.perf_counter()-start,targets=states,episodes=episodes,groups=groups,
        fallbacks=fallback,impossible_joint=impossible,opening_retained_iterates=len(unique),
        updates=updates,strong_updates=strong_updates,strong_phase=strong_phase,batches=search.batches)


@torch.no_grad()
def deepen_targets(net,search,data,log,max_roots=8,updates=384,budget_seconds=100.):
    """Refine sampled self-play PBSs; no reference-opponent data or policy.

    Early/midgame: three actions. Later: four actions
    with up to 20 remaining. Last seven raises: full terminal tree. The budget
    is checked between roots; a started solve completes atomically.
    """
    start=time.perf_counter();search.clear();records=[];total=len(data['last'])
    # One/two raises remaining are already solved to terminal by depth two.
    eligible=((data['last']>=0)&(data['last']<66)).nonzero().flatten()
    if not len(eligible):return dict(seconds=0.,roots=0,details=[])
    # Spread candidates across claim buckets instead of always taking the tail.
    buckets=[eligible[data['last'][eligible]<28],eligible[(data['last'][eligible]>=28)&(data['last'][eligible]<48)],
        eligible[(data['last'][eligible]>=48)&(data['last'][eligible]<61)],eligible[data['last'][eligible]>=61]]
    queues=[b[torch.randperm(len(b))].tolist() for b in buckets]
    chosen=[]
    while len(chosen)<max_roots and any(queues):
        for q in queues:
            if q and len(chosen)<max_roots:chosen.append(q.pop())
    for index in chosen:
        if records and time.perf_counter()-start>=budget_seconds:break
        last=int(data['last'][index]);actor=int(data['actor'][index]);remaining=68-last
        depth=remaining if remaining<=7 else 4 if remaining<=20 else 3
        count=max(1024,updates) if depth==remaining else updates
        gc.collect();torch.cuda.empty_cache() if search.d.device.type=='cuda' else None
        begin=time.perf_counter()
        tree=SharedMassTree(search.d,search.t,last,actor,depth=depth,shared_calls=True)
        log(kind='teacher_start',last=last,actor=actor,depth=depth,updates=count,nodes=tree.n)
        engine=SharedCompactEngine(tree,net,1,True,graph=search.d.device.type=='cuda')
        x=data['x'][index:index+1].to(search.d.device);y=data['y'][index:index+1].to(search.d.device)
        result=engine.run(x,y,count)
        from scripts.pbs55_weighted_learning import hand_weights
        weights=hand_weights(search.d,x,y)
        change=0.
        for seat in (0,1):
            old=data[f'v{seat}'][index].to(search.d.device);new=result['values'][seat][0]
            if not bool(torch.isfinite(new).all()):raise RuntimeError('Nonfinite deep target')
            change+=float(((new-old).square()*weights[seat][0]).sum())/2
            data[f'v{seat}'][index].copy_(new.cpu())
        data['count'][index]=8.
        record=dict(index=index,last=last,actor=actor,depth=depth,updates=count,nodes=tree.n,
            seconds=time.perf_counter()-begin,weighted_target_change=change**.5)
        records.append(record);log(kind='teacher_complete',**record)
        del engine,tree,result
    gc.collect();torch.cuda.empty_cache() if search.d.device.type=='cuda' else None
    return dict(seconds=time.perf_counter()-start,roots=len(records),details=records)
