"""Search-query capture and row-capped replay for the fresh PBS experiment.

Capture happens outside CUDA graphs, immediately BEFORE a neural refresh.
It never changes a strategy, a range, or the trajectory random-number stream.
Query labels are obtained in separate local solves, never copied predictions.
"""
from functools import partial
import time
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_block_learning import split_mask, row
from scripts.pbs_leaf_refresh import RefreshEngine, RefreshSearch


FIELDS=('last','actor','x','y','v0','v1','count')


def subset(data, ids):
    return {k:v[ids].clone() for k,v in data.items()}


def concatenate(rows):
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}


@torch.no_grad()
def frontier_queries(engine, n, generator, policies=None):
    """One uniform legal pair and one joint-reach draw per genuine batch row.

    Probabilities for the reach draw are factored through the first raise and
    the second raise, so no [batch, pairs, hand, hand] tensor is constructed.
    Normalized factors exactly match the network's valid_range inputs.
    """
    if not len(engine.ni):return None
    device=engine.x.device
    x,y=(engine.x[:n],engine.y[:n]) if engine.a==0 else (engine.y[:n],engine.x[:n])
    p0,p1=(engine.p0[:n],engine.p1[:n]) if policies is None else tuple(p[:n] for p in policies)
    rows=torch.arange(n,device=device)
    pick=torch.randint(len(engine.ni),(n,),device=device,generator=generator)
    ui,uj=engine.ni[pick],engine.nj[pick]
    first=x[:,None]*p0[:,1:]
    compatible=first@engine.d
    raises=p1[:,:,1:engine.n-1].sum(2)
    wi=(compatible*y[:,None]*raises).sum(-1)
    active=wi.sum(1)>0
    safe=torch.where(active[:,None],wi,torch.ones_like(wi))
    ri=torch.multinomial(safe,1,generator=generator).flatten()
    wj=(p1[rows,ri]*((compatible[rows,ri]*y)[:,None])).sum(-1)
    columns=torch.arange(engine.n,device=device)[None]
    wj*=((columns>ri[:,None])&(columns<engine.n-1))
    safe=torch.where(active[:,None],wj,torch.ones_like(wj))
    rj=torch.multinomial(safe,1,generator=generator).flatten()
    rr=torch.cat((rows,rows[active]));ii=torch.cat((ui,ri[active]));jj=torch.cat((uj,rj[active]))
    xx=valid_range(first[rr,ii]);yy=valid_range(y[rr]*p1[rr,ii,jj])
    if engine.a==1:xx,yy=yy,xx
    # Jointly impossible PBSs have no conditional game value. Reject them.
    legal=(xx.double()*(yy.double()@engine.tree.d.double().T)).sum(1)>0
    result=dict(last=jj+engine.tree.last+1,actor=torch.full_like(jj,engine.a),x=xx,y=yy,
                query_kind=torch.cat((torch.zeros_like(rows),torch.ones_like(rows[active]))))
    capture=getattr(engine,'capture',None)
    if hasattr(capture,'enrich_two_action'):
        result=capture.enrich_two_action(result,engine,rr,ii,jj)
    return {k:v[legal].detach().cpu() for k,v in result.items()}


class QueryCapture:
    def __init__(self,device,seed,capacity=16000):
        self.generator=torch.Generator(device=device).manual_seed(seed)
        self.clock_generator=torch.Generator().manual_seed(seed+137)
        self.capacity=capacity;self.enabled=True;self.records=[];self.seen=0

    def schedule(self,updates,refresh):
        count=(updates-1)//refresh+1
        # Uniform sampling over actual refresh calls, independently of play draws.
        ids=torch.randperm(count,generator=self.clock_generator)[:min(2,count)]
        return set((1+refresh*ids).tolist())

    def capture(self,engine,n):
        self.record(frontier_queries(engine,n,self.generator))

    def record(self,q):
        if q is None or not len(q['last']):return
        self.seen+=len(q['last'])
        q['priority']=torch.rand(len(q['last']),generator=self.clock_generator)
        self.records.append(q)
        if sum(len(r['last']) for r in self.records)>2*self.capacity:
            combined=concatenate(self.records)
            ids=torch.topk(combined['priority'],self.capacity).indices
            self.records=[subset(combined,ids)]

    def finish(self):
        if not self.records:return None
        data=concatenate(self.records)
        if len(data['last'])>self.capacity:
            data=subset(data,torch.topk(data['priority'],self.capacity).indices)
        return {k:v for k,v in data.items() if k!='priority'}


class QueryEngine(RefreshEngine):
    def __init__(self,*args,capture,**kwargs):
        self.capture=capture;self.capture_times=set();self.real_rows=0
        super().__init__(*args,**kwargs)

    def run(self,x,y,updates,*args,**kwargs):
        self.real_rows=len(x)
        self.capture_times=self.capture.schedule(updates,self.refresh_interval) if self.capture.enabled and self.values else set()
        return super().run(x,y,updates,*args,**kwargs)

    def advance(self,iteration):
        if iteration in self.capture_times:self.capture.capture(self,self.real_rows)
        super().advance(iteration)


class QuerySearch(RefreshSearch):
    def __init__(self,*args,capture,**kwargs):
        super().__init__(*args,**kwargs)
        self.capture=capture
        self.engine_type=partial(QueryEngine,refresh=self.refresh_interval,capture=capture)


class Replay:
    """Keep recent rows plus a random-priority reservoir of older rows."""
    def __init__(self,capacity=200000,recent=50000,seed=81108):
        self.capacity=capacity;self.recent=min(recent,capacity)
        self.generator=torch.Generator().manual_seed(seed);self.data=None

    def add(self,records,round_number,source):
        n=len(records['last']);data={k:records[k].cpu().clone() for k in FIELDS}
        data.update(birth=torch.full((n,),round_number,dtype=torch.long),
                    source=torch.full((n,),source,dtype=torch.long),
                    priority=torch.rand(n,generator=self.generator),validation=split_mask(data))
        self.data=data if self.data is None else concatenate([self.data,data])
        if len(self.data['last'])>self.capacity:
            order=torch.argsort(self.data['birth'],stable=True)
            latest=order[-self.recent:];old=order[:-self.recent]
            old=old[torch.topk(self.data['priority'][old],self.capacity-len(latest)).indices]
            self.data=subset(self.data,torch.cat((old,latest)))

    def weights(self,round_number):
        d=self.data;birth=d['birth'];fresh=birth==round_number
        candidates=(~fresh).nonzero().flatten()
        recent=torch.zeros_like(fresh)
        if len(candidates):
            ids=candidates[torch.argsort(birth[candidates],stable=True)[-20000:]];recent[ids]=True
        old=~(fresh|recent);w=torch.zeros(len(birth))
        for group,share in ((fresh,.25),(recent,.5),(old,.25)):
            if not bool(group.any()):continue
            count=d['count'].float().clamp_min(0)
            opening=group&(d['last']<0);other=group&~opening
            if bool(opening.any()) and bool(other.any()):
                w[opening]=share*.05*count[opening]/count[opening].sum()
                w[other]=share*.95*count[other]/count[other].sum()
            else:w[group]=share*count[group]/count[group].sum()
        return w/w.sum()

    def refresh_candidates(self,round_number,limit=256,include_validation=False):
        if self.data is None:return None
        mask=(self.data['birth']<round_number-3)&(self.data['last']>=0)
        if not include_validation:mask&=~self.data['validation']
        eligible=mask.nonzero().flatten()
        if not len(eligible):return None
        ids=eligible[torch.randperm(len(eligible),generator=self.generator)[:limit]]
        return dict(**{k:self.data[k][ids] for k in ('last','actor','x','y')},
                    query_kind=torch.full((len(ids),),2),replay_index=ids)

    def update(self,ids,labels,round_number):
        for k in ('v0','v1'):self.data[k][ids]=labels[k]
        self.data['birth'][ids]=round_number
        self.data['count'][ids]=1.

    def state_dict(self):
        return dict(data=self.data,rng=self.generator.get_state(),capacity=self.capacity,recent=self.recent)

    def load_state_dict(self,state):
        assert (self.capacity,self.recent)==(state['capacity'],state['recent'])
        self.data=state['data'];self.generator.set_state(state['rng'])


@torch.no_grad()
def label_queries(search,queries,log,budget_seconds,updates=1024,max_rows=8192,seed=71):
    """Group sampled PBSs by claim/actor, giving every group a random time order."""
    if queries is None:return None,dict(seconds=0.,roots=0)
    begin=time.perf_counter();generator=torch.Generator().manual_seed(seed)
    keys=list(set(zip(queries['last'].tolist(),queries['actor'].tolist())))
    keys=[keys[i] for i in torch.randperm(len(keys),generator=generator).tolist()]
    tasks=[]
    for last,actor in keys:
        ids=((queries['last']==last)&(queries['actor']==actor)).nonzero().flatten()
        ids=ids[torch.randperm(len(ids),generator=generator)]
        tasks.append((last,actor,ids))
    records=[];used=[];count=0
    for last,actor,ids in tasks:
        # One batched visit per public key avoids rebuilding its CUDA graphs.
        batch=search.batch(last,actor)
        for chunk in ids.split(batch):
            if count and (time.perf_counter()-begin>=budget_seconds or count>=max_rows):break
            chunk=chunk[:max_rows-count]
            if not len(chunk):break
            x=queries['x'][chunk].to(search.d.device);y=queries['y'][chunk].to(search.d.device)
            if getattr(search,'requires_history',False):
                search.set_histories([int(l)|(int(h)<<62) for l,h in zip(queries['history_lo'][chunk],queries['history_hi'][chunk])])
            solved=search.solve(last,actor,x,y,updates,values=True)
            record=row(search.tree(last,actor),x,y,solved['values'])
            for key in ('history_lo','history_hi'):
                if key in queries:record[key]=queries[key][chunk].cpu()
            records.append(record);used.append(chunk);count+=len(chunk)
            log(kind='query_label_progress',last=last,actor=actor,completed=count,
                budget_seconds=budget_seconds,seconds=time.perf_counter()-begin)
        if count and (time.perf_counter()-begin>=budget_seconds or count>=max_rows):break
    if not records:return None,dict(seconds=time.perf_counter()-begin,roots=0)
    data=concatenate(records);ix=torch.cat(used)
    assert all(bool(torch.isfinite(data[k]).all()) for k in ('v0','v1','x','y'))
    assert max(float(data['v0'].abs().max()),float(data['v1'].abs().max()))<=1.001
    phases={f'phase{s}_queries':int((queries['query_phase'][ix]==s).sum()) for s in (0,1)} if 'query_phase' in queries else {}
    return (data,ix),dict(seconds=time.perf_counter()-begin,roots=count,
        uniform_queries=int((queries['query_kind'][ix]==0).sum()),
        reached_queries=int((queries['query_kind'][ix]==1).sum()),
        refreshed_rows=int((queries['query_kind'][ix]==2).sum()),**phases)
