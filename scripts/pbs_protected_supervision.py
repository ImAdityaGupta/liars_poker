"""Protected search-frontier supervision, independent of trajectory RNG.

Schema 1 retains the actual queried average-policy PBS and its origin. The
three strata refer to SOURCE public ply, not claim rank or queried ply:
opening, other searches at plies 1--4, and later searches. Allocation is a
recipe choice, not an estimate of game visitation probability.
"""
import hashlib
import time
from collections import Counter
import torch
from scripts.pbs55_query_learning import QueryCapture, concatenate, subset, FIELDS
from scripts.pbs18_block_learning import row
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_terminal_solver import TerminalEngine

SHARES = (.5, .3, .2)
META = ('history_lo','history_hi','source_history_lo','source_history_hi',
        'source_ply','query_ply','source_updates','capture_iteration',
        'query_kind','query_phase','stratum')


def histories(data):
    return [int(l)|(int(h)<<62) for l,h in zip(data['history_lo'],data['history_hi'])]


def strata(ply):
    return torch.where(ply==0,0,torch.where(ply<=4,1,2))


def quotas(capacity,shares=SHARES):
    result=[int(capacity*v) for v in shares]
    result[0]+=capacity-sum(result)
    return result


def summary(data):
    if data is None:return {'rows':0}
    result={'rows':len(data['last'])}
    for name in ('stratum','source_ply','query_ply','query_kind','query_phase','teacher_kind'):
        if name in data:result[name]=dict(sorted(Counter(data[name].tolist()).items()))
    return result


class ProtectedCapture(QueryCapture):
    def __init__(self,device,seed,capacity=16000,captures=16):
        super().__init__(device,seed,capacity)
        self.captures=captures;self.context=None;self.context_updates=None
        self.seen_by_stratum=Counter();self.buffers={}

    def set_context(self,hs,updates):
        self.context=list(map(int,hs));self.context_updates=int(updates)

    def schedule(self,updates,refresh):
        count=(updates-1)//refresh+1
        ids=torch.randperm(count,generator=self.clock_generator)[:min(self.captures,count)]
        return set((1+refresh*ids).tolist())

    def enrich(self,q,engine,rr,pick):
        if self.context is None:raise RuntimeError('Missing query source histories')
        tree=engine.tree;nodes=tree.boundary[pick]
        roots=tree.node_root[nodes] if hasattr(tree,'node_root') else rr
        source=[self.context[i] for i in roots.cpu().tolist()]
        if hasattr(tree,'full_masks'):full=[tree.full_masks[i] for i in nodes.cpu().tolist()]
        else:full=[h|(tree.masks[i]<<(tree.last+1)) for h,i in zip(source,nodes.cpu().tolist())]
        tensor=lambda v:torch.tensor(v,device=tree.device,dtype=torch.long)
        for prefix,hs in (('',full),('source_',source)):
            q[prefix+'history_lo']=tensor([h&((1<<62)-1) for h in hs])
            q[prefix+'history_hi']=tensor([h>>62 for h in hs])
        q['source_ply']=tensor([h.bit_count() for h in source])
        q['query_ply']=tensor([h.bit_count() for h in full])
        q['stratum']=strata(q['source_ply'])
        q['source_updates']=torch.full_like(q['last'],self.context_updates)
        q['capture_iteration']=torch.full_like(q['last'],engine.capture_iteration)
        return q

    def record(self,q):
        if q is None or not len(q['last']):return
        if any(k not in q for k in META):raise RuntimeError('Query provenance missing')
        self.seen+=len(q['last'])
        q={k:v.detach().cpu() for k,v in q.items()}
        q['priority']=torch.rand(len(q['last']),generator=self.clock_generator)
        # Each origin also preserves uniform/reach coverage independently.
        for s,cap in enumerate(quotas(self.capacity)):
            for kind in (0,1):
                ids=((q['stratum']==s)&(q['query_kind']==kind)).nonzero().flatten()
                if not len(ids):continue
                self.seen_by_stratum[s]+=len(ids);key=s,kind
                part=subset(q,ids)
                if key in self.buffers:part=concatenate([self.buffers[key],part])
                limit=cap//2+(cap%2 if kind==0 else 0)
                if len(part['last'])>limit:part=subset(part,torch.topk(part['priority'],limit).indices)
                self.buffers[key]=part

    def enrich_two_action(self,q,engine,rows,first,second):
        if self.context is None:raise RuntimeError('Missing two-action source histories')
        source=[self.context[i] for i in rows.cpu().tolist()]
        offset=engine.tree.last+1
        full=[h|(1<<(offset+i))|(1<<(offset+j)) for h,i,j in zip(source,first.tolist(),second.tolist())]
        tensor=lambda v:torch.tensor(v,device=engine.tree.device,dtype=torch.long)
        for prefix,hs in (('',full),('source_',source)):
            q[prefix+'history_lo']=tensor([h&((1<<62)-1) for h in hs])
            q[prefix+'history_hi']=tensor([h>>62 for h in hs])
        q['source_ply']=tensor([h.bit_count() for h in source]);q['query_ply']=q['source_ply']+2
        q['stratum']=strata(q['source_ply'])
        q['source_updates']=torch.full_like(q['last'],self.context_updates)
        q['capture_iteration']=torch.full_like(q['last'],int(engine.counter.item())+1)
        return q

    def finish(self):
        if not self.buffers:return None
        data=concatenate(list(self.buffers.values()))
        return {k:v for k,v in data.items() if k!='priority'}


class QueryTeacher:
    """Full terminal at <=12 raises; broad four-ply at <=24, else selective.

    The caller's selective search supplies the unchanged frozen value network
    and guide. We increase its update budget without the historical claim-based
    cap. Terminal gaps measure only this conditional PBS game.
    """
    def __init__(self,search,updates=512,terminal_updates=512,terminal_cutoff=12):
        self.search=search;self.updates=updates;self.terminal_updates=terminal_updates
        self.cutoff=terminal_cutoff;self.cached=None;self.key=None

    def batch(self,last):
        remaining=self.search.t.shape[-1]-last-1
        if remaining<=4:return 512
        if remaining<=6:return 256
        if remaining<=8:return 128
        if remaining<=10:return 64
        if remaining<=12:return 32
        if remaining<=24:return 8
        return min(64,self.search.batch(last,0))

    def clear(self):
        self.cached=None;self.key=None;self.search.clear()

    @torch.no_grad()
    def solve(self,data,ids):
        search=self.search;last=int(data['last'][ids[0]]);actor=int(data['actor'][ids[0]])
        remaining=search.t.shape[-1]-last-1
        x,y=(data[k][ids].to(search.d.device) for k in ('x','y'))
        key=last,actor,len(ids)
        terminal=remaining<=self.cutoff; broad=remaining<=24
        start=time.perf_counter()
        if terminal or broad:
            if key!=self.key:
                self.clear();tree=SharedMassTree(search.d,search.t,last,actor,depth=None if terminal else 4,shared_calls=True)
                self.cached=(TerminalEngine(tree,len(ids),graph=True) if terminal else
                    BroadAvgEngine(tree,search.net,len(ids),refresh=4,graph=True,chunk=16384,
                                   stable_numerics=search.stable_numerics))
                self.key=key
            solved=self.cached.run(x,y,self.terminal_updates if terminal else self.updates)
            tree=self.cached.tree
        else:
            if self.cached is not None:self.clear()
            search.set_histories(histories(subset(data,ids)))
            solved=search.solve(last,actor,x,y,self.updates,values=True);tree=solved['forest']
        record=row(tree,x,y,solved['values'])
        for k in META:record[k]=data[k][ids].clone()
        record['teacher_kind']=torch.full((len(ids),),0 if terminal else 1 if broad else 2,dtype=torch.long)
        record['teacher_updates']=torch.full((len(ids),),self.terminal_updates if terminal else self.updates,dtype=torch.long)
        record['terminal_gap_percent']=solved['gap_percent'].detach().cpu().reshape(-1) if terminal else torch.full((len(ids),),float('nan'))
        assert all(bool(torch.isfinite(record[k]).all()) for k in ('x','y','v0','v1'))
        assert max(float(record[k].abs().max()) for k in ('v0','v1'))<=1.001
        if search.d.is_cuda:torch.cuda.synchronize()
        return record,time.perf_counter()-start


def label_protected(teacher,queries,log,seconds=180,max_rows=2048,seed=991):
    """Reserve COMPUTE by source before grouping keys for batched inference.

    Budgets are soft by at most one batch per stratum. Unused allocations are
    reported, not silently spent on the cheapest late rows. Sampling within a
    key alternates uniform/reach examples where both are available.
    """
    if queries is None:return None,dict(rows=0,seconds=0)
    generator=torch.Generator().manual_seed(seed);records=[];timings=[];start=time.perf_counter()
    for s,(share,limit) in enumerate(zip(SHARES,quotas(max_rows))):
        ids=(queries['stratum']==s).nonzero().flatten()
        if not len(ids):continue
        keys=sorted(set(zip(queries['last'][ids].tolist(),queries['actor'][ids].tolist())))
        keys=[keys[i] for i in torch.randperm(len(keys),generator=generator).tolist()]
        tick=time.perf_counter();n=0
        for last,actor in keys:
            ix=ids[(queries['last'][ids]==last)&(queries['actor'][ids]==actor)]
            pools=[ix[queries['query_kind'][ix]==kind] for kind in (0,1)]
            pools=[p[torch.randperm(len(p),generator=generator)] for p in pools]
            interleaved=[]
            for i in range(max(map(len,pools))):
                interleaved.extend(int(p[i]) for p in pools if i<len(p))
            ix=torch.tensor(interleaved,dtype=torch.long)
            for chunk in ix.split(teacher.batch(last)):
                if n and (time.perf_counter()-tick>=seconds*share or n>=limit):break
                chunk=chunk[:limit-n]
                if not len(chunk):break
                record,elapsed=teacher.solve(queries,chunk);records.append(record);n+=len(chunk)
                log(kind='protected_query_batch',stratum=s,last=last,actor=actor,rows=len(chunk),
                    teacher=int(record['teacher_kind'][0]),seconds=elapsed,completed_in_stratum=n,
                    max_terminal_gap_percent=float(record['terminal_gap_percent'].max()) if int(record['teacher_kind'][0])==0 else None)
            if time.perf_counter()-tick>=seconds*share or n>=limit:break
        timings.append(dict(stratum=s,rows=n,seconds=time.perf_counter()-tick,budget_seconds=seconds*share))
    data=concatenate(records) if records else None
    return data,dict(**summary(data),seconds=time.perf_counter()-start,allocations=timings)


def public_validation(data):
    """Hold out a whole public history, including phases/nearby iterations."""
    return torch.tensor([h!=0 and int.from_bytes(hashlib.blake2b(str(h).encode(),digest_size=8).digest(),'little')%8==0
                         for h in histories(data)],dtype=torch.bool)


class ProtectedReplay:
    def __init__(self,capacity=300000,seed=8151):
        self.capacity=capacity;self.generator=torch.Generator().manual_seed(seed);self.data=None

    def add(self,records,round_number,source):
        d={k:records[k].cpu().clone() for k in FIELDS+('history_lo','history_hi')}
        n=len(d['last'])
        if source==0:
            ply=torch.tensor([h.bit_count() for h in histories(d)])
            for k in META:
                if k not in d:d[k]=torch.full((n,),-1,dtype=torch.long)
            d['source_ply']=ply;d['query_ply']=ply;d['stratum']=strata(ply)
        else:
            for k in META:d[k]=records[k].cpu().clone()
        d.update(birth=torch.full((n,),round_number,dtype=torch.long),source=torch.full((n,),source,dtype=torch.long),
                 priority=torch.rand(n,generator=self.generator),validation=public_validation(d))
        self.data=d if self.data is None else concatenate([self.data,d])
        # Half ordinary, half query; each protects its early/middle source mix.
        keep=[]
        for src in (0,1):
            for s,cap in enumerate(quotas(self.capacity//2,(.05,.6,.35) if src==0 else SHARES)):
                ids=((self.data['source']==src)&(self.data['stratum']==s)).nonzero().flatten()
                if len(ids)>cap:
                    ordered=ids[torch.argsort(self.data['birth'][ids],stable=True)]
                    recent=ordered[-cap//2:];old=ordered[:-cap//2]
                    ids=torch.cat((recent,old[torch.topk(self.data['priority'][old],cap-len(recent)).indices]))
                keep.append(ids)
        self.data=subset(self.data,torch.cat(keep))

    def weights(self):
        """50% ordinary + 50% query; protected weights separately per fold."""
        d=self.data;weights=torch.zeros(len(d['last']))
        for held_out in (False,True):
            for src in (0,1):
                family=(d['validation']==held_out)&(d['source']==src)
                if src==0:
                    for s,share in enumerate((.05,.6,.35)):
                        m=family&(d['stratum']==s)
                        if bool(m.any()):weights[m]=share/int(m.sum())
                else:
                    for s,share in enumerate(SHARES):
                        group=family&(d['stratum']==s)
                        for kind in (0,1):
                            m=group&(d['query_kind']==kind)
                            if bool(m.any()):weights[m]=1./int(m.sum())
                        if bool(group.any()):weights[group]*=share/weights[group].sum()
                if bool(family.any()):weights[family]*=.5/weights[family].sum()
            m=d['validation']==held_out
            if bool(m.any()):weights[m]/=weights[m].sum()
        return weights

    def state_dict(self):
        return dict(schema=1,capacity=self.capacity,rng=self.generator.get_state(),data=self.data)

    def load_state_dict(self,state):
        if state['schema']!=1 or state['capacity']!=self.capacity:raise ValueError('Replay schema/capacity mismatch')
        self.data=state['data'];self.generator.set_state(state['rng'])
