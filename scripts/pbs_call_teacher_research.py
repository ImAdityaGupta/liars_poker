"""Shared helpers for finite CALL-teacher research; no production defaults change."""
from collections import Counter
import time
import torch
from scripts.pbs_call_depth import CallTree, LayerCallDepthEngine
from scripts.pbs18_block_learning import row
from scripts.pbs_protected_supervision import META, histories
from scripts.pbs55_query_learning import subset, concatenate
from scripts.pbs_baseline_learning import HalfBroadSearch
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from functools import partial


REPORT = 'docs/experiments/showdown_rank6/2026-11-15_23-21-58_5v5_call_teacher_learning.md'


def append_report(text):
    from pathlib import Path
    p=Path(REPORT);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:
        f.write('\n### '+time.strftime('%d %B %H:%M UTC',time.gmtime())+'\n\n'+text+'\n')


class CallResidualSearch(HalfBroadSearch):
    """Existing block schedule with a normal CALL-residual leaf service.

    A RepresentationValue is required. HalfCallValue has extra inputs and is
    deliberately rejected rather than accidentally serving it as CALL-only.
    """
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if hasattr(self.net,'offset'):raise ValueError('Use RepresentationValue for this search')
        self.engine_type=partial(RepresentationEngine,refresh=self.refresh_interval,
                                 capture=self.capture,stable_numerics=True)

    def _engine(self,last,actor,n):
        if self.terminal(last):return super()._engine(last,actor,n)
        key=last,actor,n
        if key!=self.deep_key:
            self.clear()
            self.deep_engine=BroadAvgEngine(self.tree(last,actor),self.net,n,self.refresh_interval,
                graph=last>=0,chunk=2048,stable_numerics=True)
            self.deep_engine.log_every=16;self.deep_engine.opening_query_shots=64
            self.deep_key=key
        return self.deep_engine


def frontier_weights(data):
    """65/25/10% loss allocation, separately normalized in each validation fold."""
    remaining=68-data['last'];nonterminal=remaining>12
    groups=[(data['query_ply']==4)&nonterminal,(data['query_ply']!=4)&nonterminal,~nonterminal]
    weights=torch.zeros(len(remaining))
    for heldout in (False,True):
        fold=data['validation']==heldout
        for group,share in zip(groups,(.65,.25,.1)):
            mask=fold&group
            if bool(mask.any()):
                for kind in (0,1):
                    m=mask&(data['query_kind']==kind)
                    if bool(m.any()):weights[m]=1/int(m.sum())
                weights[mask]*=share/weights[mask].sum()
        if bool(fold.any()):weights[fold]/=weights[fold].sum()
    return weights


def diverse_ids(q, ids, per_key=4, seed=151623):
    """Uniform/reach alternation within keys, breadth before second histories.

    Rows are selected without targets; repeated captures of the same public
    history are deferred behind unique histories in each key.
    """
    rng=torch.Generator().manual_seed(seed);hs=histories(q)
    keys=sorted(set(zip(q['last'][ids].tolist(),q['actor'][ids].tolist())))
    result=[]
    for last,actor in keys:
        ix=ids[(q['last'][ids]==last)&(q['actor'][ids]==actor)]
        pools=[ix[q['query_kind'][ix]==kind] for kind in (0,1)]
        pools=[p[torch.randperm(len(p),generator=rng)].tolist() for p in pools]
        interleaved=[]
        for j in range(max(map(len,pools),default=0)):
            interleaved.extend(p[j] for p in pools if j<len(p))
        unique=[];repeat=[];seen=set()
        for i in interleaved:
            if hs[i] in seen:repeat.append(i)
            else:unique.append(i);seen.add(hs[i])
        result.extend((unique+repeat)[:per_key])
    return torch.tensor(result,dtype=torch.long)


class CallTeacher:
    """Four free plies everywhere, full terminal tail at <=12 raises.

    Values are the final linear average profile's conditional hand values.
    Gap measures convergence only inside this restricted game.
    """
    def __init__(self,d,t,updates=512,terminal_updates=512,depth=4):
        self.d,self.t=d,t;self.updates=updates;self.terminal_updates=terminal_updates
        self.base_depth=depth;self.engine=None;self.key=None;self.trees={}

    def depth(self,last):
        remaining=self.t.shape[-1]-last-1
        return 2*((remaining+2)//2) if remaining<=12 else self.base_depth

    def batch(self,last):
        remaining=self.t.shape[-1]-last-1
        if remaining<=8:return 256
        if remaining<=12:return 32
        return 2 if last<20 else 4 if last<36 else 16 if last<50 else 32

    def clear(self):self.engine=None;self.key=None

    @torch.no_grad()
    def solve(self,data,ids):
        last=int(data['last'][ids[0]]);actor=int(data['actor'][ids[0]])
        assert bool((data['last'][ids]==last).all() and (data['actor'][ids]==actor).all())
        x,y=(data[k][ids].to(self.d.device) for k in ('x','y'))
        begin=time.perf_counter();depth=self.depth(last);key=last,actor,len(ids),depth
        if key!=self.key:
            self.clear()
            if (last,actor,depth) not in self.trees:
                self.trees[last,actor,depth]=CallTree(self.d,self.t,last,actor,depth)
            self.engine=LayerCallDepthEngine(self.trees[last,actor,depth],len(ids),graph=True)
            self.key=key
        terminal=self.t.shape[-1]-last-1<=12
        updates=self.terminal_updates if terminal else self.updates
        solved=self.engine.run(x,y,updates,values=True)
        record=row(self.engine.tree,x,y,solved['values'])
        for k in META:record[k]=data[k][ids].clone()
        record['teacher_kind']=torch.full((len(ids),),0 if terminal else depth,dtype=torch.long)
        record['teacher_updates']=torch.full((len(ids),),updates,dtype=torch.long)
        record['restricted_gap_percent']=solved['gap_percent'].detach().cpu().reshape(-1)
        record['terminal_gap_percent']=record['restricted_gap_percent'] if terminal else torch.full((len(ids),),float('nan'))
        if self.d.is_cuda:torch.cuda.synchronize()
        assert all(bool(torch.isfinite(record[k]).all()) for k in ('x','y','v0','v1'))
        assert max(float(record[k].abs().max()) for k in ('v0','v1'))<1.001
        return record,time.perf_counter()-begin


def label_frontiers(teacher,q,log,seconds=900,max_rows=4096,seed=151624):
    """Compute protection: 65% nonterminal ply4, 25% later, 10% terminal.

    Visit every available key before revisiting it. Calibrate one row first;
    a first unknown batch can still overrun slightly, which is logged. The
    early allocation never silently migrates to easy terminal queries.
    """
    remaining=teacher.t.shape[-1]-q['last']-1
    masks=[(q['query_ply']==4)&(remaining>12),
           (q['query_ply']!=4)&(remaining>12),remaining<=12]
    labels=[];allocations=[];begin=time.perf_counter()
    for family,(mask,share) in enumerate(zip(masks,(.65,.25,.10))):
        ids=mask.nonzero().flatten();start=time.perf_counter();n=0;visits=Counter();costs={}
        if not len(ids):
            allocations.append(dict(family=family,rows=0,seconds=0,budget_seconds=share*seconds));continue
        # Plan all keys before any GPU timing, so label values cannot affect selection.
        ordered=diverse_ids(q,ids,per_key=max_rows,seed=seed+family)
        keys=sorted(set(zip(q['last'][ordered].tolist(),q['actor'][ordered].tolist())))
        rng=torch.Generator().manual_seed(seed+17+family)
        keys=[keys[i] for i in torch.randperm(len(keys),generator=rng).tolist()]
        pools={key:ordered[(q['last'][ordered]==key[0])&(q['actor'][ordered]==key[1])] for key in keys}
        offsets={key:0 for key in keys};wave=0;limit=max(1,int(max_rows*share))
        while n<limit and time.perf_counter()-start<share*seconds:
            progressed=False
            for key in keys:
                last,actor=key;left=share*seconds-(time.perf_counter()-start)
                if left<=0 or n>=limit:break
                available=len(pools[key])-offsets[key]
                if not available:continue
                # One initial row exposes construction cost without a large first-batch overrun.
                batch=min(1 if wave==0 else min(8,2**min(wave,3)),teacher.batch(last),available,limit-n)
                estimate=costs.get(key)
                if estimate:
                    if left<estimate:continue
                    batch=min(batch,max(1,int(left/estimate)))
                elif left<5 and n:continue
                ix=pools[key][offsets[key]:offsets[key]+batch]
                record,elapsed=teacher.solve(q,ix);labels.append(record);n+=len(ix)
                offsets[key]+=len(ix);visits[key]+=len(ix);progressed=True
                costs[key]=max(costs.get(key,0),elapsed/len(ix))
                log(kind='call_teacher_batch',family=family,last=last,actor=actor,rows=len(ix),
                    wave=wave,seconds=elapsed,completed=n,groups=len(visits),available_groups=len(keys),
                    budget_seconds=share*seconds,spent_seconds=time.perf_counter()-start,
                    max_restricted_gap_percent=float(record['restricted_gap_percent'].max()))
            if not progressed:break
            wave+=1
        allocations.append(dict(family=family,rows=n,seconds=time.perf_counter()-start,budget_seconds=share*seconds,
            groups=len(visits),available_groups=len(keys),largest_group_share=max(visits.values(),default=0)/max(1,n),
            by_key={f'{k[0]}:{k[1]}':v for k,v in visits.items()}))
    data=concatenate(labels) if labels else None
    return data,dict(rows=0 if data is None else len(data['last']),seconds=time.perf_counter()-begin,allocations=allocations)
