"""Budgeted query teachers with breadth before repeated work on a public key.

This changes which captured queries are labelled, not their values, the solver,
or trajectory sampling. The original sampler remains available for comparison.
"""
from collections import Counter
import time
import torch
from scripts.pbs55_query_learning import concatenate
from scripts.pbs_protected_supervision import SHARES, quotas, summary


def query_plan(queries, ids, seed, batch_for, first_wave=2, max_batch=8):
    """Preselect all row orders; visit every key once before visiting any twice.

    Key order uses captured query frequency (balanced uniform/reach pools), not
    claim distance or private card strength. Both kinds alternate within keys.
    The first pass uses small batches; subsequent passes grow toward tuned caps.
    """
    rng=torch.Generator().manual_seed(seed)
    keys=sorted(set(zip(queries['last'][ids].tolist(),queries['actor'][ids].tolist())))
    queues={};mass=[]
    kinds=queries['query_kind'][ids]
    counts={kind:max(1,int((kinds==kind).sum())) for kind in (0,1)}
    for key in keys:
        ix=ids[(queries['last'][ids]==key[0])&(queries['actor'][ids]==key[1])]
        pools=[ix[queries['query_kind'][ix]==kind] for kind in (0,1)]
        mass.append(sum(len(p)/counts[k] for k,p in enumerate(pools)))
        pools=[p[torch.randperm(len(p),generator=rng)].tolist() for p in pools]
        order=[]
        for i in range(max(map(len,pools))):
            order.extend(p[i] for p in pools if i<len(p))
        queues[key]=order
    offsets={key:0 for key in keys};wave=0;result=[]
    while any(offsets[k]<len(queues[k]) for k in keys):
        live=[i for i,k in enumerate(keys) if offsets[k]<len(queues[k])]
        weights=torch.tensor([mass[i] for i in live],dtype=torch.float64)
        order=torch.multinomial(weights,len(live),replacement=False,generator=rng).tolist()
        for j in order:
            key=keys[live[j]];n=min(batch_for(key[0]),max_batch,first_wave*(2**min(wave,3)))
            start=offsets[key];chunk=queues[key][start:start+n];offsets[key]+=len(chunk)
            result.append((key,torch.tensor(chunk,dtype=torch.long),wave))
        wave+=1
    return result


def label_diverse(teacher,queries,log,seconds=900,max_rows=4096,seed=991,
                  first_wave=2,max_batch=8,clock=time.perf_counter):
    if queries is None:return None,dict(rows=0,seconds=0,sampler='breadth')
    records=[];allocations=[];started=clock()
    for s,(share,limit) in enumerate(zip(SHARES,quotas(max_rows))):
        ids=(queries['stratum']==s).nonzero().flatten()
        if not len(ids):continue
        plan=query_plan(queries,ids,seed+1009*s,teacher.batch,first_wave,max_batch)
        begin=clock();count=0;visited=Counter();seconds_per_row={}
        for (last,actor),chunk,wave in plan:
            left=seconds*share-(clock()-begin)
            if count and (left<=0 or count>=limit):break
            chunk=chunk[:limit-count]
            # Previously timed keys can shrink their final batch rather than
            # overshooting with another full tuned batch. New keys retain the
            # small first wave; no unmeasured runtime promise is made.
            estimate=seconds_per_row.get((last,actor))
            if estimate and left<estimate:continue
            if estimate:chunk=chunk[:max(1,int(left/estimate))]
            if not len(chunk):continue
            record,elapsed=teacher.solve(queries,chunk)
            records.append(record);count+=len(chunk);visited[(last,actor)]+=len(chunk)
            seconds_per_row[(last,actor)]=elapsed/len(chunk)
            log(kind='diverse_query_batch',stratum=s,last=last,actor=actor,rows=len(chunk),wave=wave,
                teacher=int(record['teacher_kind'][0]),seconds=elapsed,completed_in_stratum=count,
                visited_keys=len(visited),available_keys=len({key for key,_,_ in plan}))
        allocations.append(dict(stratum=s,rows=count,seconds=clock()-begin,budget_seconds=seconds*share,
            distinct_keys=len(visited),available_keys=len({key for key,_,_ in plan}),
            largest_key_share=max(visited.values(),default=0)/max(count,1),
            by_key={f'{k[0]}:{k[1]}':v for k,v in visited.items()}))
    data=concatenate(records) if records else None
    return data,dict(**summary(data),seconds=clock()-started,allocations=allocations,
                     sampler='breadth',first_wave=first_wave,max_batch=max_batch)
