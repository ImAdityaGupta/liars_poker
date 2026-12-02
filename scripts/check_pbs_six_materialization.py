"""Materialize representative full-size policy partitions after training exits.

No approximate probabilities, truncation, or last-iterate substitution. This
checks the actual disk-to-play path at the largest batch and most grown batch.
"""
import argparse
import gc
import json
import time
from itertools import combinations
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_trace_policy import TraceOpening
from scripts.pbs_upper_trace import UpperTrace


@torch.no_grad()
def main(a):
    torch.set_num_threads(8)
    folder=OUT/a.tag/f'policy_{a.update}'
    plan=TraceOpening(folder,progress=event)
    if a.rebuild:plan.evict(needed=2**50)
    writer=UpperTrace(folder,plan.manifest['identity'])
    expanded=[v for g in writer.manifest.get('growth',[]) for v in g['expansions']]
    counts={i:0 for i in range(len(plan.manifest['plans']))}
    for item in expanded:counts[item['plan']]+=1
    largest=max(counts,key=lambda i:plan.manifest['plans'][i]['batch']*plan.manifest['plans'][i]['nodes'])
    grown=max(counts,key=counts.get)
    rows=[]
    for pi in dict.fromkeys((largest,grown)):
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        plan.ensure(pi)
        prefix=int(plan.manifest['plans'][pi]['histories'][0])
        p=plan.block(0).rows(prefix)
        assert torch.isfinite(p).all() and (p>=0).all()
        torch.testing.assert_close(p.sum(-1),torch.ones(len(p)),atol=2e-5,rtol=0)
        page,_,last=plan.page(prefix)
        for bound in page['bounds']:
            assert torch.isfinite(bound).all()
            if bound.numel():assert float(bound.abs().max())<1.001
        # A selected six-claim root must still be covered by the same opening.
        item=next((v for v in expanded if v['plan']==pi),None)
        if item:
            history=int(item['history']);assert plan.block(0).covers(history)
            p=plan.block(0).rows(history)
            assert torch.isfinite(p).all() and (p>=0).all()
            torch.testing.assert_close(p.sum(-1),torch.ones(len(p)),atol=2e-5,rtol=0)
        receipt=plan.journal['partitions'][str(pi)]
        row=dict(partition=pi,seconds=time.perf_counter()-started,bytes=receipt['bytes'],
                 gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30,selected_frontiers=counts[pi])
        rows.append(row);event(stage='full_policy_materialization_passed',**row)
        atomic(OUT/f'{a.tag}_materialization.json',dict(passed=False,stage='partitions_checked_handoff_pending',rows=rows))
        gc.collect();torch.cuda.empty_cache()
    # Exercise an actual canonical G50 handoff, using only this publication.
    pi=largest;prefix=int(plan.manifest['plans'][pi]['histories'][0]);second=prefix.bit_length()-1
    history=next(prefix|sum(1<<v for v in tail) for tail in combinations(range(second+1,plan.k-2),4)
                 if not plan.has_extension(prefix|sum(1<<v for v in tail)))
    from scripts.pbs_trace_policy import players
    d,t,net,policies=players(folder,opening=plan,progress=lambda value:event(stage='materialization_handoff_search',**value))
    handoffs=[]
    for seat in (0,1):
        query=history if seat==0 else history|(1<<history.bit_length())
        start=time.perf_counter();p=policies[seat].tensor_probabilities([query],seat)
        assert torch.isfinite(p).all() and (p>=0).all()
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)),atol=2e-5,rtol=0)
        row=dict(seat=seat,history=str(query),seconds=time.perf_counter()-start);handoffs.append(row)
        event(stage='complete_policy_handoff_passed',**row)
    atomic(OUT/f'{a.tag}_materialization.json',dict(passed=True,rows=rows,handoffs=handoffs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full69_growth_stress_v1')
    p.add_argument('--update',type=int,default=16);p.add_argument('--rebuild',action='store_true');main(p.parse_args())
