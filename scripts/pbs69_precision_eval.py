"""Bounded-memory fixed-count precision matches, with independent saved pools."""
import math,time
from pathlib import Path
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_match_controls import summarize_controlled
from scripts.run_pbs30 import atomic_json


def evaluate_precision(search,opponents,games,coefficients,log,seed,output,max_pool=1024):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    scores=[[[],[]] for _ in opponents];controls=[[[],[]] for _ in opponents]
    for number,begin in enumerate(range(0,games,max_pool)):
        n=min(max_pool,games-begin)
        co=coefficients[0] if len(opponents)==1 else coefficients
        op=opponents[0] if len(opponents)==1 else opponents
        result=evaluate_claim_order(search,op,n,log,seed=seed+number*10000019,coefficients=co)
        atomic_json(out/f'pool_{number:03d}.json',result)
        comparisons=[result] if len(opponents)==1 else result['comparisons']
        for i,r in enumerate(comparisons):
            for s in (0,1):scores[i][s]+=r['scores'][s];controls[i][s]+=r['controls'][s]
        log(kind='precision_pool_complete',completed_per_seat=begin+n,target_per_seat=games,
            seconds=time.perf_counter()-started)
        search.clear()
    records=[]
    for i,op in enumerate(opponents):
        stats=[summarize_controlled(scores[i][s],controls[i][s],coefficients[i][s]) for s in (0,1)]
        gap=100-sum(s['win_percent'] for s in stats)
        radius=196*math.sqrt(sum(s['standard_error']**2 for s in stats))
        records.append(dict(opponent=op.tag,seats=stats,gap_percent=gap,gap_ci95=[gap-radius,gap+radius],
            complete=True,updates=512,particles=1,batch=2*min(max_pool,games)*len(opponents),
            metric='fixed-opponent head-to-head; independent frozen control coefficients; NOT exploitability'))
    return dict(comparisons=records,seconds=time.perf_counter()-started,games_per_seat=games,seed=seed)
