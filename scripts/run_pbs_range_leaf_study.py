"""Finite independent-PBS continuation timing, validation, and own-D1 score."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from scripts import control_pbs_range_study as control
OUT=control.OUT


def event(**row):
    row['utc']=control.utc();control.atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def timings():
    command=[sys.executable,'-u','scripts/benchmark_pbs_last_claim_batch.py','cheap']
    results=[]
    for start in (8,48):
        for batch in (1,4,8,16,32):
            output=OUT/f'cheap_b{batch}_s{start}.json'
            # Re-run after moving belief normalization inside the CUDA graph.
            event(stage='fast_batch_timing',start_state=start,batch=batch)
            with (OUT/f'cheap_b{batch}_s{start}.log').open('a') as f:
                p=subprocess.run(command+['--start',str(start),'--batch',str(batch)],stdout=f,stderr=f,timeout=90)
            if p.returncode:
                error=(OUT/f'cheap_b{batch}_s{start}.log').read_text()[-2500:]
                if 'out of memory' in error.lower():
                    event(stage='fast_batch_memory_limit',start_state=start,batch=batch);break
                raise RuntimeError(error)
            results.append(control.read(output))
    # Use one shared capacity, minimize mean cost of early/late benchmark.
    batches=sorted({r['batch'] for r in results if sum(q['batch']==r['batch'] for q in results)==2})
    costs={b:sum(r['seconds_per_PBS'] for r in results if r['batch']==b) for b in batches}
    selected=min(costs,key=costs.get)
    control.atomic(OUT/'fast_timing_summary.json',dict(results=results,selected_batch=selected,cost=costs,
        method='One reference-occupancy backward pass per independent PBS; graph includes belief normalization'))
    event(stage='fast_tuning_complete',selected_batch=selected,cost=costs)
    return selected


def main(a):
    global OUT
    if a.study:
        assert Path(a.study).name==a.study
        OUT=control.OUT.parent/a.study;OUT.mkdir(parents=True,exist_ok=True)
    old_job=control.read(OUT/'job.json') if (OUT/'job.json').exists() else {}
    if not (old_job.get('kind')=='coordinator' and control.same(old_job['identity'])):
        control.atomic(OUT/'job.json',dict(identity=control.identity(os.getpid()),utc=control.utc()))
    if a.timing_only:
        timings();return
    selected=a.batch
    if selected is None:
        summary=OUT/'fast_timing_summary.json'
        selected=control.read(summary)['selected_batch'] if summary.exists() else timings()
    import numpy as np
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    from scripts.pbs_sog_learning_lab import model
    from scripts.pbs_sog_range_continuation import RangeContinuationService,RangeContinuationSearch
    from scripts.pbs_sog_opening_cache import OpeningBlock
    from scripts.pbs_sog import SOGPolicy
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.pbs55_runtime import Opponent55
    from scripts.run_pbs_sog import save,stats

    d,t,c=setup();source=ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt'
    initial=torch.load(source,map_location=d.device,weights_only=False)['policy']
    ref=initial[None].expand(2,-1,-1,-1).contiguous()
    pilot_source=OUT.parent/'matrix_fit_review_20261122/projected_payoff.pt'
    state=torch.load(pilot_source,map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    out=OUT/a.name;out.mkdir(exist_ok=True)
    config=dict(continuation='independent_PBS_reference_belief_backward_improvement',passes=a.passes,
        reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        pilot_sha256=hashlib.sha256(pilot_source.read_bytes()).hexdigest(),pilot_updates=16,
        updates=a.updates,extra_edges=a.extra,later_updates=512,later_extra_edges=4096,batch=selected,
        outer_average='fresh_CFR+_after_freezing_continuation',scorer='normalized_actual_D1',
        later_rule='resolve_after_own_action',seed=a.seed,belief_pooling=False)
    if a.solver=='iterative':
        config.pop('passes')
        config.update(continuation='independent_PBS_refreshed_occupancy_regret_matching',
            inner_updates=a.inner_updates,pair_tile=a.pair_tile,tie_tolerance=2e-6,prior_weight=1e-3)
    if (out/'config.json').exists():assert control.read(out/'config.json')==config
    else:control.atomic(out/'config.json',config)
    if a.solver=='iterative':
        from scripts.pbs_sog_iterative_continuation import IterativeRangeContinuationService
        service=IterativeRangeContinuationService(d,t,ref,batch=selected,updates=a.inner_updates,pair_tile=a.pair_tile)
    else:service=RangeContinuationService(d,t,ref,batch=selected,passes=a.passes)
    last_event=[0.]
    def progress(row):
        if time.monotonic()-last_event[0]>=5 or row.get('completed')==row.get('requested'):
            last_event[0]=time.monotonic();event(candidate=a.name,**row)
    search=RangeContinuationSearch(d,t,net,service=service,updates=512,extra_edges=4096,progress=progress)
    with torch.no_grad():
        if not (out/'opening.pt').exists():
            event(stage='opening_start',candidate=a.name,config=config)
            search.extra_edges=a.extra;x=d.new_full((1,len(d)),1/len(d))
            q=search.solve(0,x,x,updates=a.updates)
            assert all(bool(torch.isfinite(p).all()) for p in q.p)
            assert bool((q.e.continuation.abs()<=d[None]+1e-6).all())
            blocks=[OpeningBlock(q,s) for s in (0,1)]
            save(out/'opening.pt',blocks);control.atomic(out/'opening_summary.json',q.metrics)
            event(stage='opening_saved',candidate=a.name,**q.metrics)
            del q;gc.collect();torch.cuda.empty_cache();search.extra_edges=4096
        else:blocks=torch.load(out/'opening.pt',map_location='cpu',weights_only=False)
        if a.opening_only:return
        hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
        profiles=[];values=[];saved=rows(out/'matches.jsonl')
        for seat in (0,1):
            # These blocks are CPU policy caches, not fresh approximations.
            # Retaining common anchors avoids repeating identical compact solves.
            defender=SOGPolicy(search,seat,blocks[seat],max_blocks=256);attacker=StableActualD1(defender)
            players=[attacker,attacker];players[seat]=defender
            cv=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed+seat,inference_rows=16384)
            profiles.append((defender,players,cv))
            rr=[r for r in saved if r['seat']==seat]
            assert [r['index'] for r in rr]==list(range(len(rr))) and all(r['seed']==a.seed for r in rr)
            values.append([r['controlled'] for r in rr])
        start=time.perf_counter()
        # Alternate small seat panels so both win rates become visible early.
        while min(map(len,values))<a.games:
            for seat in (0,1):
                defender,players,cv=profiles[seat]
                stop=min(a.games,len(values[seat])+8)
                for i in range(len(values[seat]),stop):
                    tic=time.perf_counter();nsolve=defender.solves;secs=defender.seconds
                    cv.generator.manual_seed(a.seed+seat*10000+i+70000000)
                    record=play(d,t,players,np.random.default_rng(a.seed+seat*10000+i+50000000),control=cv,tracked=seat)
                    record.update(seconds=time.perf_counter()-tic,new_solves=defender.solves-nsolve,resolver_seconds=defender.seconds-secs)
                    with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(dict(seat=seat,index=i,seed=a.seed,**record))+'\n')
                    values[seat].append(record['controlled'])
                    event(stage='evaluation',candidate=a.name,seat=seat,completed=i+1,requested=a.games,
                          score=stats(values[seat]),seconds=time.perf_counter()-start,game_seconds=record['seconds'])
        scores={f'P{s+1}':stats(values[s]) for s in (0,1)}
        gap=100-sum(r['win_percent'] for r in scores.values())
        half=math.hypot(*[(r['ci95'][1]-r['ci95'][0])/2 for r in scores.values()])
        result=dict(scores=scores,gap=gap,gap_ci=[gap-half,gap+half],config=config,seed=a.seed,
                    seconds=time.perf_counter()-start,opening_metrics=blocks[0].metrics)
        control.atomic(out/'result.json',result);event(stage='score_complete',candidate=a.name,**result)
        if not a.name.endswith('smoke'):
            report=ROOT/(a.report or 'docs/experiments/showdown_rank6/2026-11-23_05-45-00_range_conditioned_continuation.md')
            with report.open('a',encoding='utf-8') as f:
                f.write('\n\n## Completed controlled own-D1 panel — '+control.utc()+'\n\n')
                f.write('| Policy | P1 win, 95% CI | P2 win, 95% CI | Gap, pp, 95% CI |\n|---|---:|---:|---:|\n')
                cells=[f"{r['win_percent']:.3f}% [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" for r in scores.values()]
                f.write('| '+a.name+' | '+' | '.join(cells)+f' | {gap:.3f} [{gap-half:.3f}, {gap+half:.3f}] |\n\n')
                f.write(f"{a.games} public trajectories per seat. Scoring {result['seconds']/60:.2f} minutes; "
                        f"opening {blocks[0].metrics['seconds']:.2f} seconds. "
                        'These intervals measure sampling error against this D1 attacker, not exact exploitability.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--timing-only',action='store_true')
    p.add_argument('--opening-only',action='store_true');p.add_argument('--restore',action='store_true')
    p.add_argument('--name',default='range_backward1_4k');p.add_argument('--batch',type=int)
    p.add_argument('--passes',type=int,default=1);p.add_argument('--games',type=int,default=128)
    p.add_argument('--updates',type=int,default=4096);p.add_argument('--extra',type=int,default=4096)
    p.add_argument('--seed',type=int,default=2026112223)
    p.add_argument('--solver',choices=['backward','iterative'],default='backward')
    p.add_argument('--study');p.add_argument('--report')
    p.add_argument('--inner-updates',type=int,default=128);p.add_argument('--pair-tile',type=int,default=32)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],
                cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));sys.exit(0)
    try:main(a)
    except Exception:event(stage='failed',error=traceback.format_exc());raise
    finally:
        if a.restore:
            gc.collect()
            if 'torch' in sys.modules:sys.modules['torch'].cuda.empty_cache()
            control.finish()
