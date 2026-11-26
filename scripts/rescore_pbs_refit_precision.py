"""Exact opening + fixed CALL frontier baseline + suffix-only action controls.

Only ordinary D1 changes estimator, chosen from a historical pilot before the
refit results. Saved public games, policies, attackers and standard scores stay
intact. Prefix-N scores retain their original estimator. No policy searches.
"""
import argparse
import gc
import hashlib
import json
import time
import torch
from scripts.run_pbs_opening_precision import ROOT, LAB, OLD, load_rows_only
from scripts.control_pbs_leaf_study import atomic, utc
from scripts.run_pbs_m_refit import OUT, read, setup
from scripts.pbs_exact_opening import ExactOpening, FrozenOpeningRows, frontier_baselines
from scripts.replay_pbs_opening_controls import replay
from scripts.refit_precision_stats import METHOD, estimate, combine


def record_hash(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def run(policy='refit'):
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    updates=4096 if policy in ('refit','historical_4096') else 8192
    base=OUT/'refit' if policy=='refit' else OLD
    destination=OUT/'precision'/policy
    destination.mkdir(parents=True,exist_ok=True)
    def log(**row):
        value=dict(utc=utc(),policy=policy,**row)
        atomic(OUT/'precision_status.json',value)
        print(json.dumps(value),flush=True)
    start=time.perf_counter()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    source=OUT/('refitted_M.pt' if policy=='refit' else 'original_M.pt')
    d,t,_,net=setup(source)
    folder=base/f'opening_{updates}'
    receipt=read(folder/'complete.json')
    ident=dict(version=1,method=METHOD,opening=receipt,
               control='reference_hybrid152k/average_policy',rollouts=256,
               seed_offset=70000000,baseline='immediate CALL, coefficient 1')
    prior=read(destination/'identity.json')
    if prior:assert prior==ident, 'Precision cache identity changed'
    else:atomic(destination/'identity.json',ident)
    log(stage='precision_loading',opening_updates=updates)
    plan=load_rows_only(folder)
    controls=HybridRolloutControls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),
        t,counts=(256,),seed=2026112400,inference_rows=16384)
    controls.original_d=d
    # Only column zero (CALL) is used. M here is irrelevant to this estimator.
    matrix=(net.call_utility+net.correction).clamp(-1,1)
    scores={};details={}
    for seat in (0,1):
        rows=FrozenOpeningRows(plan,seat,d.device)
        exact=ExactOpening(rows,d,t,seat,0)
        info=exact.integrate()
        baseline=frontier_baselines(exact.frontier,d,t,matrix,seat)[:,0].cpu().tolist()
        values={r.history:b for r,b in zip(exact.frontier,baseline)}
        integrated=sum(r.mass*b for r,b in zip(exact.frontier,baseline))
        boundary=set(values)
        exact.frontier.clear()
        path=destination/f'p{seat+1}_replay.json'
        saved=read(path)
        if saved:
            assert abs(saved['integral']['win_contribution']-info['win_contribution'])<1e-9
            assert abs(saved['integral']['tail_mass']-info['tail_mass'])<1e-9
        known={r['index']:r for r in saved.get('records',[])}
        records=[read(p) for p in sorted((base/f'eval_{updates}/n0/records').glob(f'p{seat+1}_*.json'))]
        cache={};output=[];residuals=[];verified=0;max_error=0.
        for i,record in enumerate(records):
            assert record['seat']==seat and record['index']==i
            fingerprint=record_hash(record)
            r=known.get(i)
            if r:assert r['record_sha256']==fingerprint, 'Saved game changed since control replay'
            else:
                r=dict(index=i,record_sha256=fingerprint,**replay(record,rows,exact,boundary,controls,cache))
            output.append(r)
            if r['tail']:residuals.append(r['suffix_controlled']-values[r['history']])
            else:verified+=1;max_error=max(max_error,abs(r['replay_error']))
            if (i+1)%32==0:
                atomic(path,dict(integral=info,records=output))
                log(stage='precision_control_replay',seat=seat,completed=i+1,requested=len(records))
        atomic(path,dict(integral=info,records=output))
        scores[f'P{seat+1}']=estimate(info,integrated,residuals,len(records))
        details[f'P{seat+1}']=dict(integral=info,call_baseline_integral=integrated,
                                  inside_games_verified=verified,max_replay_error=max_error)
        log(stage='precision_seat_complete',seat=seat,score=scores[f'P{seat+1}'])
        del rows,exact,cache
        gc.collect();torch.cuda.empty_cache()
    result=dict(utc=utc(),policy=policy,opening_updates=updates,prefix=0,method=METHOD,
                scores=scores,details=details,**combine(scores),seconds=time.perf_counter()-start,
                note='Fixed CALL baseline chosen on historical data; independent seats; tail-conditional normal CIs.')
    atomic(destination/'result.json',result)
    log(stage='precision_complete',result=result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',choices=['refit','historical_4096','historical_8192'],default='refit')
    run(parser.parse_args().policy)
