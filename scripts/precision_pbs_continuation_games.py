"""Cache exact opening integration, then rescore saved N0 trajectories.

Only the estimator changes. The defender and its actual D1 remain frozen.
The fixed immediate-CALL baseline is independent of the fitted M bank.
"""
import argparse
import hashlib
import json
import time
import traceback
import torch
from scripts.pbs_continuation_study import ROOT,OUT,setup,read,atomic,save,event,clean
from scripts.run_pbs_continuation_policy import folder_for
from scripts.pbs_exact_opening import ExactOpening,FrozenOpeningRows,frontier_baselines
from scripts.replay_pbs_opening_controls import replay
from scripts.refit_precision_stats import METHOD,estimate,combine

@torch.no_grad()
def run(kind,count,smoke=False):
    from scripts.run_pbs_opening_precision import load_rows_only
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    d,t,c,original=setup();folder=folder_for(kind,count,smoke);destination=folder/'precision'
    receipt=read(folder/'opening/complete.json');assert receipt
    ident=dict(opening=receipt['identity'],method=METHOD,control='H152 rollouts256 coefficient1',baseline='immediate CALL',
        exact_budget_seconds=120,version=1)
    prior=read(destination/'identity.json')
    if prior:assert prior==ident
    else:atomic(destination/'identity.json',ident)
    plan=load_rows_only(folder/'opening');controls=HybridRolloutControls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),
        t,counts=(256,),seed=2026112400,inference_rows=16384)
    controls.original_d=d;matrix=(original.call_utility+original.correction).clamp(-1,1);scores={};details={};began=time.perf_counter()
    for seat in (0,1):
        rows=FrozenOpeningRows(plan,seat,d.device);exact=ExactOpening(rows,d,t,seat,0)
        cache_path=destination/f'exact_p{seat+1}.pt'
        if cache_path.exists():
            saved=torch.load(cache_path,map_location='cpu',weights_only=False);info=saved['info'];values=saved['values'];integrated=saved['integrated']
        else:
            info=exact.integrate(log=lambda v:event(stage='exact_opening',arm=kind,train_per_claim=count,seat=seat,**v),max_seconds=120)
            baseline=frontier_baselines(exact.frontier,d,t,matrix,seat)[:,0].cpu().tolist()
            values={r.history:b for r,b in zip(exact.frontier,baseline)};integrated=sum(r.mass*b for r,b in zip(exact.frontier,baseline))
            save(cache_path,dict(info=info,values=values,integrated=integrated))
        exact.frontier.clear();boundary=set(values);path=destination/f'p{seat+1}_replay.json';saved=read(path)
        known={r['index']:r for r in saved.get('records',[])}
        records=[read(p) for p in sorted((folder/'n0/records').glob(f'p{seat+1}_*.json'))]
        cache={};output=[];residuals=[];max_error=0.
        for i,record in enumerate(records):
            fingerprint=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest();r=known.get(i)
            if r:assert r['record_sha256']==fingerprint
            else:r=dict(index=i,record_sha256=fingerprint,**replay(record,rows,exact,boundary,controls,cache))
            output.append(r)
            if r['tail']:residuals.append(r['suffix_controlled']-values[r['history']])
            else:max_error=max(max_error,abs(r['replay_error']))
            if (i+1)%16==0:
                atomic(path,dict(integral=info,records=output));event(stage='precision_replay',arm=kind,train_per_claim=count,seat=seat,completed=i+1,requested=len(records))
        atomic(path,dict(integral=info,records=output));scores[f'P{seat+1}']=estimate(info,integrated,residuals,len(records))
        details[f'P{seat+1}']=dict(integral=info,call_baseline_integral=integrated,max_replay_error=max_error)
        del rows,exact,cache;clean()
    result=dict(arm=kind,train_per_claim=count,prefix=0,method=METHOD,scores=scores,details=details,**combine(scores),seconds=time.perf_counter()-began)
    atomic(destination/'result.json',result);event(stage='precision_complete',arm=kind,train_per_claim=count,result=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',default='game');p.add_argument('--train',type=int,default=128);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    try:run(a.arm,a.train,a.smoke)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
