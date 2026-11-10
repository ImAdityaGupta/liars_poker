"""Fixed-policy pooled pilot and independent confirmation with frozen controls."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,math,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs69_runtime import game69,new_model,Opponent69
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs69_pool_eval import evaluate_pool
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_match_controls import fit_coefficients,summarize_controlled
from scripts.run_pbs30 import atomic_json

def main(a):
    base=Path('artifacts/pbs69_20261105');out=base/'eval_optimization'
    if a.confirm and not a.claim_order and (out/'HOLD_CONFIRMATION').exists():
        print('Confirmation held for topological scheduler checks',flush=True);return
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);assert (base/'main/PAUSE').exists()
        gate=json.loads((out/'dispatch_sampling.json').read_text());assert gate['complete'] and gate['sorted_passed']
        torch.set_num_threads(1);torch.manual_seed(405)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game69('cuda');net=new_model(d,t,c);net.chunk=65536
        net.load_state_dict(torch.load(base/'main/round0003.pt',map_location='cpu',weights_only=False)['model']);net.eval()
        search=DispatchSearch(d,t,net,canonical_batch=16,adaptive=False)
        opponent=Opponent69('B')
        def log(**kw):
            kw['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
            print(json.dumps(kw),flush=True);atomic_json(out/'pool_status.json',kw)
        coefficients=None;games=a.games
        if a.confirm:
            pilot=json.loads((out/'pool_pilot.json').read_text());coefficients=pilot['coefficients']
            for s in pilot['controlled']:
                s['ci95']=None;s['ci_method']='same-sample fitted pilot; descriptive only, not confirmation'
            atomic_json(out/'pool_pilot.json',pilot)
            needed=max(pilot['projected_games_for_1pp'])
            # Independent pilot determines a fixed confirmation count; cap the
            # development confirmation at about30min using measured throughput.
            affordable=max(256,int(1800/pilot['result']['seconds']*pilot['result']['games_per_seat']))
            games=min(2048,max(512,128*math.ceil(needed/128)),128*max(2,affordable//128))
            if a.claim_order:games=128*math.ceil(needed/128)
        log(kind='pool_start',games_per_seat=games,confirmation=a.confirm,coefficients=coefficients)
        evaluator=evaluate_claim_order if a.claim_order else evaluate_pool
        result=evaluator(search,opponent,games,log,seed=2026110523+(100 if a.confirm else 0),coefficients=coefficients)
        if coefficients is None:coefficients=[fit_coefficients(result['scores'][s],result['controls'][s]) for s in (0,1)]
        controlled=[summarize_controlled(result['scores'][s],result['controls'][s],coefficients[s]) for s in (0,1)]
        if not a.confirm:
            for s in controlled:
                s['ci95']=None;s['ci_method']='same-sample fitted pilot; descriptive only, not confirmation'
        projected=[math.ceil(1.96**2*r['variance']/.01**2*1.15) for r in controlled]
        record=dict(result=result,coefficients=coefficients,controlled=controlled,
            projected_games_for_1pp=projected,confirmation=a.confirm,
            note='Independent confirmation' if a.confirm else 'Coefficient fit uses pilot; adjusted pilot CIs are NOT confirmation')
        atomic_json(out/('pool_confirmation.json' if a.confirm else 'pool_pilot.json'),record)
        log(kind='pool_complete',seconds=result['seconds'],scored_seats=result['seats'],controlled=controlled,
            projected_games_for_1pp=projected,confirmation=a.confirm)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=256);p.add_argument('--confirm',action='store_true');p.add_argument('--claim-order',action='store_true')
    main(p.parse_args())
