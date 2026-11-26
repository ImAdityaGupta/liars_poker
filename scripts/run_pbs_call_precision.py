"""Independent larger gameplay check of the inexpensive network-free resolver."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_finite_baseline_study')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior study failed.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');op=Opponent55(path='artifacts/reference_hybrid152k/average_policy');net=HalfCallValue(d,t,c).eval()
    results={}
    bank=torch.load('artifacts/pbs_frozen_shallow_20261114/payoff_bank.pt',map_location='cpu',weights_only=False)['payoff'].cuda()
    net.frozen_payoff=bank
    for mode,updates in [('call',512),('call',2048),('fixed',512)]:
        key=f'{mode}_{updates}'
        search=SimpleLeafSearch(d,t,net,mode=mode,batches=(16,32,64),adaptive=True)
        log(kind='game_start',mode=mode,updates=updates,games_per_seat=1024)
        with torch.no_grad():
            r=evaluate_claim_order(search,op,1024,lambda **kw:log(budget=updates,**kw),updates=updates,seed=141949,controls=False,
                cohort_size=256,cohort_callback=lambda r:atomic_json(out/f'partial_{key}.json',r))
        atomic_json(out/f'games_{key}.json',r)
        results[key]={k:r[k] for k in ('seats','seconds','opening_seconds','search_queries','games_per_seat','updates')}
        atomic_json(out/'results.json',results);log(kind='budget_complete',mode=mode,updates=updates,summary=results[key])
        search.clear();del search;gc.collect();torch.cuda.empty_cache()
    log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--after',a.after],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
