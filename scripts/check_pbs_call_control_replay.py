"""Distinguish control-variate changes from numerical cohort-size effects."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


def main():
    out=Path('artifacts/pbs_call_controls_20261115')
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');op=Opponent55(path='artifacts/reference_hybrid152k/average_policy')
    reference=json.loads((out/'confirmation_depth2.json').read_text())
    old=json.loads(Path('artifacts/pbs_call_depth_eval_20261115/games_depth2.json').read_text())
    result={}
    for cohort in (64,256):
        search=SimpleLeafSearch(d,t,HalfCallValue(d,t,c).eval(),mode='call',batches=(16,32,64),adaptive=True)
        r=evaluate_claim_order(search,op,256,lambda **kw:None,updates=512,seed=141949,controls=False,cohort_size=cohort)
        atomic_json(out/f'uncontrolled_cohort{cohort}.json',r)
        raw=np.asarray(r['scores']);target=np.asarray(reference['scores'] if cohort==64 else old['scores'])
        result[str(cohort)]=dict(max_difference=float(np.abs(raw-target).max()),
            mean_abs_difference=float(np.abs(raw-target).mean()),
            differing_trajectories=int((np.abs(raw-target)>1e-7).sum()),seconds=r['seconds'])
        if cohort==64:assert result[str(cohort)]['max_difference']<1e-8,result
        atomic_json(out/'replay_parity.json',result);print(json.dumps(result),flush=True)
        search.clear();del search;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
