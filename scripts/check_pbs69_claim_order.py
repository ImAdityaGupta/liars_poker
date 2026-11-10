import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs69_runtime import game69,new_model,Opponent69
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs69_pool_eval import evaluate_pool
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json

def main():
    base=Path('artifacts/pbs69_20261105')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game69('cuda');net=new_model(d,t,c);net.chunk=65536
        net.load_state_dict(torch.load(base/'main/round0003.pt',map_location='cpu',weights_only=False)['model']);net.eval()
        search=DispatchSearch(d,t,net,canonical_batch=16);op=Opponent69('B')
        results=[]
        for evaluator in (evaluate_pool,evaluate_claim_order):
            search.clear();results.append(evaluator(search,op,8,lambda **kw:None,updates=32,seed=412,controls=True))
        scores=float(np.max(np.abs(np.array(results[0]['scores'])-np.array(results[1]['scores']))))
        controls=float(np.max(np.abs(np.array(results[0]['controls'])-np.array(results[1]['controls']))))
        # The control baseline may be any state/action function: batching its
        # inference changes rounding, not the zero-mean correction identity.
        # The actual scored policy must still match tightly.
        assert scores<1e-6 and controls<5e-4,(scores,controls)
        record=dict(passed=True,max_score_difference=scores,max_control_difference=controls,
                    seconds=[r['seconds'] for r in results],updates=32,games_per_seat=8)
        atomic_json(base/'eval_optimization/claim_order_gate.json',record);print(json.dumps(record),flush=True)
if __name__=='__main__':main()
