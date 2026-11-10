"""Profile the actual saved-start replay, including persistent D1 action reuse."""
from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_r_tensor_eval import RTensorEvaluator
from scripts.cfr69_four_storage import save_json

torch.set_num_threads(1)
root=Path('artifacts/cfr69_rho_meta_20261026')
out=Path('artifacts/cfr69_rho_tensor_precision_20261028/optimized_benchmark.json')
gpu=RTensorEvaluator('artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy',root/'solve_rho01/snapshot_02000',early=root/'evaluation_rho01/optimized_early_d1/early_policy.npz')
gpu.cache_choices=False
reference=gpu.score(2048,seed=73,batch=2048)
gpu.cache_choices=True
got=gpu.score(2048,seed=73,batch=2048)
np.testing.assert_allclose(reference,got,atol=2e-6,rtol=0)
result=dict(parity_error=float(np.max(np.abs(reference-got))),runs=[])
for batch in (2048,8192,16384,32768,65536):
    gpu.choice_cache.clear();gpu.choice_cache_hits=gpu.choice_cache_misses=0
    for repeat in range(2):
        start=time.perf_counter();values=gpu.score(65536,start=repeat*65536,batch=batch);torch.cuda.synchronize()
        row=dict(batch=batch,repeat=repeat,seconds=time.perf_counter()-start,cache_size=len(gpu.choice_cache),hits=gpu.choice_cache_hits,misses=gpu.choice_cache_misses)
        result['runs'].append(row);save_json(out,result);print(json.dumps(row),flush=True)
