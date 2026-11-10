"""Measure complete collection passes while the frozen opponent transfers."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,new_model,TrainingSearch
from scripts.pbs69_runtime import EvaluationSearch
from scripts.pbs30_training import collect as old_collect,fit
from scripts.pbs_claim_order_collection import collect
from scripts.run_pbs30 import atomic_json

def main():
    import fcntl
    out=Path('artifacts/pbs55_20261105')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        chosen=json.loads((out/'tuning_progress.json').read_text())['selected']
        d,t,c=game55('cuda');net=new_model(d,t,c);net.chunk=chosen['inference_chunk']
        old=EvaluationSearch(d,t,net,canonical_batch=chosen['batch']);torch.manual_seed(5554)
        _,baseline=old_collect(old,128,32,lambda **r:print(json.dumps(dict(benchmark='old',**r)),flush=True))
        old.clear();del old;gc.collect();torch.cuda.empty_cache()
        search=TrainingSearch(d,t,net,canonical_batch=chosen['batch']);torch.manual_seed(5554)
        data,col=collect(search,128,32,lambda **r:print(json.dumps(dict(benchmark='new',**r)),flush=True))
        search.clear();opt=torch.optim.Adam(net.parameters(),lr=.00015)
        fitted=fit(net,opt,[data],8,128,.00015,lambda **r:None)
        episodes=max(128,min(1024,128*max(1,int(900/max(col['seconds']*16,1)))))
        record=dict(baseline=baseline,collection=col,fit=fitted,episodes=episodes,
            caveat='Same seed and episodes; scheduler changes RNG assignment, so trajectories differ.')
        atomic_json(out/'collection_tuning.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':main()
