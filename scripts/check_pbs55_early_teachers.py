"""Bounded full-action early depth-three teacher timing."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs55_mixed_collection import BatchedSearch,deepen_targets
from scripts.run_pbs30 import atomic_json


def main():
    import fcntl
    out=Path('artifacts/pbs55_learning_20261107')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(571333)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=SharedCompactValue(d,t,c).to(d.device).eval()
        state=torch.load(out/'pilot_resume.pt',map_location='cpu',weights_only=False);net.load_state_dict(state['model']);del state
        data=torch.load(out/'pilot_targets_second.pt',map_location='cpu',weights_only=True)
        choices=[int((data['last']-wanted).abs().argmin()) for wanted in (8,18)]
        subset={k:v[choices].clone() for k,v in data.items()}
        def log(**kw):
            event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            print(json.dumps(event),flush=True);atomic_json(out/'pilot_status.json',event)
        result=deepen_targets(net,BatchedSearch(d,t,net),subset,log,max_roots=2,updates=512,budget_seconds=90)
        result['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        atomic_json(out/'early_teachers.json',result);log(kind='early_teachers_complete',result=result)


if __name__=='__main__':main()
