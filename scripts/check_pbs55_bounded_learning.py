"""Finite physical-bounds check selected by self-play validation only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs55_mixed_collection import BatchedSearch,collect,deepen_targets
from scripts.run_pbs30 import atomic_json,save


def main():
    import fcntl
    out=Path('artifacts/pbs55_learning_20261107')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(571941)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=BoundedCompactValue(d,t,c).to(d.device).eval()
        state=torch.load(out/'pilot_resume.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(state['model']);opt=torch.optim.Adam(net.parameters(),lr=3e-5)
        opt.load_state_dict(state['optimizer']);replay=state['replay'];recipe=state['recipe']
        def log(**kw):
            event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            print(json.dumps(event),flush=True);atomic_json(out/'pilot_status.json',event)
        first=fit_weighted(net,opt,replay,steps=2000,lr=3e-5,log=log)
        search=BatchedSearch(d,t,net,adaptive=True)
        fresh,col=collect(search,256,1024,log,strong_updates=2048);search.clear()
        teachers=deepen_targets(net,search,fresh,log,max_roots=8,updates=512,budget_seconds=60)
        replay=(replay+[fresh])[-4:]
        second=fit_weighted(net,opt,replay,steps=2000,lr=3e-5,log=log)
        report=dict(first_fit=first,second_fit=second,collection=col,teachers=teachers,
            passed=first['rmse']['all']<=recipe['second_fit']['rmse']['all'] and second['accepted'])
        recipe['bounded']=True;recipe['bounds_check']=report
        save(out/'bounded_resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay,recipe=recipe))
        atomic_json(out/'bounded_gate.json',report);log(kind='bounded_gate_complete',report=report)


if __name__=='__main__':main()
