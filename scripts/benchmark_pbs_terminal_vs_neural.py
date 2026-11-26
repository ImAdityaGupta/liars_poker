"""Bounded same-belief throughput comparison; no fitting or learner changes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_terminal_solver import TerminalEngine
from scripts.pbs_target_budget_diagnostic import solve_summary,write_json


@torch.no_grad()
def main(a):
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    package=torch.load('artifacts/pbs_plateau_20261114/B/panel.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda');data=package['data'];net=make_model(d,t,c,package['model_config'],package['model']).eval()
    records=[];start=time.perf_counter()
    for remaining in (8,12,14):
        last=68-remaining;ids=torch.argsort((data['last']-last).abs(),stable=True)[:8]
        x,y=data['x'][ids].cuda(),data['y'][ids].cuda();matched=bool((data['last'][ids]==last).all())
        for depth in (2,4,None):
            tree=SharedMassTree(d,t,last,0,depth=depth,shared_calls=True)
            if depth is None:
                engine=TerminalEngine(tree,8,graph=True)
                setup=engine.run(x,y,8,evaluate=False)['setup_seconds']
                result=engine.run(x,y,512)
                seconds=result['seconds'];scoring=result['evaluation_seconds'];scale=1.
            else:
                cls=RepresentationEngine if depth==2 else BroadAvgEngine
                tick=time.perf_counter();engine=cls(tree,net,8,refresh=4,graph=True,stable_numerics=True)
                solve_summary(engine,x,y,8,depth==4);torch.cuda.synchronize();setup=time.perf_counter()-tick
                tick=time.perf_counter();solve_summary(engine,x,y,64,depth==4);torch.cuda.synchronize()
                seconds=time.perf_counter()-tick;scoring=None;scale=8.
                result={}
            row=dict(remaining=remaining,depth=depth,batch=8,matched_last=matched,nodes=tree.n,
                setup_seconds=setup,measured_seconds=seconds,projected_512_seconds=seconds*scale,
                projection=depth is not None,evaluation_seconds=scoring,
                max_gap_percent=float(result['gap_percent'].max()) if depth is None else None)
            records.append(row);print(json.dumps(row),flush=True)
            write_json(a.out,dict(records=records,seconds=time.perf_counter()-start))
            del engine,tree,result;gc.collect();torch.cuda.empty_cache()
    write_json(a.out,dict(records=records,seconds=time.perf_counter()-start,status='complete'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
