"""Finite value-error priority screen on actual encountered PBSs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree,frontier_features,select_frontiers
from scripts.pbs_frontier_probe import probe_frontier_values
from scripts.pbs_d1_precision import save_state
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_probe_selection_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v);print(json.dumps(v),flush=True)


@torch.no_grad()
def run(a):
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True;records=[]
    for index in (0,1,2):
        saved=torch.load(f'artifacts/pbs_frontier_cost_20261118/root_{index:03d}.pt',map_location='cpu',weights_only=False)
        row=saved['position'];x,y=(row[k].to(d.device) for k in ('x','y'));last=row['last']
        if a.reuse_features:
            features=torch.load(f'artifacts/pbs_probe_selection_20261118/root_{index:03d}.pt',
                map_location='cpu',weights_only=False)['features']
            probe={'seconds':0.}
        else:
            shallow=SelectiveFrontierTree(d,t,last,0)
            engine=SeatHalfEngine(shallow,net,1,graph=True,stable_numerics=True)
            engine.run(x,y,128,values=False);p=shallow.normalize_strategy(engine.sums[0])
            features=frontier_features(shallow,p,x,y)
            del engine;gc.collect();torch.cuda.empty_cache()
            probe=probe_frontier_values(shallow,p,x,y,net,updates=32,batch=64,
                log=lambda **kw:event(**(dict(root=index)|kw)))
            features.update({k:probe[k] for k in ('probe','probe_cf')})
        budget=int(features['cost'].sum()*.1);m=x*(y@d.T);m/=m.sum()
        full=saved['solved']['full']['root_policy'];results=[]
        for method in a.methods:
            chosen=select_frontiers(features,len(features['masks']),method,edge_budget=budget)
            tree=SelectiveFrontierTree(d,t,last,0,extensions=chosen)
            began=time.perf_counter();event(kind='selected_solve',root=index,last=last,method=method)
            engine=SeatHalfEngine(tree,net,1,graph=True,stable_numerics=True)
            result=engine.run(x,y,512,values=True,log=lambda **kw:event(**(dict(root=index,method=method)|kw)))
            policy=tree.normalize_strategy(engine.sums[0]);root=policy[0,:int(tree.degrees[0])].T.cpu()
            torch.cuda.synchronize()
            score=dict(method=method,edges=tree.e,probe_seconds=0. if method=='bundle' else probe['seconds'],seconds=time.perf_counter()-began,
                root_tv_to_full=float((.5*(root-full).abs().sum(1)*m[0].cpu()).sum()))
            results.append(score);event(kind='candidate_complete',root=index,**score)
            del tree,engine,result,policy;gc.collect();torch.cuda.empty_cache()
        record=dict(root=index,last=last,comparisons=results);records.append(record)
        atomic_json(OUT/'results.json',records)
        save_state(OUT/f'root_{index:03d}.pt',dict(summary=record,position=row,
            features={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in features.items()}))
    event(kind='complete',roots=len(records))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    p.add_argument('--reuse-features',action='store_true');p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--methods',nargs='+',default=['probe','probe_cf','bundle'])
    a=p.parse_args();OUT=a.out;OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
