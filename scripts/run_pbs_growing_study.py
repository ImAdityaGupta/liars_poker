"""Test whether reselecting branches after a partial solve earns its cost."""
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
from scripts.pbs_adaptive_half import choose_growing_tree
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.pbs_d1_precision import save_state
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_growing_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v);print(json.dumps(v),flush=True)


@torch.no_grad()
def run():
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    summaries=[]
    for index in (0,1,2):
        saved=torch.load(f'artifacts/pbs_frontier_cost_20261118/root_{index:03d}.pt',map_location='cpu',weights_only=False)
        row=saved['position'];x,y=(row[k].to(d.device) for k in ('x','y'))
        last=row['last'];m=x*(y@d.T);m/=m.sum()
        destination=OUT/f'root_{index:03d}.pt'
        if destination.exists():summaries.append(torch.load(destination,weights_only=False)['summary']);continue
        results={}
        for name,passes,probe,updates in [('full2048',None,0,2048),('one128',1,128,512),
            ('two128',2,128,512),('four64',4,64,512),('two128_2048',2,128,2048)]:
            began=time.perf_counter();event(kind='starting',root=index,last=last,method=name)
            if passes is None:
                tree=SelectiveFrontierTree(d,t,last,0,base_depth=4);diagnostics=[]
            else:
                tree,diagnostics=choose_growing_tree(d,t,net,last,0,x,y,fraction=.1,
                    probe_updates=probe,passes=passes,log=lambda **kw:event(**(dict(root=index,method=name)|kw)))
            torch.cuda.synchronize();setup_seconds=time.perf_counter()-began
            engine=SeatHalfEngine(tree,net,1,graph=True,stable_numerics=True)
            result=engine.run(x,y,updates,values=True,log=lambda **kw:event(**(dict(root=index,method=name)|kw)))
            p=tree.normalize_strategy(engine.sums[0]);degree=int(tree.degrees[0]);root=p[0,:degree].T.cpu()
            torch.cuda.synchronize();seconds=time.perf_counter()-began
            results[name]=dict(root_policy=root,seconds=seconds,selection_seconds=setup_seconds,
                updates=updates,edges=tree.e,diagnostics=diagnostics,values=[v.cpu() for v in result['values']])
            event(kind='candidate_complete',root=index,last=last,method=name,seconds=seconds,edges=tree.e)
            del tree,engine,result,p;gc.collect();torch.cuda.empty_cache()
        reference=results['full2048']['root_policy'];comparisons=[]
        for name,z in results.items():
            z['root_tv_to_2048']=float((.5*(z['root_policy']-reference).abs().sum(1)*m[0].cpu()).sum())
            comparisons.append({k:v for k,v in z.items() if k not in ('root_policy','values','diagnostics')}|dict(method=name))
        previous=saved['solved']['full']['root_policy']
        summary=dict(root=index,last=last,history=row['history'],comparisons=comparisons,
            full512_tv_to_full2048=float((.5*(previous-reference).abs().sum(1)*m[0].cpu()).sum()))
        save_state(destination,dict(summary=summary,position=row,results=results));summaries.append(summary)
        atomic_json(OUT/'results.json',summaries)
    event(kind='complete',roots=len(summaries))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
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
            run()
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
