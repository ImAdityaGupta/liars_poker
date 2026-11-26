"""Finite production-shape gate/sweep; no policy or training settings changed."""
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
from scripts.pbs_current_half_learning import CurrentHalfBroadEngine
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.run_pbs_frontier_study import panel
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_half_fast_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v);print(json.dumps(v),flush=True)


@torch.no_grad()
def run(a):
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    positions=panel(4);rows=[]
    for pindex in (0,len(positions)-1):
        row=positions[pindex];x,y=(row[k].to(d.device) for k in ('x','y'))
        base=SelectiveFrontierTree(d,t,row['last'],0)
        for depth in (2,4):
            extensions=[] if depth==2 else [m for m in base.masks if m.bit_count()==2]
            tree=SelectiveFrontierTree(d,t,row['last'],0,extensions=extensions)
            reference=None
            methods=[('original',None),('seat_only',None)]+[(f'packed{n}',n) for n in (128,256,512,1024,2048)]
            for name,chunk in methods:
                event(kind='timing',root=pindex,last=row['last'],depth=depth,method=name)
                torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
                common=dict(refresh=4,graph=True,chunk=2048,stable_numerics=True)
                engine=CurrentHalfBroadEngine(tree,net,1,**common) if name=='original' else SeatHalfEngine(
                    tree,net,1,packed=chunk is not None,leaf_chunk=chunk or 2048,**common)
                engine.prepare_graphs(x,y);torch.cuda.synchronize();setup_seconds=time.perf_counter()-began
                began=time.perf_counter();result=engine.run(x,y,a.updates,values=True)
                torch.cuda.synchronize();seconds=time.perf_counter()-began
                average=tree.normalize_strategy(engine.sums[0]).cpu()
                value=tuple(v.cpu() for v in result['values'])
                if reference is None:reference=(average.clone(),tuple(v.clone() for v in value))
                diff=(average-reference[0]).abs();degree=int(tree.degrees[0]);m=x*(y@d.T);m/=m.sum()
                record=dict(root=pindex,last=row['last'],depth=depth,method=name,updates=a.updates,
                    setup_seconds=setup_seconds,solve_seconds=seconds,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    exact_policy=bool(torch.equal(average,reference[0])),max_policy_error=float(diff.max()),
                    root_tv=float((diff[0,:degree].sum(0).to(d.device)*m[0]).sum()/2),
                    max_value_error=max(float((v-r).abs().max()) for v,r in zip(value,reference[1])))
                record['small_numerical_change']=record['root_tv']<1e-4 and record['max_value_error']<1e-4
                rows.append(record);atomic_json(OUT/'results.json',rows);event(kind='timed',**record)
                del engine,result,average,value,diff;gc.collect();torch.cuda.empty_cache()
    event(kind='complete',comparisons=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    p.add_argument('--updates',type=int,default=128);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            result=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',
                'tests/test_pbs_half_direct_fast.py','tests/test_pbs_selective_frontier.py'],capture_output=True,text=True)
            (OUT/'gates.log').write_text(result.stdout+result.stderr)
            assert result.returncode==0,(result.stdout,result.stderr)
            run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
