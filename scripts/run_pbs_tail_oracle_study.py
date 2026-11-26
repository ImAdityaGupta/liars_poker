"""Exact conditional-tail BR checks for root decisions proposed by search.

Use complete-game CFR+ as a common continuation, substitute ONLY the first
two plies of each candidate, and compute exact BR values in the full tail.
This judges planning quality without declaring four-ply HALF0 an oracle.
"""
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
from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree,frontier_features,select_frontiers,half_refutation
from scripts.run_pbs30 import atomic_json
from scripts.pbs_d1_precision import save_state
from scripts.pbs_terminal_memory import solve_terminal_reference,terminal_certificate

OUT=Path('artifacts/pbs_tail_oracle_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def scalar_score(result):
    return {k:float(result[k].reshape(-1)[0]) for k in ('gap_percent','p1_win','p2_win','ev')}


@torch.no_grad()
def run(a):
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    positions=[];seen=set()
    for path in sorted(Path('artifacts/pbs_handoff_20261118/positions').glob('N006_*.pt')):
        for row in torch.load(path,map_location='cpu',weights_only=False):
            rem=t.shape[-1]-row['last']-1
            if 8<=rem<=a.max_remaining and row['history'] not in seen:
                positions.append(row);seen.add(row['history'])
    positions.sort(key=lambda r:r['last'],reverse=True)
    positions=positions[:a.roots];assert positions
    save_state(OUT/'panel.pt',positions);results=[]
    for index,row in enumerate(positions):
        dest=OUT/f'root_{index:03d}.json'
        if dest.exists():results.append(json.loads(dest.read_text()));continue
        last=row['last'];remaining=t.shape[-1]-last-1;x,y=(row[k].to(d.device) for k in ('x','y'))
        event(kind='terminal_oracle_start',root=index,last=last,remaining=remaining,updates=a.oracle_updates)
        began=time.perf_counter();tree=CallTree(d,t,last,0,depth=remaining+2)
        teacher,oracle=solve_terminal_reference(tree,x,y,a.oracle_updates,
            log=lambda **kw:event(**(dict(root=index)|kw)))
        certificate=scalar_score(oracle)
        seconds=time.perf_counter()-began
        event(kind='terminal_oracle_complete',root=index,last=last,seconds=seconds,**certificate)
        del oracle;gc.collect();torch.cuda.empty_cache()
        # The first two complete legal-action layers share the same packed
        # order. Extract once; never loop over millions of GPU edges in Python.
        root_edges=torch.cat([z['edges'] for z in tree.levels[:2]])
        features=None;comparisons=[]
        for name,depth in [('half2',2),('half4',4),('half6',6),('reach10',2),('refute10',2)]:
            extensions=[]
            if name.endswith('10'):
                extensions=select_frontiers(features,len(features['masks']),
                    'reach' if name=='reach10' else 'refute',edge_budget=int(features['cost'].sum()*.1))
            local=SelectiveFrontierTree(d,t,last,0,base_depth=depth,extensions=extensions)
            event(kind='candidate_start',root=index,last=last,method=name,edges=local.e)
            began=time.perf_counter()
            e=SeatHalfEngine(local,net,1,refresh=4,graph=True,stable_numerics=True)
            result=e.run(x,y,a.updates,values=False,log=lambda **kw:event(**(dict(root=index,method=name)|kw)))
            average=local.normalize_strategy(e.sums[0])
            local_edges=torch.cat([z['edges'] for z in local.levels[:2]])
            assert torch.equal(root_edges,local_edges)
            assert torch.equal(tree.parent[root_edges],local.parent[local_edges])
            assert torch.equal(tree.column[root_edges],local.column[local_edges])
            prefix=average[:,local_edges].clone()
            if name=='half2':
                features=frontier_features(local,average,x,y)
                features['refute']=half_refutation(local,average,x,y,net)
                features={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in features.items()}
            torch.cuda.synchronize();search_seconds=time.perf_counter()-began
            del e,result,average,local;gc.collect();torch.cuda.empty_cache()
            candidate=teacher.clone();candidate[:,root_edges]=prefix
            measured=scalar_score(terminal_certificate(tree,candidate,x,y))
            record=dict(method=name,seconds=search_seconds,**measured,
                extra_gap_pp=measured['gap_percent']-certificate['gap_percent'],
                p1_loss_pp=certificate['p1_win']-measured['p1_win'],
                p2_loss_pp=certificate['p2_win']-measured['p2_win'])
            comparisons.append(record);event(kind='candidate_complete',root=index,**record)
            del candidate,prefix;gc.collect();torch.cuda.empty_cache()
        result=dict(root=index,history=row['history'],last=last,remaining=remaining,
            oracle=certificate,oracle_seconds=seconds,oracle_updates=a.oracle_updates,
            candidate_updates=a.updates,comparisons=comparisons)
        atomic_json(dest,result);results.append(result);atomic_json(OUT/'results.json',results)
        del teacher,tree;gc.collect();torch.cuda.empty_cache()
    event(kind='complete',roots=len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    p.add_argument('--roots',type=int,default=4);p.add_argument('--max-remaining',type=int,default=20)
    p.add_argument('--oracle-updates',type=int,default=2048);p.add_argument('--updates',type=int,default=512)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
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
            run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
