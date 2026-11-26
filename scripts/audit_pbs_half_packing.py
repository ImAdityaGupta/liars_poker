"""Explain grouped/packed HALF0 differences before adopting faster arithmetic.

Use actual encountered PBSs and their shallow averaged-search leaf ranges.
Compare single leaf evaluations against float64, separating tiny utility
rounding from discontinuous changes of the deterministic best-action policy.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_direct_fast import SeatHalfLeaf, SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.pbs18_value_v2 import valid_range
from scripts.run_pbs30 import atomic_json

OUT = Path('artifacts/pbs_half_packing_audit_20261118')


def event(**kw):
    value = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
    atomic_json(OUT/'status.json', value)
    print(json.dumps(value), flush=True)


@torch.no_grad()
def inspect(leaf, rx, ry):
    choices = torch.empty_like(rx, dtype=torch.long)
    bests = torch.empty_like(rx)
    seconds = torch.empty_like(rx)
    # Global claim index: CALL at latest, raises at larger indices.
    for ids, s in leaf.parts:
        x, y = valid_range(valid_range(rx[ids])), valid_range(valid_range(ry[ids]))
        if s.actor: x, y = y, x
        mass = y@s.d.T
        q = (y[None]@s.call.transpose(1, 2)).transpose(0, 1)
        q = (q*s.sign)/mass[:, None].clamp_min(1e-30)
        q = q.masked_fill(~s.legal, -torch.inf)
        top = q.topk(min(2, q.shape[1]), dim=1).values
        choices[ids] = q.argmax(1)+s.start
        bests[ids] = top[:, 0]
        seconds[ids] = top[:, -1]
    return choices, bests, seconds


@torch.no_grad()
def run():
    d,t,c = setup()
    net = HalfCallValue(d,t,c).eval(); net.zero_residual = True
    net64 = HalfCallValue(d.double(),t.double(),c).double().eval(); net64.zero_residual = True
    results = []
    panel = torch.load('artifacts/pbs_frontier_20261118/panel.pt', map_location='cpu', weights_only=False)
    for index, row in enumerate(panel[:3]):
        x,y = (row[k].to(d.device) for k in ('x','y'))
        tree = SelectiveFrontierTree(d,t,row['last'],row['actor'])
        engine = SeatHalfEngine(tree,net,1,graph=True,stable_numerics=True)
        engine.run(x,y,512,values=False)
        p = tree.normalize_strategy(engine.sums[0])
        reach = tree.reaches(p,x,y)
        rx,ry = (r[0,tree.boundary].clone() for r in reach)
        last = tree.lasts[tree.boundary]
        del engine,p;gc.collect();torch.cuda.empty_cache()
        for mode in ('actual', 'floor1e-4'):
            a,b = rx,ry
            if mode != 'actual':
                a = .9999*valid_range(a)+.0001/a.shape[1]
                b = .9999*valid_range(b)+.0001/b.shape[1]
            own = a if row['actor']==0 else b
            joint = a*(b@d.T) if row['actor']==0 else b*(a@d)
            weights = joint/joint.sum().clamp_min(1e-30)
            configs = [('grouped32',net,a,b,False,2048), ('packed32',net,a,b,True,2048),
                       ('grouped64',net64,a.double(),b.double(),False,2048),
                       ('packed64',net64,a.double(),b.double(),True,2048)]
            outputs={}
            for name,n,aa,bb,packed,chunk in configs:
                leaf = SeatHalfLeaf(n,last,row['actor'],chunk,packed=packed)
                choice,best,second = inspect(leaf,aa,bb)
                values = leaf.only(aa,bb)
                outputs[name]=(choice,best,second,values)
            reference=outputs['grouped64']
            for name,(choice,best,second,values) in outputs.items():
                changed=choice!=reference[0]
                # Evaluate selected action against the high precision same PBS.
                call = net64.call_payoff if row['actor']==0 else net64.call_payoff.transpose(1,2)
                dd = d.double() if row['actor']==0 else d.double().T
                opp = valid_range(valid_range(b.double() if row['actor']==0 else a.double()))
                mass=opp@dd.T
                selected = torch.empty_like(best,dtype=torch.float64)
                for claim in choice.unique().tolist():
                    value=opp@call[claim].T/mass.clamp_min(1e-30)
                    value*=torch.where(last[:,None]==claim,1.,-1.)
                    selected=torch.where(choice==claim,value,selected)
                loss=reference[1]-selected
                differences=[(v-r).abs() for v,r in zip(values,reference[3])]
                weighted_differences=[]
                for seat,diff in enumerate(differences):
                    own_raw=a if seat==0 else b
                    weighted_differences.append(float((own_raw*diff).sum()/(a*(b@d.T)).sum().clamp_min(1e-30)))
                result=dict(root=index,last=row['last'],mode=mode,method=name,
                    changed_fraction=float(changed.float().mean()),changed_reach=float((changed*weights).sum()),
                    selected_loss_max=float(loss[changed].max()) if bool(changed.any()) else 0.,
                    selected_loss_weighted=float((loss*weights).sum()),
                    max_cf_difference=[float(z.max()) for z in differences],
                    weighted_value_difference=weighted_differences,
                    near_tie_reach=float(((reference[1]-reference[2]<1e-6)*weights).sum()))
                results.append(result);atomic_json(OUT/'results.json',results);event(kind='compared',**result)
        del tree,rx,ry;gc.collect();torch.cuda.empty_cache()
    event(kind='complete',comparisons=len(results))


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
