"""Finite exact-opening integration and reuse of saved outcomes; no CFR solves."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys
import time
from types import SimpleNamespace
import torch
import numpy as np
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_exact_opening import FrozenOpeningRows,ExactOpening,residual_scores

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OLD=LAB/'large_opening_20261125'
OUT=LAB/'opening_precision_20261125'


def load_rows_only(folder):
    """Hash-verified playable rows; exact integration needs no gadget bounds."""
    from scripts.pbs_sog_committed import CommittedPlan
    saved=json.loads((folder/'complete.json').read_text())
    assert hashlib.sha256((folder/'metadata.pt').read_bytes()).hexdigest()==saved['metadata_sha256']
    plan=CommittedPlan.__new__(CommittedPlan)
    plan.__dict__.update(torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False))
    plan.p=[]
    for seat in (0,1):
        key=f'p{seat}';spec=saved['arrays'][key]
        array=np.empty(spec['shape'],dtype=spec['dtype'])
        view=memoryview(array.reshape(-1)).cast('B')
        with subprocess.Popen(['zstd','-q','-dc',str(folder/f'{key}.zst')],
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
            offset=0
            while offset<len(view):
                n=child.stdout.readinto(view[offset:offset+16*2**20])
                if not n:raise RuntimeError('Truncated frozen opening array')
                offset+=n
            assert not child.stdout.read(1) and child.wait()==0
        assert hashlib.sha256(view).hexdigest()==spec['sha256']
        plan.p.append(torch.from_numpy(array))
    return plan


def event(**data):
    row=dict(utc=utc(),**data)
    atomic(OUT/'status.json',row)
    print(json.dumps(row),flush=True)


def run(a):
    from scripts import run_pbs_c4_hybrid as loader
    from scripts.run_pbs_five_search import setup
    from scripts.pbs_sog_stable_d1 import StableActualD1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True)
    d,t,c,net=setup()
    folder=OLD/f'opening_{a.updates}'
    identity=json.loads((folder/'complete.json').read_text())['identity']
    loader.OUT=OUT
    event(stage='loading_saved_opening',updates=a.updates)
    began=time.perf_counter()
    plan=loader.native_plan(folder,identity)
    load_seconds=time.perf_counter()-began
    allresults=[]
    for seat in a.seats:
        rows=FrozenOpeningRows(plan,seat,d.device)
        for prefix in a.prefixes:
            event(stage='integrating',seat=seat,prefix=prefix,batch=a.batch)
            exact=ExactOpening(rows,d,t,seat,prefix,batch=a.batch)
            result=exact.integrate(log=lambda r:event(stage='integrating',seat=seat,prefix=prefix,**r),
                max_seconds=a.seconds)
            target=SimpleNamespace(seat=seat,search=SimpleNamespace(d=d,t=t),
                tensor_probabilities=lambda histories,actor:rows.rows(histories))
            legacy=StableActualD1(target)
            checked=0
            for h,reach,choice in exact.probes:
                got=legacy.tensor_probabilities([h],1-seat)[0].argmax(-1).cpu()
                assert torch.equal(got,choice),f'Batched D1 mismatch at {h}'
                rr=torch.from_numpy(legacy.attack.population.reaches[h])
                torch.testing.assert_close(rr/rr.sum(),reach/reach.sum(),atol=3e-14,rtol=3e-12)
                checked+=1
            path=OLD/f'eval_{a.updates}/n{prefix}'
            records=[json.loads(p.read_text()) for p in sorted((path/'records').glob(f'p{seat+1}_*.json'))]
            boundary={r.history for r in exact.frontier}
            outcomes=residual_scores(records,boundary)
            if outcomes:
                mean=result['win_contribution']+result['tail_mass']*st.mean(outcomes)
                half=1.96*result['tail_mass']*math.sqrt(st.variance(outcomes)/len(outcomes)) if len(outcomes)>1 else None
                hoeffding=result['tail_mass']*math.sqrt(math.log(40)/(2*len(outcomes)))
            else:
                mean=result['win_contribution'] if result['tail_mass']==0 else None
                half=0. if result['tail_mass']==0 else None
                hoeffding=None
            baseline=json.loads((path/'result.json').read_text())['scores'][f'P{seat+1}']
            row=dict(**result,updates=a.updates,seat=seat,prefix=prefix,batch=a.batch,
                load_seconds=load_seconds,legacy_d1_checks=checked,saved_games=len(records),tail_games=len(outcomes),
                reused_score=None if mean is None else 100*mean,
                reused_ci=None if half is None else [100*(mean-half),100*(mean+half)],
                conditional_hoeffding_half_pp=None if hoeffding is None else 100*hoeffding,
                old_score=baseline,events=exact.events)
            atomic(OUT/f'integrated_{a.updates}_p{seat+1}_n{prefix}.json',row)
            allresults.append(row)
            # Save an explicitly bounded amount of reusable frontier data.
            if len(exact.frontier)*len(d)*24 < 200*2**20:
                torch.save(dict(history=[r.history for r in exact.frontier],
                    mass=[r.mass for r in exact.frontier],
                    **{key:torch.stack([getattr(r,key).cpu() for r in exact.frontier]) if exact.frontier else torch.empty(0,len(d))
                       for key in ('x','y','defender_reach')}),OUT/f'frontier_{a.updates}_p{seat+1}_n{prefix}.pt')
            event(stage='panel_complete',**{k:v for k,v in row.items() if k!='events'})
            del exact,legacy,target
            gc.collect();torch.cuda.empty_cache()
        del rows
        gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'summary.json',dict(utc=utc(),results=allresults))
    event(stage='complete',panels=len(allresults))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--updates',type=int,default=8192)
    p.add_argument('--seats',nargs='+',type=int,default=[1,0])
    p.add_argument('--prefixes',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--seconds',type=float,default=240)
    p.add_argument('--launch',action='store_true')
    a=p.parse_args()
    if a.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'run.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_opening_precision',
                *[v for v in sys.argv[1:] if v!='--launch']],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=child.pid,utc=utc()))
        print(json.dumps(dict(pid=child.pid)))
    else:
        with torch.no_grad():run(a)
