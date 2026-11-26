"""Finite GPU benchmark of exact restricted attacks; no search/training jobs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import torch
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_cached_opening_attack import CachedOpeningAttack
FIVE=ROOT/'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124'
OUT=FIVE/'opening_attacker'


def log(**row):
    row.update(utc=utc());atomic(OUT/'status.json',row)
    print(json.dumps(row),flush=True)


def load(folder, full=False):
    log(stage='loading_metadata',plan=folder.name)
    record=json.loads((folder/'complete.json').read_text())
    meta=folder/'metadata.pt'
    assert hashlib.sha256(meta.read_bytes()).hexdigest()==record['metadata_sha256']
    from scripts.pbs_sog_committed import CommittedPlan
    plan=CommittedPlan.__new__(CommittedPlan)
    plan.__dict__.update(torch.load(meta,map_location='cpu',weights_only=False))
    names=('p','own','bounds') if full else ('p',)
    for name in names:setattr(plan,name,[])
    for name,seat in [(name,seat) for name in names for seat in (0,1)]:
        key=f'{name}{seat}';spec=record['arrays'][key]
        if int(np.prod(spec['shape']))==0:
            getattr(plan,name).append(torch.empty(spec['shape'],dtype=torch.from_numpy(np.empty(0,dtype=spec['dtype'])).dtype))
            continue
        # Let native zstd write directly to a file. Python pipe consumption was
        # unexpectedly CPU-bound on this host; mmap also avoids duplicating RAM.
        raw=OUT/f'{folder.name}_{key}.raw'
        started=time.perf_counter();log(stage='decompressing',array=key)
        if not raw.exists():
            tmp=raw.with_suffix('.tmp')
            with tmp.open('wb') as f:subprocess.run(['zstd','-q','-dc',str(folder/f'{key}.zst')],stdout=f,check=True)
            tmp.replace(raw)
        assert raw.stat().st_size==int(np.prod(spec['shape']))*np.dtype(spec['dtype']).itemsize
        arr=np.memmap(raw,mode='c',dtype=spec['dtype'],shape=tuple(spec['shape']))
        assert hashlib.sha256(memoryview(arr.reshape(-1)).cast('B')).hexdigest()==spec['sha256']
        getattr(plan,name).append(torch.from_numpy(arr))
        log(stage='array_loaded',array=key,seconds=time.perf_counter()-started)
    return plan


def main(a):
    from scripts.benchmark_pbs_block_d1 import setup
    d,t,_=setup();results=[]
    for name in a.plans:
        started=time.perf_counter();plan=load(FIVE/'openings'/name)
        log(stage='loaded',plan=name,seconds=time.perf_counter()-started)
        for seat in (0,1):
            # Reuse topology/reach for all contractions in one pass; sweep memory chunks.
            prep=time.perf_counter();engine=CachedOpeningAttack(plan,d,t,seat,chunk=16384)
            engine.sync();construction=time.perf_counter()-prep
            for chunk in a.chunks:
                engine.chunk=chunk;torch.cuda.reset_peak_memory_stats()
                r=engine.solve(log=lambda **r:log(stage='backward',plan=name,defender=seat,chunk=chunk,**r))
                r.update(plan=name,construction_seconds=construction,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                results.append(r);atomic(OUT/'benchmark.json',results);log(stage='result',**r)
            # Store only the first attacker choice(s), for a later actual-D1-tail test.
            ids=[i for h,i in plan.index.items() if h.bit_count()==1-seat]
            atomic(OUT/f'{name}_p{seat+1}_prefix.json',dict(defender=seat,
                histories=[str(engine.masks[i]) for i in ids],actions=engine.actions[ids].tolist(),
                restricted_result=r,leaf='CALL; raises into unknown defender decisions forbidden'))
            active=torch.where((plan.actors!=seat)&(plan.degrees>0))[0]
            torch.save(dict(defender=seat,histories=[engine.masks[i] for i in active.tolist()],
                actions=engine.actions[active],result=r),OUT/f'{name}_p{seat+1}_restricted.pt')
            del engine;gc.collect();torch.cuda.empty_cache()
            if a.verify_double:
                engine=CachedOpeningAttack(plan,d,t,seat,chunk=65536,dtype=torch.float64)
                check=engine.solve();delta=abs(check['attacker_win']-r['attacker_win'])
                assert delta<3e-7,(r,check)
                atomic(OUT/f'{name}_p{seat+1}_double_check.json',dict(result=check,absolute_difference=delta))
                log(stage='double_check',plan=name,**check,difference=delta)
                del engine;gc.collect();torch.cuda.empty_cache()
        del plan;gc.collect()
    log(stage='complete',results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plans',nargs='+',default=['opening4ply_plus1m'])
    p.add_argument('--verify-double',action='store_true')
    p.add_argument('--chunks',nargs='+',type=int,default=[1024,4096,16384,65536]);main(p.parse_args())
