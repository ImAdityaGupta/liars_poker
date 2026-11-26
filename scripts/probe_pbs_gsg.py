"""GPU-only validation/timing of the full opening GSG budget."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_gsg_search import GSGSearch
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_gsg_20261118')

def log(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def run(a):
    assert torch.cuda.is_available(),'No CPU fallback'
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');x=torch.ones(1,len(d),device='cuda')/len(d)
    search=GSGSearch(d,t,log=log,selection_updates=a.selection_updates,leaf_chunk=a.chunk,graph=not a.eager)
    if a.last>=0:
        src=torch.load('artifacts/pbs_recursive_matches_20261118/positions/CG46_confirmation_p1_00001.pt',map_location='cpu',weights_only=False)
        if src:
            p=min(src,key=lambda r:abs(r['last']-a.last));a.last=p['last'];x=p['x'].to('cuda');y=p['y'].to('cuda')
        else:y=x
    else:y=x
    log(kind='gsg_benchmark_start',last=a.last,selection_updates=a.selection_updates)
    start=time.perf_counter();e,cx,cy,m,z=search.prepare(a.last,0,x,y)
    atomic_json(OUT/'opening_topology.json' if a.last<0 else OUT/'later_topology.json',z)
    before=time.perf_counter();e.stream(cx,cy,a.updates,{},lambda *args:None,log=log)
    torch.cuda.synchronize();elapsed=time.perf_counter()-before
    result=dict(**z,final_probe_updates=a.updates,final_probe_seconds=elapsed,
        seconds_per_update=elapsed/a.updates,total_seconds=time.perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,free_gib=torch.cuda.mem_get_info()[0]/2**30)
    atomic_json(OUT/('opening_probe.json' if a.last<0 else 'later_probe.json'),result)
    log(kind='benchmark_complete',last=a.last,seconds_per_update=result['seconds_per_update'],
        edges=z['edges'],peak_gib=result['peak_gib'],free_gib=result['free_gib'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--last',type=int,default=-1);p.add_argument('--updates',type=int,default=8)
    p.add_argument('--selection-updates',type=int,default=32);p.add_argument('--chunk',type=int,default=1024)
    p.add_argument('--eager',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:run(a)
    except Exception:log(kind='failed',error=traceback.format_exc());raise
