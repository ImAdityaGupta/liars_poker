"""Finite GPU correctness and batching probe for deeper fixed-CALL search."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_call_depth import CallTree,CallDepthEngine
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(151101)
    d,t,c=game55('cuda');root=d.new_full((1,len(d)),1/len(d));results={'gates':[],'benchmarks':[]}
    with torch.no_grad():
        # Existing specialized depth-two solver vs new collapsed tree, both actors.
        for actor in (0,1):
            tree=CallTree(d,t,55,actor,2);old=SharedMassTree(d,t,55,actor,depth=2,shared_calls=True)
            x=torch.rand(2,len(d),device=d.device);y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
            x[0].zero_();x[0,17]=1;y[1].zero_();y[1,26]=1
            fast=SimpleLeafEngine(old,HalfCallValue(d,t,c).eval(),2,mode='call',graph=True)
            fast.run(x,y,128);p=fast.pack(*fast.averages[0]);v0=old.backup(p,old.reaches(p,x,y),leaf_values=old.leaves(old.reaches(p,x,y),HalfCallValue(d,t,c))) if False else None
            engine=CallDepthEngine(tree,2,graph=True);r=engine.run(x,y,128,values=True)
            fast.correcting=False;_,_,expected=fast.backup()
            expected=tuple(z/m for z,m in zip(expected,fast.root_mass))
            err=max(float((r['values'][s]-expected[s]).abs().max()) for s in (0,1))
            # Different packed reduction orders may change ties; compare payoffs and local gap.
            assert err<.005 and float(r['gap_percent'].min())>-1e-3,(actor,err,r['gap_percent'])
            results['gates'].append(dict(actor=actor,value_error=err,local_gap_percent=r['gap_percent'].tolist()))
            del tree,old,fast,engine,r,p;gc.collect();torch.cuda.empty_cache()
        log(kind='gpu_gates_passed',gates=results['gates'])
        for last in (-1,12,28,44,56,64):
            tick=time.perf_counter();tree=CallTree(d,t,last,0,4);build=time.perf_counter()-tick
            best=0.;drops=0
            for batch in ((1,) if last<0 else (1,2,4,8,16,32,64,128)):
                if tree.e*len(d)*4*batch*18>23*2**30:break
                x=root.expand(batch,-1).clone();y=x.clone();engine=None
                torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                try:
                    engine=CallDepthEngine(tree,batch,graph=True)
                    engine.prepare(x,y);torch.cuda.synchronize();setup=time.perf_counter()-tick
                    tick=time.perf_counter();r=engine.run(x,y,16,draws=torch.full((batch,),16,device=d.device),values=False)
                    torch.cuda.synchronize();seconds=time.perf_counter()-tick
                    rate=batch*16/seconds
                    row=dict(last=last,batch=batch,nodes=tree.n,edges=tree.e,tree_seconds=build,setup_seconds=setup,
                        update_seconds=seconds/16,pbs_updates_per_second=rate,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    results['benchmarks'].append(row);log(kind='benchmark',**row)
                    atomic_json(out/'results.json',results)
                    drops=drops+1 if rate<best*.9 else 0;best=max(best,rate)
                    del r
                except torch.OutOfMemoryError:
                    log(kind='batch_limit',last=last,batch=batch);break
                finally:
                    del engine,x,y;gc.collect();torch.cuda.empty_cache()
                if drops>=2:break
            del tree;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'results.json',results);log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:r=subprocess.Popen([sys.executable,'-u',__file__,*[z for z in sys.argv[1:] if z!='--detach']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=r.pid)));raise SystemExit
    try:main(a)
    except Exception:atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
