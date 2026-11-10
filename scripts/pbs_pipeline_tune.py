"""Tune actual target solves and truncated private-iterate evaluation separately."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_pipeline_runtime import load_research_model,ResearchRefreshEngine,ResearchQueryEngine
from scripts.pbs55_query_learning import QueryCapture
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**kw):
        event=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True);torch.manual_seed(91109)
        d,t,c=game55('cuda');net,_=load_research_model(a.model,d,t,c)
        for actor in (0,1):
            tree=SharedMassTree(d,t,35,actor,depth=2);capture=QueryCapture(d.device,100+actor)
            base=ResearchRefreshEngine(tree,net,2,refresh=4)
            query=ResearchQueryEngine(tree,net,2,refresh=4,capture=capture)
            x=torch.rand(2,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
            rng=torch.cuda.get_rng_state();p=base.run(x,y,32,trace=True);q=query.run(x,y,32,trace=True)
            assert torch.equal(rng,torch.cuda.get_rng_state()) and capture.finish() is not None
            for name in ('trace','sampled_policy'):torch.testing.assert_close(p[name],q[name],rtol=0,atol=0)
            for av,bv in zip(p['values'],q['values']):torch.testing.assert_close(av,bv,rtol=0,atol=0)
            log(kind='gpu_capture_parity',actor=actor,passed=True)
            del base,query,p,q,tree;gc.collect();torch.cuda.empty_cache()
        rows=[];train_batches=[];eval_batches=[]
        for last,candidates in ((8,(8,16,32,64,128,256)),(30,(16,32,64,128,256,512)),(52,(32,64,128,256,512,1024))):
            for batch in candidates:
                engine=None
                try:
                    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    tree=SharedMassTree(d,t,last,0,depth=2);engine=ResearchRefreshEngine(tree,net,batch,refresh=4)
                    x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                    engine.run(x,y,16);torch.cuda.synchronize();begin=time.perf_counter();engine.run(x,y,128);torch.cuda.synchronize()
                    r=dict(kind='target_batch',last=last,batch=batch,seconds=time.perf_counter()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    r['ms_per_root_update']=r['seconds']*1000/batch/128;rows.append(r);log(**r)
                    if r['peak_gib']>22:break
                except torch.cuda.OutOfMemoryError:
                    log(kind='batch_oom',last=last,batch=batch);break
                finally:
                    del engine;gc.collect();torch.cuda.empty_cache()
            options=[r for r in rows if r['kind']=='target_batch' and r['last']==last and r['peak_gib']<25]
            best=min(r['ms_per_root_update'] for r in options)
            train_batches.append(min(r['batch'] for r in options if r['ms_per_root_update']<=1.05*best))
            # Evaluation has 128 independent PBSs with sorted linearly drawn stop times.
            torch.manual_seed(991109);xx=torch.rand(128,len(d),device=d.device);xx/=xx.sum(1,keepdim=True)
            yy=torch.rand_like(xx);yy/=yy.sum(1,keepdim=True)
            draws=torch.multinomial(torch.arange(1,513,device=d.device).float(),128,replacement=True).sort().values+1
            for batch in (4,8,16,32,64,128):
                tree=SharedMassTree(d,t,last,0,depth=2);engine=ResearchRefreshEngine(tree,net,batch,values=False,refresh=4)
                engine.run(xx[:batch],yy[:batch],32);torch.cuda.synchronize();begin=time.perf_counter()
                for start in range(0,128,batch):engine.run(xx[start:start+batch],yy[start:start+batch],512,draws[start:start+batch])
                torch.cuda.synchronize();r=dict(kind='evaluation_batch',last=last,batch=batch,seconds=time.perf_counter()-begin)
                rows.append(r);log(**r);del engine,tree;gc.collect();torch.cuda.empty_cache()
            options=[r for r in rows if r['kind']=='evaluation_batch' and r['last']==last];best=min(r['seconds'] for r in options)
            eval_batches.append(min(r['batch'] for r in options if r['seconds']<=1.05*best))
            atomic_json(out/'tuning.json',dict(training_batches=train_batches,evaluation_batches=eval_batches,rows=rows))
        log(kind='complete',training_batches=train_batches,evaluation_batches=eval_batches)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='artifacts/pbs55_pipeline_20261109/model_cold_all_residual.pt')
    p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/tuning');main(p.parse_args())
