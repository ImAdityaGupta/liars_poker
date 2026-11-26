"""Production sampling parity and deliberately larger batching probes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_call_depth import CallTree,CallDepthEngine
from scripts.run_pbs30 import atomic_json

def main():
    out=Path('artifacts/pbs_call_depth_probe_20261115');out.mkdir(exist_ok=True,parents=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(151102)
    torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');root=d.new_full((1,len(d)),1/len(d));rows=[]
    with torch.no_grad():
        tree=CallTree(d,t,44,0,4);x=torch.rand(4,len(d),device=d.device);y=torch.rand_like(x)
        x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True);draws=torch.tensor([1,11,45,128],device=d.device)
        ref=CallDepthEngine(tree,4,graph=False);expected=ref.run(x,y,128,draws)
        test=CallDepthEngine(tree,4,graph=True);actual=test.run(x,y,128,draws)
        parity={k:float((actual[k]-expected[k]).abs().max()) for k in expected}
        print(json.dumps(dict(kind='stream_graph_parity',errors=parity)),flush=True)
        for k in expected:torch.testing.assert_close(actual[k],expected[k],atol=1e-5,rtol=1e-5)
        del tree,ref,test,expected,actual;gc.collect();torch.cuda.empty_cache()
        for last,batch in [(44,64),(56,256),(64,256),(64,512),(64,1024)]:
            tree=CallTree(d,t,last,0,4);engine=CallDepthEngine(tree,batch,graph=True)
            x=root.expand(batch,-1).clone();torch.cuda.reset_peak_memory_stats()
            engine.prepare(x,x);torch.cuda.synchronize();start=time.perf_counter()
            if last<0:
                # Observe every iterate, like a large evaluation pool would.
                r=engine.run(x,x,64,draws=torch.arange(1,65,device=d.device),observer=lambda it,p,b:None)
                count=64
            else:
                r=engine.run(x,x,32,draws=torch.full((batch,),32,device=d.device));count=32
            torch.cuda.synchronize();secs=time.perf_counter()-start
            row=dict(last=last,batch=batch,update_seconds=secs/count,pbs_updates_per_second=batch*count/secs,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30,observes_every_iterate=last<0)
            rows.append(row);print(json.dumps(row),flush=True)
            atomic_json(out/'stream_results.json',dict(parity=parity,benchmarks=rows))
            del engine,tree,x,r;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
