"""Production-size correctness, depth cost and high-side batch checks."""
import os,sys,time,json,gc,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatEngine,AvgEngine
from scripts.pbs_adaptive_seat import DeepEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(8111002)
    d,t,c=game55('cuda');net=SeatValue(d,t,c).cuda().eval();rows=[]
    def record(**kw):
        rows.append(kw);atomic_json(out/'results.json',dict(rows=rows));print(json.dumps(kw),flush=True)
    with torch.no_grad():
        for method,cls in [('current',SeatEngine),('average',AvgEngine)]:
            if a.method not in ('both',method):continue
            for last,batches in [(8,[8,32,64,128,256]),(30,[16,64,128,256,512]),(52,[64,256,512,1024])]:
                for batch in batches:
                    engine=None
                    try:
                        tree=SharedMassTree(d,t,last,0,depth=2)
                        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                        engine=cls(tree,net,batch,values=True,refresh=4)
                        x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=x.flip(1)
                        engine.run(x,y,8);torch.cuda.synchronize();start=time.perf_counter()
                        r=engine.run(x,y,32);torch.cuda.synchronize();elapsed=time.perf_counter()-start
                        assert all(bool(torch.isfinite(v).all()) and float(v.abs().max())<1.001 for v in r['values'])
                        record(method=method,last=last,batch=batch,seconds=elapsed,ms_root_update=1000*elapsed/batch/32,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                        del r
                    except torch.cuda.OutOfMemoryError:
                        record(method=method,last=last,batch=batch,oom=True);break
                    finally:
                        del engine;gc.collect();torch.cuda.empty_cache()
        if a.deep:
            for last,depth,batch,count in [(-1,4,1,4),(52,4,1,16),(61,6,4,32)]:
                tree=SharedMassTree(d,t,last,0,depth=depth,shared_calls=True)
                torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                engine=DeepEngine(tree,net,batch,True,refresh=4)
                x=d.new_full((batch,len(d)),1/len(d));r=engine.run(x,x,count,log=lambda **v:print(json.dumps(v),flush=True))
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                record(method='deep',last=last,depth=depth,batch=batch,updates=count,seconds=seconds,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                del r,engine,tree;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'complete.json',dict(passed=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--method',choices=['current','average','both'],default='both');p.add_argument('--deep',action='store_true');main(p.parse_args())
