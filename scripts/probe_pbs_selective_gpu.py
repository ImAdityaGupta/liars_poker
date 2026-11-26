"""Finite real-game forest parity, batch sweep, guide and history checks."""
import os,sys,time,json,argparse,gc,fcntl
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_selective_search import SelectiveSearch,ForestTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_broad_collection import advance
from scripts.run_pbs30 import atomic_json

@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.manual_seed(137);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    d,t,c=game55('cuda');net=make_model(d,t,c,dict(kind='augmented_density',baseline='call')).eval()
    net.trunk[-1].weight.normal_(0,.01)
    search=SelectiveSearch(d,t,net,proposal_path=a.opponent,refresh=4,deep_updates=32,chunk=16384)
    rows=[]
    for last in (20,40,55,65):
        if a.high and last==20:continue
        for batch in ((128,256,512) if a.high else (1,8,16,32,64)):
            if last==65 and batch!=8:continue
            if last==20 and batch>256:continue
            histories=[(1<<i%8)|(1<<last) for i in range(batch)]
            x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
            search.set_histories(histories);torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
            got=search.solve(last,0,x,y,32,draws=torch.full((batch,),17,device=d.device,dtype=torch.long))
            torch.cuda.synchronize();sec=time.perf_counter()-tick;tree=got['forest']
            assert torch.isfinite(got['sampled_policy']).all() and all(torch.isfinite(v).all() for v in got['values'])
            check=None
            if batch==1:
                reference=BroadAvgEngine(tree,net,1,refresh=4,graph=False,chunk=16384).run(x[None],y[None],32,draws=torch.tensor([[17]],device=d.device))
                error=float((reference['sampled_policy']-got['sampled_policy']).abs().max())
                assert error<1e-6,error
                check=dict(eager_graph_max_error=error)
                del reference
            child=advance(tree,got['sampled_policy'],x,y,got['belief_policy'])
            for lo,hi,latest in zip(child['history_lo'],child['history_hi'],child['last']):
                assert (int(lo)|(int(hi)<<62)).bit_length()-1==int(latest)
            tick=time.perf_counter()
            search.deep_engine.run(x[None],y[None],32,draws=torch.full((1,batch),17,device=d.device,dtype=torch.long))
            torch.cuda.synchronize();steady=time.perf_counter()-tick
            row=dict(last=last,batch=batch,seconds32=sec,steady_seconds32=steady,roots_per_second32=batch/steady,
                peak_gib=torch.cuda.max_memory_allocated()/2**30,check=check,**search.last_timing)
            rows.append(row);atomic_json(out/'results.json',rows);print(json.dumps(row),flush=True)
            del got,tree,child;search.forest=None;search.clear();gc.collect();torch.cuda.empty_cache()
            if row['peak_gib']>20:break
    atomic_json(out/'complete.json',dict(passed=True,rows=len(rows)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_depth_B_validation_20261111');p.add_argument('--opponent',required=True);p.add_argument('--high',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        import traceback
        atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
