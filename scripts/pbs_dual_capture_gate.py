"""CUDA correctness and overhead gate before promoting two-phase query capture."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_pipeline_runtime import ResearchRefreshEngine,ResearchQueryEngine,load_research_model
from scripts.pbs_halfstep_queries import BothPhaseCapture
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json

@torch.no_grad()
def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
        torch.manual_seed(911109);d,t,c=game55('cuda')
        net,_=load_research_model(a.model,d,t,c);results=[]
        for actor in (0,1):
            tree=SharedMassTree(d,t,30,actor,depth=2)
            cap=BothPhaseCapture(d.device,661+actor)
            base=ResearchRefreshEngine(tree,net,4,refresh=4)
            new=ResearchQueryEngine(tree,net,4,refresh=4,capture=cap)
            x=torch.rand(4,len(d),device=d.device);y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
            rng=torch.cuda.get_rng_state();a=base.run(x,y,128,trace=True);b=new.run(x,y,128,trace=True)
            assert torch.equal(rng,torch.cuda.get_rng_state())
            for k in ('trace','sampled_policy'):torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
            for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,rtol=0,atol=0)
            queries=cap.finish();assert set(queries['query_phase'].tolist())=={0,1}
            timing=[]
            for engine in (base,new):
                torch.cuda.synchronize();start=time.perf_counter();engine.run(x,y,1024);torch.cuda.synchronize();timing.append(time.perf_counter()-start)
            results.append(dict(actor=actor,policy_targets_rng_bitwise=True,queries=len(queries['last']),seconds=timing))
            del base,new,tree,a,b,cap;gc.collect();torch.cuda.empty_cache()
        atomic_json(out/'gate.json',dict(passed=True,results=results));print(json.dumps(results),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='artifacts/pbs55_pipeline_20261109/model_warm_all.pt')
    parser.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/halfsteps')
    main(parser.parse_args())
