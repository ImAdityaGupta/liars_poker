"""Bounded exact-arithmetic optimization probe; no change to production default."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_pipeline_runtime import ResearchRefreshEngine,load_research_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json

@torch.no_grad()
def main():
    import fcntl
    out=Path('artifacts/pbs55_pipeline_20261109/siblings');out.mkdir(exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(110911)
        d,t,c=game55('cuda');net,_=load_research_model('artifacts/pbs55_pipeline_20261109/model_warm_all.pt',d,t,c)
        rows=[]
        for last,batch in [(8,8),(30,16),(52,128)]:
            x=torch.rand(batch,len(d),device=d.device);y=torch.rand_like(x)
            x[:,::4]=0;y[:,1::5]=0;x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
            for actor in [0,1]:
                reference=None
                for layout in ['dense','siblings']:
                    tree=SharedMassTree(d,t,last,actor,depth=2)
                    engine=ResearchRefreshEngine(tree,net,batch,refresh=4,mass_layout=layout)
                    engine.run(x,y,32)
                    samples=[]
                    for repeat in range(3):
                        torch.cuda.synchronize();start=time.perf_counter();r=engine.run(x,y,256);torch.cuda.synchronize()
                        samples.append(time.perf_counter()-start)
                    values=torch.stack(r['values']);policy=r['sampled_policy']
                    row=dict(last=last,batch=batch,actor=actor,layout=layout,seconds=sorted(samples)[1])
                    if reference is None:reference=(values.clone(),policy.clone())
                    else:
                        row.update(value_max_change=float((values-reference[0]).abs().max()),
                            policy_mean_change=float((policy-reference[1]).abs().mean()))
                    rows.append(row);atomic_json(out/'results.json',rows);print(json.dumps(row),flush=True)
                    del engine,r,values,policy,tree;gc.collect();torch.cuda.empty_cache()
main()
