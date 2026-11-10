"""GPU graph correctness and bounded throughput check for neural block learning."""
import os,time,json,sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_value_v2 import load_value_model


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(701)
    d,t,c=game18('cuda');net=load_value_model('artifacts/pbs18_20261103/capacity_rich/model.pt',d,t,c)
    tree=Tree(d,t,1,0,depth=2)
    x=torch.rand(7,10,device='cuda');x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    kw=dict(updates=16,model=net,compute_values=True,evaluate_result=False,
            return_iterate_values=True,sample_iterations=torch.arange(1,8,device='cuda'))
    eager=tree.solve(x,y,graph=False,**kw);graph=tree.solve(x,y,graph=True,**kw)
    errors={key:float((eager[key]-graph[key]).abs().max()) for key in ('policy','sampled_policy')}
    errors['values']=max(float((u-v).abs().max()) for u,v in zip(eager['values'],graph['values']))
    assert max(errors.values())<1e-5,errors
    print(json.dumps(dict(kind='graph_correctness',errors=errors)),flush=True)
    del eager,graph
    scores=[]
    for batch in (128,512,2048):
        x=torch.rand(batch,10,device='cuda');x/=x.sum(1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        result=tree.solve(x,y,updates=256,model=net,compute_values=True,evaluate_result=False,
            return_iterate_values=True,sample_iterations=torch.full((batch,),128,device='cuda'))
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        score=dict(batch=batch,nodes=tree.n,updates=256,seconds=seconds,roots_per_second=batch/seconds,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        scores.append(score);print(json.dumps(score),flush=True);del result
    Path('artifacts/pbs18_20261104/batch_check.json').write_text(json.dumps(dict(errors=errors,timings=scores),indent=2))


if __name__=='__main__':main()
