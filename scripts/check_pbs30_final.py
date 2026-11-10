"""Final optimization equivalence and persistent optimizer resume checks."""
import sys,json,time,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Engine,Search
from scripts.pbs18_core import Tree,normalize

@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(192)
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    d,t,c=game30('cuda');net=new_model(d,t,c)
    torch.nn.init.normal_(net.trunk[-1].weight,std=.005)
    x=normalize(torch.rand(8,35,device='cuda'));y=normalize(torch.rand_like(x));draw=torch.arange(1,9,device='cuda')*8
    tree=Tree(d,t,8,0,depth=2)
    base=tree.solve(x,y,updates=64,model=net,graph=True,compute_values=True,evaluate_result=False,return_iterate_values=True,sample_iterations=draw)
    engine=Engine(tree,net,8,True,True);got=engine.run(x,y,64,draw)
    for s in (0,1):torch.testing.assert_close(got['values'][s],base['values'][s],atol=3e-6,rtol=3e-5)
    policy_difference=float((got['sampled_policy']-base['sampled_policy']).abs().max())
    torch.testing.assert_close(got['sampled_policy'],base['sampled_policy'],atol=2e-5,rtol=3e-5)
    print(json.dumps(dict(kind='gpu_reuse_error',policy_max=policy_difference,
        value_max=max(float((got['values'][s]-base['values'][s]).abs().max()) for s in (0,1)))),flush=True)
    del engine;torch.cuda.empty_cache()
    torch.use_deterministic_algorithms(False)
    cfg=json.loads(Path('artifacts/pbs30_20261104/tuning.json').read_text())['selected']
    net.chunk=cfg.get('inference_chunk',8192);torch.set_float32_matmul_precision(cfg['precision'])
    search=Search(d,t,net,leaf_budget=cfg['leaf_budget']);b=search.batch(8,0)
    x=normalize(torch.rand(b,35,device='cuda'));y=normalize(torch.rand_like(x));draw=torch.full((b,),32,device='cuda')
    search.solve(8,0,x,y,32,draw);torch.cuda.synchronize();start=time.perf_counter()
    search.solve(8,0,x,y,32,draw);torch.cuda.synchronize();elapsed=time.perf_counter()-start
    result=dict(kind='backup_reuse_verified',batch=b,seconds=elapsed,roots_per_second=b/elapsed,
                speedup_vs_small_strict= b/elapsed/125.5686927423466)
    Path('artifacts/pbs30_20261104/final_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    x=x[:1].expand(128,-1);y=y[:1].expand(128,-1);draw=torch.arange(128,device='cuda')%64+1
    timings=[];policies=[]
    for dedup in (False,True):
        torch.cuda.synchronize();start=time.perf_counter();r=search.solve(8,0,x,y,64,draw,dedup=dedup)
        torch.cuda.synchronize();timings.append(time.perf_counter()-start);policies.append(r['sampled_policy'])
    error=float((policies[0]-policies[1]).abs().max())
    assert error<.005,error
    result.update(duplicate_belief_seconds=timings,duplicate_speedup=timings[0]/timings[1],duplicate_policy_max_error=error)
    Path('artifacts/pbs30_20261104/final_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

main()
