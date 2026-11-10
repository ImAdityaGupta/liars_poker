"""Correctness and throughput gate for PBS30, run on research GPU."""
import sys,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Engine,Search
from scripts.pbs18_core import Tree,normalize
from scripts.pbs18_value_v2 import FeatureValueNet

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);torch.manual_seed(714);d,t,c=game30(a.device)
    net=new_model(d,t,c);torch.nn.init.normal_(net.trunk[-1].weight,std=.005)
    reference=FeatureValueNet(d,t,c,width=512,rich=True).to(a.device);reference.load_state_dict(net.state_dict())
    x=normalize(torch.rand(4,35,device=a.device));y=normalize(torch.rand_like(x));last=torch.tensor([0,5,20,29],device=a.device)
    for actor in (0,1):
        for aa,bb in zip(net(last,x,y,actor),reference(last,x,y,actor)):torch.testing.assert_close(aa,bb)
    for l in (8,27,29):
        tree=Tree(d,t,l,0,depth=2);draw=torch.tensor([1,2,3,5],device=a.device)
        base=tree.solve(x,y,updates=5,model=net if len(tree.boundary) else None,graph=False,
                        sample_iterations=draw,compute_values=True,evaluate_result=False,return_iterate_values=True)
        engine=Engine(tree,net,4,True,a.device=='cuda');got=engine.run(x,y,5,draw)
        torch.testing.assert_close(got['sampled_policy'],base['sampled_policy'],atol=2e-5,rtol=2e-5)
        for aa,bb in zip(got['values'],base['values']):torch.testing.assert_close(aa,bb,atol=2e-5,rtol=2e-5)
        again=engine.run(y,x,5,draw)
        fresh=tree.solve(y,x,updates=5,model=net if len(tree.boundary) else None,graph=False,
                        sample_iterations=draw,compute_values=True,evaluate_result=False,return_iterate_values=True)
        torch.testing.assert_close(again['sampled_policy'],fresh['sampled_policy'],atol=2e-5,rtol=2e-5)
        del engine,base,got,again,fresh
    print(json.dumps(dict(kind='correctness_passed',deal_sum=float(d.sum()),hands=len(d),claims=t.shape[-1])),flush=True)
    if a.device!='cuda':return
    rows=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    # Same nonuniform early/middle root for every setting. Sweep high until memory guard.
    for precision in ('highest','high'):
        torch.set_float32_matmul_precision(precision)
        for leaf_budget in (2048,8192,32768,65536):
            search=Search(d,t,net,leaf_budget=leaf_budget);last=8;b=search.batch(last,0)
            xx=normalize(torch.rand(b,35,device=a.device));yy=normalize(torch.rand_like(xx));draw=torch.full((b,),32,device=a.device)
            try:
                torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
                first=search.solve(last,0,xx,yy,32,draw);torch.cuda.synchronize();cold=time.perf_counter()-started
                started=time.perf_counter();second=search.solve(last,0,xx,yy,32,draw);torch.cuda.synchronize();warm=time.perf_counter()-started
                row=dict(precision=precision,leaf_budget=leaf_budget,batch=b,cold_seconds=cold,warm_seconds=warm,
                         roots_per_second=b/warm,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                rows.append(row);print(json.dumps(row),flush=True)
            except torch.cuda.OutOfMemoryError:
                print(json.dumps(dict(kind='sweep_oom',precision=precision,leaf_budget=leaf_budget)),flush=True)
                search.clear();break
            del first,second,xx,yy,draw;search.clear();del search
    # Quantify TF32 error on exactly the same inputs and short solve.
    xx=normalize(torch.rand(8,35,device=a.device));yy=normalize(torch.rand_like(xx));draw=torch.full((8,),64,device=a.device)
    pair=[]
    for precision in ('highest','high'):
        torch.set_float32_matmul_precision(precision);search=Search(d,t,net,leaf_budget=2048)
        pair.append(search.solve(8,0,xx,yy,64,draw));search.clear()
    errors=dict(value_max=max(float((pair[0]['values'][s]-pair[1]['values'][s]).abs().max()) for s in (0,1)),
                strategy_max=float((pair[0]['sampled_policy']-pair[1]['sampled_policy']).abs().max()))
    eligible=[r for r in rows if r['precision']=='highest' or (errors['value_max']<.0005 and errors['strategy_max']<.005)]
    best=max(eligible,key=lambda r:r['roots_per_second'])
    result=dict(rows=rows,tf32_errors=errors,selected=best)
    (out/'tuning.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(kind='tuning_complete',**result)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--out',default='artifacts/pbs30_20261104')
    main(p.parse_args())
