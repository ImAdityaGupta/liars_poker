"""Short real-checkpoint GPU gate before the recipe screen."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_recipe_screen import RecipeValue,RecipeSearch,QueryReservoir,label_queries,audit
from scripts.run_pbs30 import atomic_json
from scripts.pbs30_training import collect,fit

@torch.no_grad()
def main():
    import fcntl
    torch.set_num_threads(1);torch.manual_seed(99211)
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        d,t,c=game30('cuda')
        base=torch.load('artifacts/pbs30_20261104/main/checkpoint.pt',map_location='cpu',weights_only=False)
        original=new_model(d,t,c);original.chunk=65536;original.load_state_dict(base['model'])
        net=RecipeValue(d,t,c,chunk=65536).cuda().eval();net.load_state_dict(base['model'])
        old=EvaluationSearch(d,t,original,canonical_batch=64)
        new=RecipeSearch(d,t,net,canonical_batch=64)
        root=d.new_full((1,len(d)),1/len(d))
        a=old.solve(-1,0,root,root,512,values=True)
        b=new.solve(-1,0,root,root,512,values=True)
        error=float((a['sampled_policy']-b['sampled_policy']).abs().max())
        assert error==0
        for aa,bb in zip(a['values'],b['values']):torch.testing.assert_close(aa,bb,atol=0,rtol=0)
        old.clear();new.clear();del old,new,original
        results=[]
        raw=base['replay'][-1]
        ids=(raw['last']==8).nonzero().flatten()[:64]
        assert len(ids)>0
        x,y=raw['x'][ids].cuda(),raw['y'][ids].cuda()
        for bounded,eps in ((False,0.),(True,0.),(False,.0001)):
            net.bounded=bounded
            search=RecipeSearch(d,t,net,canonical_batch=64,epsilon=eps)
            search.solve(8,0,x,y,4)
            torch.cuda.synchronize();start=time.perf_counter()
            result=search.solve(8,0,x,y,128)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            assert all(bool(torch.isfinite(v).all()) for v in result['values'])
            if bounded:
                assert max(float(v.abs().max()) for v in result['values'])<=1.001
            if eps:
                assert bool((result['sampled_policy']>0).all())
            reservoir=QueryReservoir(capacity=16)
            reservoir(search.tree(8,0),result['sampled_policy'],x,y)
            query=label_queries(search,reservoir.take(16),updates=32)
            assert all(bool(torch.isfinite(query[f'v{s}']).all()) for s in (0,1))
            record=dict(bounded=bounded,epsilon=eps,roots=len(ids),seconds_128_updates=seconds,
                        query_labels=len(query['last']))
            print(json.dumps(record),flush=True);results.append(record)
            search.clear();del search
            torch.cuda.empty_cache()
        net.bounded=False
        search=RecipeSearch(d,t,net,canonical_batch=64,epsilon=.0001)
        sink=QueryReservoir(128)
        fresh,stats=collect(search,64,32,lambda **kw:None,query_sink=sink)
        search.clear()
        optimizer=torch.optim.Adam(net.parameters(),lr=.00015)
        with torch.enable_grad():
            fitted=fit(net,optimizer,[fresh],4,64,.00015,lambda **kw:None)
        result=dict(baseline_policy_error=error,timings=results,collection_rows=len(fresh['last']),
                    fitting_smoke=fitted,passed=True)
        atomic_json(Path('artifacts/pbs30_20261104/recipe_screen/gpu_smoke.json'),result)
        print(json.dumps(result),flush=True)

if __name__=='__main__':main()
