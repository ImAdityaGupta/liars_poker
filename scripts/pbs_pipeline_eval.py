"""Speed and fixed-opponent gates for frozen offline-fit candidates."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_pipeline_runtime import ResearchSearch,ResearchRefreshEngine,load_research_model
from scripts.pbs_leaf_refresh import RefreshSearch,RefreshEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_budget_precision import summarize_pools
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
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(91109)
        d,t,c=game55('cuda');results=[]
        for name in a.arms.split(','):
            if name=='baseline':
                state=torch.load('artifacts/pbs55_fresh_data_20261108/round0043.pt',map_location='cpu',weights_only=False)
                net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(state['model'])
                engineclass,searchclass=RefreshEngine,RefreshSearch
            elif name in ('warm_3e5','warm_3e4','warm_mse'):
                state=torch.load(Path(a.fits)/f'model_{name}.pt',map_location='cpu',weights_only=False)
                net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(state['model'])
                engineclass,searchclass=RefreshEngine,RefreshSearch
            else:
                net,state=load_research_model(Path(a.fits)/f'model_{name}.pt',d,t,c)
                engineclass,searchclass=ResearchRefreshEngine,ResearchSearch
            if a.mode=='benchmark':
                for last,batch in ((-1,1),(8,8),(30,16),(52,32)):
                    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    tree=SharedMassTree(d,t,last,0,depth=2)
                    engine=engineclass(tree,net,batch,refresh=4)
                    x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True)
                    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                    engine.run(x,y,32);torch.cuda.synchronize();begin=time.perf_counter()
                    engine.run(x,y,256);torch.cuda.synchronize()
                    r=dict(arm=name,last=last,batch=batch,seconds=time.perf_counter()-begin,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    results.append(r);atomic_json(out/'benchmark.json',results);log(kind='benchmark',**r)
                    del engine,tree;gc.collect();torch.cuda.empty_cache()
            else:
                # Reuse already scored FINAL reference streams, never training feedback.
                reference=Path('artifacts/pbs55_fresh_data_20261108/eval_r0043_final')
                files=sorted(reference.glob('pool_*.json'))[:a.pools]
                assert len(files)==a.pools
                cfg=json.loads(Path('artifacts/pbs55_leaf_refresh_round49_20261107/config.json').read_text())
                coefficients=cfg['coefficients'];search=searchclass(d,t,net,refresh=4,batches=(8,8,8))
                opponent=Opponent55();pools=[];baseline=[]
                for i,file in enumerate(files):
                    base=json.loads(file.read_text());baseline.append(base);path=out/f'{name}_pool{i:03d}.json'
                    if path.exists():r=json.loads(path.read_text())
                    else:
                        r=evaluate_claim_order(search,opponent,128,log,updates=a.updates,seed=base['seed'],coefficients=coefficients)
                        r['arm']=name;atomic_json(path,r)
                    assert r['seed']==base['seed'];pools.append(r);search.clear()
                    # Different dictionary keys label arms; actual search budget is saved explicitly.
                    summary=summarize_pools({1:baseline,2:pools},coefficients)
                    summary.update(arm=name,updates=a.updates,baseline_updates=4096,
                        note='Paired frozen-hybrid matches, not exploitability. Baseline is completed fresh round43.')
                    atomic_json(out/f'{name}_summary.json',summary);log(kind='evaluation_progress',arm=name,result=summary)
                results.append(summary);atomic_json(out/'evaluations.json',results)
                del search,opponent
            del net,state;gc.collect();torch.cuda.empty_cache()
        log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',default='artifacts/pbs55_pipeline_20261109')
    p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/speed');p.add_argument('--arms',default='baseline,cold_call,cold_all_smooth')
    p.add_argument('--mode',choices=('benchmark','evaluate'),default='benchmark');p.add_argument('--pools',type=int,default=2)
    p.add_argument('--updates',type=int,default=4096);main(p.parse_args())
