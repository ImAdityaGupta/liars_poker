"""Bounded 5v5 GPU sweep, target parity and real frozen-opponent smoke."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from scripts.pbs55_runtime import game55,new_model,TrainingSearch,TargetEngine,Opponent55
from scripts.pbs30_runtime import Engine
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_claim_order_collection import collect
from scripts.pbs30_training import fit
from scripts.run_pbs30 import atomic_json
OUT=Path('artifacts/pbs55_20261105')

def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(5511);torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=new_model(d,t,c)
        torch.nn.init.normal_(net.trunk[-1].weight,std=.005)
        progress=OUT/'tuning_progress.json'
        prior=json.loads(progress.read_text()) if progress.exists() else {}
        results=prior.get('results',[])
        for chunk in (8192,16384,32768,65536):
            for batch in (8,16,32,64,128):
                existing=next((r for r in results if r['batch']==batch and r['inference_chunk']==chunk),None)
                if existing:
                    if existing.get('oom'):break
                    continue
                search=None
                try:
                    net.chunk=chunk;search=TrainingSearch(d,t,net,canonical_batch=batch)
                    times=[];torch.cuda.reset_peak_memory_stats()
                    for last in (0,32,56):
                        x=torch.rand(batch,246,device='cuda');x/=x.sum(1,keepdim=True)
                        y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                        search.solve(last,0,x,y,2)
                        torch.cuda.synchronize();start=time.perf_counter()
                        search.solve(last,0,x,y,8)
                        torch.cuda.synchronize();times.append(time.perf_counter()-start);search.clear()
                    r=dict(batch=batch,inference_chunk=chunk,seconds=times,
                        seconds_per_root_update=sum(times)/batch/8,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    results.append(r)
                except torch.OutOfMemoryError:
                    r=dict(batch=batch,inference_chunk=chunk,oom=True)
                    results.append(r)
                finally:
                    if search:search.clear()
                    del search;gc.collect();torch.cuda.empty_cache()
                print(json.dumps(r),flush=True);atomic_json(OUT/'tuning_progress.json',dict(stage='sweep',results=results))
                if r.get('oom'):break
        good=[r for r in results if not r.get('oom')]
        fastest=min(r['seconds_per_root_update'] for r in good)
        # Prefer lower padding cost among near ties; actual collection has small groups.
        chosen=min((r for r in good if r['seconds_per_root_update']<fastest*1.15),key=lambda r:(r['batch'],r['seconds_per_root_update']))
        net.chunk=chosen['inference_chunk'];batch=chosen['batch']
        atomic_json(OUT/'tuning_progress.json',dict(stage='512 update target parity',selected=chosen,results=results))
        search=TrainingSearch(d,t,net,canonical_batch=batch)
        tree=search.tree(32,0);x=torch.rand(batch,246,device='cuda');x/=x.sum(1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(1,keepdim=True);draws=torch.arange(batch,device='cuda')%512+1
        engine=Engine(tree,net,batch,True,True);torch.cuda.synchronize();start=time.perf_counter()
        ref=engine.run(x,y,512,draws);torch.cuda.synchronize();old_seconds=time.perf_counter()-start
        del engine;gc.collect();torch.cuda.empty_cache()
        engine=TargetEngine(tree,net,batch,True,True);torch.cuda.synchronize();start=time.perf_counter()
        got=engine.run(x,y,512,draws);torch.cuda.synchronize();new_seconds=time.perf_counter()-start
        for a,b in zip(ref['values'],got['values']):torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(ref['sampled_policy'],got['sampled_policy'],rtol=0,atol=0)
        del engine,ref,got,search;gc.collect();torch.cuda.empty_cache()
        parity=dict(passed=True,updates=512,old_seconds=old_seconds,new_seconds=new_seconds)
        print(json.dumps(dict(parity=parity)),flush=True)
        atomic_json(OUT/'tuning_progress.json',dict(stage='opponent validation',selected=chosen,parity=parity,results=results))
        from scripts.pbs55_runtime import REFERENCE
        if not (REFERENCE.parent/'TRANSFER_VERIFIED.json').exists():
            atomic_json(OUT/'tuning_progress.json',dict(stage='waiting for verified74k transfer',selected=chosen,parity=parity,results=results))
            print('GPU sweep complete; waiting for verified reference transfer.',flush=True)
            return
        opponent=Opponent55();error=0.
        for depth in range(7):
            histories=[sum(1<<int(v) for v in np.random.default_rng(depth*10+i).choice(69,depth,replace=False)) for i in range(3)]
            p=opponent.tensor_probabilities(histories,depth%2)
            torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]),rtol=0,atol=2e-6)
            for i,hid in enumerate(histories):
                history=tuple(j for j in range(69) if hid>>j&1)
                features=opponent.policy.encoder.encode_hands(opponent.hands,history)
                logits=opponent.models[depth%2](torch.as_tensor(features,device='cuda'))
                cols=([0] if hid else [])+list(range(hid.bit_length()+1,70))
                expected=torch.zeros_like(logits);expected[:,cols]=torch.softmax(logits[:,cols],1)
                error=max(error,float((p[i]-expected).abs().max()))
                torch.testing.assert_close(p[i],expected,rtol=1e-5,atol=2e-6)
        fast=DispatchSearch(d,t,net,canonical_batch=batch)
        smoke=evaluate_claim_order(fast,opponent,8,lambda **r:print(json.dumps(r),flush=True),updates=16,seed=5512)
        assert smoke['complete'];fast.clear();del fast,opponent;gc.collect();torch.cuda.empty_cache()
        net=new_model(d,t,c);net.chunk=chosen['inference_chunk']
        cached=OUT/'collection_tuning.json'
        if cached.exists():
            record=json.loads(cached.read_text())
            atomic_json(OUT/'tuning.json',dict(passed=True,selected=chosen,results=results,parity=parity,
                opponent_max_error=error,match_smoke=smoke,collection=record['collection'],
                baseline_collection=record['baseline'],collection_comparison=record['caveat'],
                fit=record['fit'],episodes=record['episodes']))
            print('All gates passed; reused completed collection benchmark.',flush=True)
            return
        from scripts.pbs30_training import collect as old_collect
        from scripts.pbs69_runtime import EvaluationSearch
        old_search=EvaluationSearch(d,t,net,canonical_batch=batch)
        torch.manual_seed(5554)
        _,baseline_col=old_collect(old_search,128,32,lambda **r:print(json.dumps(dict(benchmark='old_collection',**r)),flush=True))
        old_search.clear();del old_search;gc.collect();torch.cuda.empty_cache()
        search=TrainingSearch(d,t,net,canonical_batch=batch)
        torch.manual_seed(5554)
        data,col=collect(search,128,32,lambda **r:print(json.dumps(r),flush=True));search.clear()
        opt=torch.optim.Adam(net.parameters(),lr=.00015)
        fitted=fit(net,opt,[data],8,128,.00015,lambda **r:None)
        episodes=max(128,min(1024,128*max(1,int(900/max(col['seconds']*16,1)))))
        atomic_json(OUT/'tuning.json',dict(passed=True,selected=chosen,results=results,parity=parity,
            opponent_max_error=error,match_smoke=smoke,collection=col,baseline_collection=baseline_col,
            collection_comparison='Same seed and episodes; scheduler changes RNG assignment, so trajectories differ.',
            fit=fitted,episodes=episodes))
        print(json.dumps(dict(passed=True,selected=chosen,episodes=episodes)),flush=True)

if __name__=='__main__':main()
