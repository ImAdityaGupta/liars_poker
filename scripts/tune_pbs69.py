"""Bounded GPU tuning, reference parity, and end-to-end gates for PBS69."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs69_runtime import game69,new_model,EvaluationSearch,Opponent69
from scripts.pbs30_training import collect,fit
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json
OUT=Path('artifacts/pbs69_20261105');OUT.mkdir(exist_ok=True)

def main():
    import fcntl
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(9711)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game69('cuda');net=new_model(d,t,c)
        # Nonzero outputs ensure the sweep exercises changing beliefs.
        torch.nn.init.normal_(net.trunk[-1].weight,std=.005)
        progress=OUT/'tuning_progress.json'
        prior=json.loads(progress.read_text()) if progress.exists() else {}
        rows=prior.get('results',[])
        for chunk in (16384,65536):
            for batch in (8,16,32,64,128,256):
                if prior.get('stage')=='waiting_for_verified_opponents':continue
                if any(r['batch']==batch and r['inference_chunk']==chunk for r in rows):continue
                search=None
                try:
                    net.chunk=chunk;search=EvaluationSearch(d,t,net,canonical_batch=batch)
                    timings=[]
                    for last in (0,32,56):
                        x=torch.rand(batch,126,device='cuda');x/=x.sum(1,keepdim=True)
                        y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                        search.solve(last,0,x,y,4)
                        torch.cuda.synchronize();start=time.perf_counter()
                        result=search.solve(last,0,x,y,32)
                        torch.cuda.synchronize()
                        assert all(bool(torch.isfinite(v).all()) for v in result['values'])
                        timings.append(time.perf_counter()-start)
                        search.clear()
                    r=dict(batch=batch,inference_chunk=chunk,seconds=timings,
                           seconds_per_root_update=sum(timings)/batch/32)
                    rows.append(r);print(json.dumps(r),flush=True)
                    atomic_json(OUT/'tuning_progress.json',dict(stage='sweeping',results=rows))
                except torch.OutOfMemoryError:
                    print(json.dumps(dict(batch=batch,inference_chunk=chunk,oom=True)),flush=True)
                    break
                finally:
                    if search:search.clear()
                    del search;gc.collect();torch.cuda.empty_cache()
        fastest=min(r['seconds_per_root_update'] for r in rows)
        # Near-ties favor smaller batches: actual history groups often contain
        # fewer rows than a full benchmark batch and padding still costs FLOPs.
        selected=min((r for r in rows if r['seconds_per_root_update']<=fastest*1.05),
                     key=lambda r:(r['batch'],r['seconds_per_root_update']))
        atomic_json(OUT/'tuning_progress.json',dict(stage='waiting_for_verified_opponents',selected=selected,results=rows))
        until=time.time()+1800
        while not (OUT/'opponents_verified.json').exists():
            if time.time()>until:raise RuntimeError('Reference policy transfer has not completed')
            time.sleep(10)
        net=new_model(d,t,c);net.chunk=selected['inference_chunk']
        search=EvaluationSearch(d,t,net,canonical_batch=selected['batch'])
        checks={}
        # Prefix lookups and neural paths, including bits above63.
        for name in ('B','J','best'):
            opponent=Opponent69(name)
            error=0.
            for depth in (0,1,2,3,4,5):
                histories=[sum(1<<int(z) for z in np.random.default_rng(100+depth+i).choice(69,depth,replace=False)) for i in range(8)]
                if depth==1:histories[-1]=1<<68
                p=opponent.tensor_probabilities(histories,depth%2)
                torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]),atol=2e-5,rtol=0)
                assert bool(torch.isfinite(p).all()) and bool((p>=0).all())
                for i,hid in enumerate(histories):
                    if hid:assert float(p[i,:,1:hid.bit_length()+1].abs().max())<1e-6
                    else:assert float(p[i,:,0].abs().max())==0
                if name!='best' or depth>=4:
                    enc=np.concatenate([opponent.policy.encoder.encode_hands(opponent.hands,tuple(j for j in range(69) if h>>j&1)) for h in histories])
                    logits=opponent.models[depth%2](torch.as_tensor(enc,device='cuda')).reshape(8,126,70)
                    for i,hid in enumerate(histories):
                        cols=([0] if hid else [])+list(range(hid.bit_length()+1,70))
                        ref=torch.zeros_like(logits[i]);ref[:,cols]=torch.softmax(logits[i,:,cols],1)
                        error=max(error,float((p[i]-ref).abs().max()))
                        torch.testing.assert_close(p[i],ref,atol=2e-6,rtol=1e-5)
            # A bounded live match checks history encoding and all hand weights.
            match=evaluate_ranges(search,32,1,8,600,lambda **kw:None,batch=8,
                                  opponent=name,fixed_opponent=opponent)
            assert match['complete']
            checks[name]=dict(max_probability_error=error,smoke=match)
            print(json.dumps(dict(opponent=name,passed=True)),flush=True)
            del opponent;search.clear();gc.collect();torch.cuda.empty_cache()
        start=time.perf_counter()
        data,collection=collect(search,128,128,lambda **kw:print(json.dumps(kw),flush=True))
        search.clear();opt=torch.optim.Adam(net.parameters(),lr=.00015)
        fitted=fit(net,opt,[data],8,128,.00015,lambda **kw:None)
        seconds=time.perf_counter()-start
        # Aim for12 minutes/round; extrapolation is revised after real rounds.
        estimate=collection['seconds']*4/128
        episodes=max(128,min(4096,128*max(1,int(720/max(estimate,1e-9)/128))))
        record=dict(selected=selected,results=rows,checks=checks,collection=collection,
                    fit=fitted,smoke_seconds=seconds,episodes=episodes,passed=True)
        atomic_json(OUT/'tuning.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':main()
