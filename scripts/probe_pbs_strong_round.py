"""Finite GPU timing for stronger-target runs; never launches a learner.

Uses saved trained beliefs/networks to avoid claiming cold CALL-heavy timings
represent mature training. Repeating rows is permitted for throughput only.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, fcntl, gc, hashlib, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_representation import make_model
from scripts.pbs_strong_search import StrongBroadSearch, StrongSelectiveSearch, scheduled_updates
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json


def sync(): torch.cuda.synchronize()
def release(): gc.collect(); torch.cuda.empty_cache()


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**kw):
        event={**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    assert (Path(a.source)/'PAUSE').exists()
    with Path('artifacts/pbs_dual_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.manual_seed(8111259)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        state=torch.load(Path(a.source)/'checkpoint.pt',map_location='cpu',weights_only=False)
        data=state['replay']['data'];d,t,c=game55('cuda')
        net=make_model(d,t,c,state['model_config'],state['model']).eval()
        op=Opponent55(path=a.opponent);op.tag='showdown_5v5_152000'
        # Check both output roles, masks and actual hybrid prefix loading.
        for actor,hs in ((0,[0,(1<<2)|(1<<11)]),(1,[1<<4,(1<<2)|(1<<9)|(1<<20)])):
            p=op.tensor_probabilities(hs,actor)
            torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]),atol=2e-6,rtol=2e-6)
            assert bool(torch.isfinite(p).all())
        def search(n,capture=None):
            cls=StrongSelectiveSearch if a.arm=='B' else StrongBroadSearch
            extra=dict(proposal_path=a.opponent) if a.arm=='B' else {}
            obj=cls(d,t,net,refresh=4,capture=capture,batches=(n,n,n),adaptive=False,
                    deep_batches={3:n,4:n},chunk=16384,**extra)
            if a.arm=='B':obj.batch=lambda last,actor:1 if last<0 else n
            return obj
        files={str(p.relative_to(a.opponent)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path(a.opponent).rglob('*')) if p.is_file()}
        manifest=dict(arm=a.arm,round=state['active']['round'],source=a.source,opponent=a.opponent,
                      opponent_tag=op.tag,opponent_hashes=files,training_runs_started=False,
                      schedule={str(q):scheduled_updates(q) for q in (-1,10,35,54,62)})
        atomic_json(out/'manifest.json',manifest);log(kind='reference_verified',round=manifest['round'],files=len(files))
        rows=[]
        # One warmed block measures slope separately from tree initialization.
        root=d.new_full((1,len(d)),1/len(d));tree=SharedMassTree(d,t,-1,0,depth=4,shared_calls=True)
        engine=BroadAvgEngine(tree,net,1,refresh=4,graph=False,chunk=16384)
        log(kind='opening_warmup')
        engine.run(root,root,4,values=False,observer=lambda *args:None);sync()
        tick=time.perf_counter();engine.run(root,root,64,values=True,observer=lambda *args:None);sync()
        sec=time.perf_counter()-tick
        opening=dict(updates=64,seconds=sec,projected4096_seconds=sec*64,
                     note='Trained network; includes final target, no trajectory propagation or query capture.')
        atomic_json(out/'opening.json',opening);log(kind='opening_complete',**opening)
        del engine,tree;release()
        # Public keys drawn from genuine saved states, never fake histories for B.
        for desired in (10,35,54,62):
            eligible=data['last'][(data['actor']==0)&(data['last']>=0)&(data['last']<68)]
            last=min(set(eligible.tolist()),key=lambda q:abs(q-desired));ix=((data['last']==last)&(data['actor']==0)).nonzero().flatten()
            candidates=((8,16,32) if desired==10 else (16,32,64) if desired==35 else (128,256,512)) if a.arm=='A' else ((32,64,128) if desired==10 else (64,128,256) if desired==35 else (128,256,512))
            timings=[]
            for n in candidates:
                obj=None
                try:
                    ids=ix[torch.arange(n)%len(ix)];x=data['x'][ids].to(d.device);y=data['y'][ids].to(d.device)
                    obj=search(n)
                    if a.arm=='B':obj.set_histories([int(l)|(int(h)<<62) for l,h in zip(data['history_lo'][ids],data['history_hi'][ids])])
                    torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                    got=obj.solve(last,0,x,y,64,values=True);sync();cold=time.perf_counter()-tick
                    del got;tick=time.perf_counter();got=obj.solve(last,0,x,y,128,values=True);sync();seconds=time.perf_counter()-tick
                    assert all(bool(torch.isfinite(v).all()) for v in got['values'])
                    row=dict(last=last,region_probe=desired,batch=n,seconds128=seconds,seconds64_including_first_setup=cold,
                             peak_gib=torch.cuda.max_memory_allocated()/2**30,rows_per_second=n/seconds,
                             unique_saved_rows=min(n,len(ix)),proposal=getattr(obj,'last_timing',{}))
                    timings.append(row);rows.append(row);log(kind='batch_result',**row);del got
                except torch.cuda.OutOfMemoryError:
                    rows.append(dict(last=last,batch=n,error='out_of_memory'));log(kind='batch_oom',last=last,batch=n)
                    break
                finally:
                    if obj is not None:obj.clear()
                    del obj;release()
                atomic_json(out/'batches.json',rows)
                if row['peak_gib']>25:break
            best=max(timings,key=lambda r:r['rows_per_second']);n=best['batch']
            ids=ix[torch.arange(n)%len(ix)];x=data['x'][ids].to(d.device);y=data['y'][ids].to(d.device);obj=search(n)
            if a.arm=='B':obj.set_histories([int(l)|(int(h)<<62) for l,h in zip(data['history_lo'][ids],data['history_hi'][ids])])
            old=(1024 if a.arm=='A' and last<48 else 512);new=scheduled_updates(last);costs={}
            for budget in sorted(set((old,new))):
                log(kind='full_budget_probe',last=last,batch=n,updates=budget)
                tick=time.perf_counter();got=obj.solve(last,0,x,y,budget,values=True);sync();costs[str(budget)]=time.perf_counter()-tick
                del got
            result=dict(last=last,region_probe=desired,batch=n,old_updates=old,new_updates=new,seconds=costs,
                        measured_ratio=costs[str(new)]/costs[str(old)])
            atomic_json(out/f'region{desired}.json',result);log(kind='region_complete',**result)
            obj.clear();del obj;release()
        # Full reduced-budget pipeline: actual history/handoff and new reference.
        # These scores are intentionally not advertised as playing-strength results.
        from scripts.pbs_broad_collection import collect
        from scripts.pbs_broad_eval import evaluate_broad
        from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
        from scripts.run_pbs_depth_learning import DepthCapture
        from scripts.pbs55_query_learning import label_queries
        capture=DepthCapture(d.device,8111261,history=a.arm=='B')
        obj=search(64 if a.arm=='B' else 16,capture)
        # Restore production batching for this pipeline rather than sweep caps.
        if a.arm=='B':del obj.batch
        else:obj.batches=(8,16,128);obj.adaptive=True;obj.deep_batches={3:256,4:512}
        log(kind='pipeline_collection');sample,col=collect(obj,512,64,log,opening_updates=64)
        queries=capture.finish();capture.enabled=False;obj.clear()
        log(kind='pipeline_queries');labels,qs=label_queries(obj,queries,log,30,updates=4096,max_rows=512)
        obj.clear();del sample,labels,queries;release()
        # Historical coefficients remain unbiased, though not optimal for152k.
        co=json.loads(Path(a.coefficients).read_text());co=co.get('coefficients',co)
        sampler=HybridRolloutControls(op,t,counts=(1024,),seed=8111263,action_chunk=128,inference_rows=131072)
        log(kind='pipeline_evaluation')
        ev=evaluate_broad(obj,op,32,log,updates=64,seed=8111265,coefficients=co,extra_controls=sampler)
        atomic_json(out/'pipeline.json',dict(collection=col,queries=qs,evaluation={k:ev[k] for k in ('seconds','opening_seconds','solve_seconds','control_seconds','search_queries','extra_control_stats')},
                     note='512 episodes/32 trajectories per seat at capped64 updates; timing and correctness only.'))
        obj.clear();del obj,sampler;release()
        atomic_json(out/'complete.json',dict(complete=True,manifest=manifest,opening=opening))
        log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--source',required=True)
    p.add_argument('--opponent',required=True);p.add_argument('--out',required=True);p.add_argument('--coefficients',default='artifacts/pbs_depth_coefficients.json')
    a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
