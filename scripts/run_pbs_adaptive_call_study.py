"""Finite GPU validation/timing and controlled scoring before overnight learning."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_call_depth import CallDepthSearch,LayerCallDepthEngine
from scripts.pbs_adaptive_call import AdaptiveCallSearch,choose_opening_extensions
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    torch.manual_seed(151590);start=time.perf_counter()
    def log(**kw):
        e=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),elapsed=time.perf_counter()-start)
        atomic_json(out/'status.json',e)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    d,t,c=game55('cuda');search=AdaptiveCallSearch(d,t)
    timings=[];best={}
    for last in (20,40,48,52,56,60):
        tree=search.tree(last,0);cap=search.cap(last);rates=[]
        for batch in sorted(set((max(1,cap//2),cap,min(512,2*cap)))):
            log(kind='timing_start',last=last,depth=tree.depth,batch=batch,edges=tree.e)
            x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=x.roll(1,1)
            engine=None
            try:
                torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                engine=LayerCallDepthEngine(tree,batch,True)
                engine.run(x,y,8);torch.cuda.synchronize();setup=time.perf_counter()-tick
                tick=time.perf_counter();result=engine.run(x,y,64,values=True);torch.cuda.synchronize()
                elapsed=time.perf_counter()-tick
                record=dict(last=last,depth=tree.depth,batch=batch,edges=tree.e,seconds64=elapsed,
                    setup_seconds=setup,roots_per_second=batch/elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    max_gap_percent=float(result['gap_percent'].max()))
                assert np.isfinite(record['max_gap_percent']) and record['max_gap_percent']>=-1e-3
                rates.append(record);timings.append(record);log(kind='timing_complete',**record)
                del result
            except torch.OutOfMemoryError:
                log(kind='timing_oom',last=last,batch=batch)
            finally:
                del engine;gc.collect();torch.cuda.empty_cache()
        if not rates:raise RuntimeError(f'No feasible batch at {last}')
        best[str(last)]=max(rates,key=lambda r:r['roots_per_second'])['batch']
        atomic_json(out/'timings.json',dict(timings=timings,best=best))
    search.clear();del search;gc.collect();torch.cuda.empty_cache()
    if (out/'extensions.json').exists():extension=json.loads((out/'extensions.json').read_text())
    else:
        log(kind='opening_proposal_start')
        proposal=CallDepthSearch(d,t,depth=4)
        extension=choose_opening_extensions(proposal,updates=128,max_extensions=256,extra_edge_budget=200000)
        atomic_json(out/'extensions.json',extension);del proposal
    log(kind='opening_proposal_complete',**{k:v for k,v in extension.items() if k!='prefixes'})
    if a.timing_only:log(kind='complete');return
    opponent=Opponent55(path='artifacts/reference_hybrid152k/average_policy');opponent.tag='hybrid152k'
    def play(name,games,seed):
        path=out/(name+'.json')
        if path.exists():return json.loads(path.read_text())
        engine=AdaptiveCallSearch(d,t,opening_extensions=extension['prefixes'])
        provider=HybridRolloutControls(opponent,t,counts=(1024,4096),seed=seed+500000003,
                                      action_chunk=256,inference_rows=65536)
        def progress(record):atomic_json(out/('partial_'+name+'.json'),record)
        log(kind='evaluation_start',phase=name,total_per_seat=games)
        record=evaluate_claim_order(engine,opponent,games,log,updates=a.updates,seed=seed,
            control_provider=provider,cohort_size=32,cohort_callback=progress)
        atomic_json(path,record);engine.clear();del engine,provider;gc.collect();torch.cuda.empty_cache()
        return record
    pilot=play('pilot',32,151592)
    yy=np.asarray(pilot['scores']);zz=np.asarray(pilot['controls'])[:,:,-1]
    coeff=[float(np.clip(-np.cov(y,z,ddof=1)[0,1]/max(z.var(ddof=1),1e-20),0,2)) for y,z in zip(yy,zz)]
    atomic_json(out/'coefficients.json',dict(coefficients=coeff,seed=151592))
    record=play('confirmation',a.games,151593);result=assessment(record,coeff)
    result.update(extension={k:v for k,v in extension.items() if k!='prefixes'},timings=timings,updates=a.updates)
    atomic_json(out/'results.json',result);log(kind='complete',result=result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--games',type=int,default=128)
    p.add_argument('--updates',type=int,default=512);p.add_argument('--timing-only',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
