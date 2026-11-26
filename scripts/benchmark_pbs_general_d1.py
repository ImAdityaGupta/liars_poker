"""Finite canonical GPU gates and batch sweep for the own-D1 campaign."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_matrix_extension import prepare_legacy,make_agent,ScheduledAgent
from scripts.pbs_general_block_response import observe_uniform,observe_gsg,clear
from scripts.pbs_gsg_search import GSGSearch
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_own_d1_20261119')

def event(**kw):
    kw['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'benchmark_status.json',kw)
    with (OUT/'benchmark_events.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')
    print(json.dumps(kw),flush=True)

@torch.no_grad()
def main(a):
    d,t,c=setup();prepare_legacy();results=[];refs={'H152':'artifacts/reference_hybrid152k/average_policy'}
    for tag in a.tags.split(','):
        agent=make_agent(tag,d,t,c,refs) if tag!='GSG' else GSGSearch(d,t,log=lambda **kw:None)
        for requested,actor in ((35,0),(50,0),(51,1)):
            if tag=='GSG' and actor==1:continue
            last,x,y=rows(requested,32,d.device)
            # Actual saved-PBS ranges; tree latest claim may differ from request.
            if actor==1:last=max(last,50)
            if tag=='GSG':
                # Even public history for the actual GSG root actor.
                root=(1<<last)|1;draw=torch.tensor([247])
                event(kind='benchmark_start',target=tag,last=last,actor=0,batch=1)
                torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
                packet,metrics=observe_gsg(agent,root,x[:1],y[:1],draw,edges=list(range(min(5,t.shape[-1]-last))))
                elapsed=time.perf_counter()-began
                row=dict(target=tag,last=last,actor=0,batch=1,seconds=elapsed,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,edges=metrics['edges'],hands=metrics['hands'])
                results.append(row);event(kind='benchmark_result',**row);del packet
            else:
                for batch in (1,2,4,8,16,32):
                    clear(agent);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    event(kind='benchmark_start',target=tag,last=last,actor=actor,batch=batch)
                    began=time.perf_counter()
                    try:
                        packet=observe_uniform(agent,last,actor,x[:batch],y[:batch],
                            torch.full((batch,),247),edges=list(range(min(5,t.shape[-1]-last))))
                        torch.cuda.synchronize();elapsed=time.perf_counter()-began
                        row=dict(target=tag,last=last,actor=actor,batch=batch,seconds=elapsed,
                            seconds_per_pbs=elapsed/batch,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                        results.append(row);event(kind='benchmark_result',**row);del packet
                    except torch.cuda.OutOfMemoryError:
                        event(kind='benchmark_oom',target=tag,last=last,batch=batch);clear(agent);gc.collect();torch.cuda.empty_cache();break
            atomic_json(OUT/'benchmarks.json',results)
        clear(agent);del agent;gc.collect();torch.cuda.empty_cache()
    event(kind='benchmark_complete',cases=len(results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='HALF0,A011,GSG')
    try:main(p.parse_args())
    except Exception as e:event(kind='failed',error=repr(e),traceback=traceback.format_exc());raise
