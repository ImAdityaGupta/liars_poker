"""Full-budget parity and throughput of reused independent solver workspaces."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_general_block_response import observe_uniform,observe_gsg,clear
from scripts.pbs_query_workspaces import UniformWorkspace,GSGWorkspace,execute

OUT=Path('artifacts/pbs_own_d1_20261119/optimization');OUT.mkdir(exist_ok=True,parents=True)

def log(**row):
    row['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'workspace_benchmark.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

@torch.no_grad()
def main(a):
    d,t,c=setup();prepare_legacy()
    for tag in a.tags.split(','):
        agent=GSGSearch(d,t) if tag=='GSG' else make_agent(tag,d,t,c,{})
        for requested in map(int,a.regions.split(',')):
            last,x,y=rows(requested,a.width,d.device);refs=[]
            for i in range(a.width):
                draw=torch.tensor([247]);ee=range(t.shape[-1]-last)
                start=time.perf_counter()
                if tag=='GSG':p,m=observe_gsg(agent,(1<<last)|1,x[i:i+1],y[i:i+1],draw,edges=ee)
                else:p=observe_uniform(agent,last,0,x[i:i+1],y[i:i+1],draw,edges=ee)
                refs.append(p);log(kind='reference',target=tag,last=last,row=i,seconds=time.perf_counter()-start)
            for n in [v for v in (1,2,4,8) if v<=a.width]:
                clear(agent);gc.collect();torch.cuda.empty_cache();start=time.perf_counter();work=[]
                try:
                    for i in range(n):
                        w=(GSGWorkspace(agent,(1<<last)|1,x[i:i+1],y[i:i+1]) if tag=='GSG' else UniformWorkspace(agent,last,0,x[i:i+1],y[i:i+1]))
                        work.append((w,x[i:i+1],y[i:i+1],torch.tensor([247]),range(t.shape[-1]-last)))
                    torch.cuda.synchronize();prep=time.perf_counter()-start
                    for repeat in range(2):
                        got,elapsed=execute(work,concurrent=n>1)
                        errors={name:max(float((getattr(g,name)-getattr(r,name)).abs().max()) for g,r in zip(got,refs)) for name in ('mean','sampled','belief')}
                        log(kind='candidate',target=tag,last=last,width=n,repeat=repeat,prepare_seconds=prep,seconds=elapsed,seconds_per_pbs=elapsed/n,errors=errors,allocated_gib=torch.cuda.memory_allocated()/2**30)
                    del got
                except torch.cuda.OutOfMemoryError:
                    log(kind='oom',target=tag,last=last,width=n);break
                finally:
                    work.clear();clear(agent);gc.collect();torch.cuda.empty_cache()
            del refs,agent;gc.collect();torch.cuda.empty_cache()
            agent=GSGSearch(d,t) if tag=='GSG' else make_agent(tag,d,t,c,{})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='A011,HALF0,GSG');p.add_argument('--regions',default='35,50');p.add_argument('--width',type=int,default=4);main(p.parse_args())
