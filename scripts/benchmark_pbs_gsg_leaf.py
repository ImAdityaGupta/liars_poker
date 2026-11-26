"""Compare exact reuse and GEMM layouts at the full 512-update budget."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_gsg_search import GSGSearch,GSGEngine
from scripts.pbs_gsg_fast_leaf import FastRectHalfLeaf
from scripts.pbs_general_block_response import observe_gsg
OUT=Path('artifacts/pbs_own_d1_20261119/optimization')

def log(**r):
    r['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'leaf_benchmark.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)

@torch.no_grad()
def main():
    d,t,c=setup();agent=GSGSearch(d,t)
    for request in (29,35,50):
        last,x,y=rows(request,1,d.device);root=(1<<last)|1
        old=agent.prepare(last,0,x,y);engine,cx,cy,mapping,metrics=old
        # Includes root and later rows; limit export work but inspect off-path rows.
        ee=sorted(set(list(range(int(engine.tree.degrees[0])))+list(range(0,engine.tree.e,max(1,engine.tree.e//1024)))))
        draws=torch.tensor([247]);start=time.perf_counter()
        ref,_=observe_gsg(agent,root,x,y,draws,ee,prepared=old)
        log(kind='reference',last=last,seconds=time.perf_counter()-start,edges=metrics['edges'])
        for flat,reuse in ((False,True),(True,False),(True,True)):
            e=GSGEngine(engine.tree,engine.d,engine.truth,1,graph=True,leaf_chunk=1024)
            lasts=e.tree.lasts[e.tree.boundary]
            e.leaf=FastRectHalfLeaf(e.d,e.truth,lasts,e.tree.actor,1024,1,flat_q=flat,reuse_choice=reuse)
            start=time.perf_counter();p,_=observe_gsg(agent,root,x,y,draws,ee,prepared=(e,cx,cy,mapping,metrics))
            errors={n:float((getattr(ref,n)-getattr(p,n)).abs().max()) for n in ('mean','sampled','belief')}
            root_n=int(engine.tree.degrees[0]);tv=float((ref.mean[:,:root_n]-p.mean[:,:root_n]).abs().sum(1).mean()/2)
            log(kind='candidate',last=last,flat_q=flat,reuse_choice=reuse,seconds=time.perf_counter()-start,errors=errors,root_mean_tv=tv)
            del p,e;gc.collect();torch.cuda.empty_cache()
        del old,engine;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
