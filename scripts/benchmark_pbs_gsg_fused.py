"""Time and validate a fused regret kernel on actual full-budget GSG solves."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_gsg_fused_regret import FusedGSGEngine
from scripts.pbs_general_block_response import observe_gsg

OUT=Path('artifacts/pbs_own_d1_20261119/optimization')
def log(**row):
    row['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'fused_benchmark.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

@torch.no_grad()
def main():
    d,t,c=setup();agent=GSGSearch(d,t)
    for request in (35,50):
        last,x,y=rows(request,1,d.device);root=(1<<last)|1
        old=agent.prepare(last,0,x,y);engine,cx,cy,mapping,metrics=old;ee=range(int(engine.tree.degrees[0]));draws=torch.tensor([247])
        start=time.perf_counter();ref,_=observe_gsg(agent,root,x,y,draws,ee,prepared=old)
        log(kind='reference',last=last,seconds=time.perf_counter()-start,edges=metrics['edges'])
        for bh in (4,8,16,32):
            fused=FusedGSGEngine(engine.tree,engine.d,engine.truth,1,graph=True,leaf_chunk=1024,fused_hand_block=bh)
            # Warm compilation explicitly, then graph capture and reset.
            fused.reset(cx,cy);fused.step();torch.cuda.synchronize()
            start=time.perf_counter();candidate,_=observe_gsg(agent,root,x,y,draws,ee,prepared=(fused,cx,cy,mapping,metrics))
            errors={name:float((getattr(ref,name)-getattr(candidate,name)).abs().max()) for name in ('mean','sampled','belief')}
            tv=float((ref.mean-candidate.mean).abs().sum(1).mean()/2)
            log(kind='fused',last=last,hand_block=bh,seconds=time.perf_counter()-start,errors=errors,root_mean_tv=tv)
            del fused,candidate;gc.collect();torch.cuda.empty_cache()
        del old,engine;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
