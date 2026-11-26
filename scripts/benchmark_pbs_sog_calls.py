"""Matched batching test for exact CALL contractions, real frozen A011 net."""
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs_sog import setup,load_net
from scripts.pbs_sog import SOGEngine
from scripts.pbs_gsg_search import GSGTree
OUT=Path('artifacts/pbs_sog_20261120/call_batch.jsonl')

@torch.no_grad()
def main():
    d,t,c=setup();net=load_net(d,t,c);net.requires_grad_(False)
    for last in (-1,20,40):
        for batch in (1,32):
            x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True)
            y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
            tree=GSGTree(t.shape[-1],last,0,d.device,2);reference=None
            for grouped in (False,True):
                torch.cuda.reset_peak_memory_stats()
                e=SOGEngine(tree,d,t,batch,net=net,call_batch=grouped)
                e.configure(x,y);reach=e.reaches(e.p,x,y)
                initial=[e.leaves(reach,s).clone() for s in (0,1)]
                if reference is None:reference=initial
                else:
                    for a,b in zip(reference,initial):torch.testing.assert_close(a,b,atol=1e-12,rtol=2e-5)
                start=time.perf_counter();e.compile(x,y);torch.cuda.synchronize();setup_s=time.perf_counter()-start
                start=time.perf_counter();e.advance(128);torch.cuda.synchronize();seconds=time.perf_counter()-start
                row=dict(last=last,batch=batch,batched_call=grouped,active=e.leaf.call_batch,
                    seconds=seconds,setup_seconds=setup_s,updates=128,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                print(json.dumps(row),flush=True)
                with OUT.open('a') as f:f.write(json.dumps(row)+'\n')
                e.close();del e,reach,initial;gc.collect();torch.cuda.empty_cache()
            del reference
if __name__=='__main__':main()
