"""Compare both seats' read-only BRs and verify every regret remains intact."""
import argparse
import statistics
import time
import torch
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_stream_selection import response
from scripts.pbs_current_selection import current_leaf
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(a):
    d,t,_,net,_=load('game',512);torch.set_num_threads(8)
    n,l,edges=uniform_counts(68-a.second)
    arena=Arena([dict(second=a.second,batch=a.batch,nodes=n,leaves=l,edges=edges)],len(d))
    e=StreamEngine(arena,d,t,net,a.second,a.batch);e.compile_halves()
    torch.manual_seed(2389)
    roots=[torch.rand(a.batch,len(d),device='cuda')/len(d) for _ in (0,1)]
    roots[0][:,::7]=0;roots[1][:,::5]=0
    own=[torch.ones_like(z) for z in roots]
    for it in range(32):
        for seat in (0,1):e.run_half(seat,roots,own,it)
    saved=[z.clone() for _,z in state_arrays(e)]
    rows=[]
    with current_leaf(e):
        for seat in (0,1):
            for policy in (False,True):
                outputs=[]
                for fast in (False,True):
                    e.fast_readonly=fast;times=[]
                    for repeat in range(4):
                        torch.cuda.synchronize();start=time.perf_counter()
                        p,v=response(e,e.p,roots,seat,return_policy=policy)
                        torch.cuda.synchronize();times.append(time.perf_counter()-start)
                    outputs.append((None if p is None else p.clone(),v.clone()))
                    rows.append(dict(seat=seat,policy=policy,fast=fast,seconds=statistics.median(times[1:])))
                err=float((outputs[0][1]-outputs[1][1]).abs().max())
                torch.testing.assert_close(outputs[0][1],outputs[1][1],rtol=2e-5,atol=2e-8)
                for old,(_,new) in zip(saved,state_arrays(e)):assert torch.equal(old,new)
                # Exact best-response ties can choose differently; values, not
                # the arbitrary tie split, are the invariant of this check.
                for row in rows[-2:]:row.update(root_value_error=err,regrets_unchanged=True)
                event(stage='readonly_probe',rows=rows[-2:])
    atomic(OUT/f'readonly_speed_{a.second}_{a.batch}.json',dict(rows=rows,passed=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=20);p.add_argument('--batch',type=int,default=1)
    main(p.parse_args())
