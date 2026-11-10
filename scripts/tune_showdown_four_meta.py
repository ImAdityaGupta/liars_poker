"""Sweep real continuation batches including high settings, with cold D1 caches."""
import argparse
from pathlib import Path
import sys,time,gc
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,D1Oracle,load,rollout,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);g=Game(load(a.root/'baseline'))
    # More roots than each candidate batch; representative of the whole column.
    indices=np.linspace(0,len(g.public)-1,130,dtype=int)[1:-1]
    public=g.public[indices];results=[]
    for mode in ('selfplay','d1_p1','d1_p2'):
        seat=None if mode=='selfplay' else int(mode[-1])-1
        oracle=None if seat is None else D1Oracle(g.policy,1-seat)
        for rb,tb,pb,cb in [(16,131072,16,64),(32,524288,128,512),
                             (64,1048576,256,512),(128,2097152,512,1024),
                             (128,1048576,1024,2048)]:
            if oracle:oracle.cache.clear();oracle.public_batch=pb;oracle.child_batch=cb
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            try:
                for begin in range(0,len(public),rb):
                    v=rollout(g,public[begin:begin+rb],replicas=8,oracle=oracle,seed=991+begin,trajectory_batch=tb)
                    assert np.isfinite(v).all()
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                row=dict(mode=mode,root_batch=rb,trajectory_batch=tb,public_batch=pb,child_batch=cb,
                         seconds=seconds,histories_per_second=len(public)/seconds,
                         projected_active_hours=len(g.public)*seconds/len(public)/3600,
                         peak_gib=torch.cuda.max_memory_allocated()/2**30)
            except torch.OutOfMemoryError:
                gc.collect();torch.cuda.empty_cache();row=dict(mode=mode,root_batch=rb,oom=True)
            results.append(row);print(row,flush=True);write_json(a.root/'tuning.json',results)
    print('TUNING COMPLETE',flush=True)


if __name__=='__main__':main()
