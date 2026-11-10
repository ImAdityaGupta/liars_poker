"""Extend the continuation sweep past its previous fastest upper boundary."""
import argparse
from pathlib import Path
import sys,time,gc
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,D1Oracle,FourCFR,load,rollout,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--final',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    g=Game(load(a.root/'baseline'));public=g.public[np.linspace(0,len(g.public)-1,1026,dtype=int)[1:-1]]
    results=[]
    configs=[(128,1048576,1024,2048),(256,2097152,1024,2048),
             (512,2097152,2048,4096),(512,4194304,2048,4096),
             (1024,4194304,4096,4096),(1024,8388608,4096,8192)]
    if a.final:configs=[(512,4194304,2048,4096),(1024,4194304,4096,4096),(1024,8388608,4096,8192),(1024,16777216,4096,8192)]
    for mode in (('d1_p1','d1_p2') if a.final else ('d1_p1','d1_p2','selfplay')):
        seat=None if mode=='selfplay' else int(mode[-1])-1
        o=None if seat is None else D1Oracle(g.policy,1-seat)
        for rb,tb,pb,cb in configs:
            if o:o.cache.clear();o.public_batch=pb;o.child_batch=cb
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            try:
                for begin in range(0,len(public),rb):
                    v=rollout(g,public[begin:begin+rb],replicas=8,oracle=o,seed=3991+begin,trajectory_batch=tb)
                    assert np.isfinite(v).all()
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                row=dict(mode=mode,root_batch=rb,trajectory_batch=tb,public_batch=pb,child_batch=cb,
                         seconds=seconds,histories=1024,histories_per_second=len(public)/seconds,
                         projected_active_hours=len(g.public)*seconds/len(public)/3600,
                         peak_gib=torch.cuda.max_memory_allocated()/2**30)
            except torch.OutOfMemoryError:
                gc.collect();torch.cuda.empty_cache();row=dict(mode=mode,root_batch=rb,trajectory_batch=tb,oom=True)
            results.append(row);print(row,flush=True);write_json(a.root/('final_tuning.json' if a.final else 'high_tuning.json'),results)
        del o;gc.collect();torch.cuda.empty_cache()
    if a.final:return
    class Store:
        options=3
        def lookup(self,public,pair,last):
            v=g.terminal(last,pair,0)
            return torch.stack((v,-v,v*.5),1)
    for target in (0,1):
        for parent in (131072,262144,524288):
            s=FourCFR(g,Store(),target);torch.cuda.reset_peak_memory_stats()
            try:
                row=s.update(32768,microbatch=32768,parent_batch=parent)
                row.update(mode='cfr',target=target,microbatch=32768,parent_batch=parent,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            except torch.OutOfMemoryError:row=dict(mode='cfr',target=target,parent_batch=parent,oom=True)
            results.append(row);print(row,flush=True);write_json(a.root/'high_tuning.json',results)
            del s;gc.collect();torch.cuda.empty_cache()
    write_json(a.root/'high_tuning_complete.json',dict(complete=True))

if __name__=='__main__':main()
