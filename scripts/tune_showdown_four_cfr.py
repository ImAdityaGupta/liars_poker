"""Tune traversal chunking while holding deals/update constant."""
import argparse
from pathlib import Path
import sys,gc,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,FourCFR,load,write_json,D1Oracle,rollout

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    g=Game(load(a.root/'baseline'));results=[]
    # Include the slow earliest public roots in the launch check.
    for mode in ('selfplay','d1_p1','d1_p2'):
        o=None if mode=='selfplay' else D1Oracle(g.policy,1-(int(mode[-1])-1),public_batch=1024,child_batch=2048)
        t=time.perf_counter();v=rollout(g,g.public[:128],replicas=8,oracle=o,trajectory_batch=1048576)
        print(dict(early_block=mode,seconds=time.perf_counter()-t,rows=len(v)),flush=True)
        del o;gc.collect();torch.cuda.empty_cache()
    class Store:
        options=3
        def lookup(self,public,pair,last):
            v=g.terminal(last,pair,0)
            return torch.stack((v,-v,v*.5),1)
    for target in (0,1):
        for micro,parent in [(256,8192),(1024,32768),(4096,32768),(8192,65536),(16384,131072)]:
            torch.cuda.reset_peak_memory_stats();s=FourCFR(g,Store(),target)
            try:
                row=s.update(8192,microbatch=micro,parent_batch=parent)
                row.update(target=target,microbatch=micro,parent_batch=parent,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            except torch.OutOfMemoryError:row=dict(target=target,microbatch=micro,parent_batch=parent,oom=True)
            results.append(row);print(row,flush=True);write_json(a.root/'cfr_tuning.json',results)
            del s;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
