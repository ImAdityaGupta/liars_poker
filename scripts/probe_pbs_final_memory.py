"""Read the existing large topology and measure exact-state GPU requirements."""
import argparse
import time
import torch
from scripts.pbs_continuation_study import LAB,OUT,read,atomic,clean
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameEngine
from scripts.pbs_large_choice import LargeChoiceEngine

@torch.no_grad()
def run(arm,compile_):
    d,t,c,net,path=load(arm,128)
    metadata=LAB/'large_opening_20261125/opening_8192/metadata.pt'
    m=torch.load(metadata,map_location='cpu',weights_only=False)
    print('metadata keys',list(m),flush=True)
    ext=[int(h) for h,n in m['index'].items() if int(h).bit_count()>=4 and int(h).bit_count()%2==0 and int(m['degrees'][n])>0]
    del m;clean()
    tree=LargeTree(t.shape[-1],-1,0,d.device,4,ext)
    report=dict(arm=arm,edges=tree.e,nodes=tree.n,boundary=len(tree.boundary),extensions=len(ext))
    print(report,flush=True)
    atomic(OUT/'final_topology.json',{**report,'extensions':ext})
    if compile_:
        torch.cuda.reset_peak_memory_stats();e=(ContinuationGameEngine if arm=='game' else LargeChoiceEngine)(tree,d,t,net=net,graph=True)
        print('allocated before compile',torch.cuda.memory_allocated()/2**30,flush=True)
        e.leaf_rows=32768;x=d.new_full((1,len(d)),1/len(d));began=time.perf_counter();e.compile(x,x)
        e.advance(8);torch.cuda.synchronize();start=time.perf_counter();e.advance(16);torch.cuda.synchronize()
        report.update(seconds_per_update=(time.perf_counter()-start)/16,seconds=time.perf_counter()-began,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        print(report,flush=True);atomic(OUT/f'final_memory_{arm}.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',default='game');p.add_argument('--compile',action='store_true');a=p.parse_args();run(a.arm,a.compile)
