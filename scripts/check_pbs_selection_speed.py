"""Matched read-only selection, including child coalescing across growth."""
import time
import numpy as np
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_current_selection import selection_scores_current
from scripts.pbs_stream_selection import choose
from scripts.pbs_combinatorial_tree import CombinatorialTree


@torch.no_grad()
def main(uniform=False):
    torch.set_num_threads(1);torch.manual_seed(39129)
    k,h=14,9;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=torch.rand(h,h,k,device='cuda');t=(t+t.transpose(0,1)>.9).float()
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    roots=[torch.rand(1,h,device='cuda') for _ in (0,1)]
    s=StreamingOpening(d,t,net,*roots,target_nodes=300,max_batch=4,precision='fixed12',algorithm='ANS',host_mode='slab')
    plan=s.plans[0];tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
    leaves=[j for j,node in enumerate(tree.boundary.tolist()) if tree.lasts[node]==8]
    for stage in range(3):
        if not uniform:s.advance(8)
        items=[]
        for leaf in leaves[stage*4:stage*4+4]:
            node=int(tree.boundary[leaf]);history=plan['histories'][0]|(tree.masks[node]<<(plan['second']+1))
            items.append(dict(plan=0,batch=0,leaf=leaf,last=8,history=str(history)))
        s.grow(items)
    if not uniform:s.advance(16)
    results=[];times=[];selected=[]
    for fast in (False,True):
        s.fast_readonly=fast;s.configure_overlay()
        for e in s.engines.values():e.fast_readonly=fast
        for e in s.overlay.engines.values():e.fast_readonly=fast
        torch.cuda.synchronize();start=time.perf_counter();out=selection_scores_current(s);torch.cuda.synchronize()
        times.append(time.perf_counter()-start);results.append(out)
        items,cost,_=choose(s,out,250)
        selected.append(set((v['plan'],v['batch'],v['leaf']) for v in items))
    difference=float(np.max(np.abs(results[0]-results[1])))
    np.testing.assert_allclose(results[0],results[1],atol=2e-6,rtol=2e-5)
    row=dict(passed=True,max_score_error=difference,seconds=times,
             same_selected_edges=selected[0]==selected[1],selected_count=[len(v) for v in selected])
    if uniform:assert len(selected[0]) and selected[0]==selected[1],row
    atomic(OUT/('selection_speed_nonzero.json' if uniform else 'selection_speed_exact.json'),row);event(stage='selection_speed_exact',**row)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--uniform',action='store_true');main(p.parse_args().uniform)
