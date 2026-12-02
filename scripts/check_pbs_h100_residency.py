"""Numerical gate for GPU packed-state residency, including grown children."""
import argparse
import torch
from scripts.pbs_h100_residency import migrate_split,demigrate_split
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(children=False):
    torch.manual_seed(301130);torch.set_num_threads(4)
    k,h=12,32;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');y=torch.rand_like(x);x[0,0]=0;y[0,1]=0
    opts=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',
        prefetch=True,early_average=True,raw_children=True,fast_storage=True,fast_children=True,
        fast_readonly=True,fast_paths=True,child_pages=True,resident_averages=True,fused_pack=True,
        fast_cf=True,global_children=True,stable_children=True,merge_children=True,raw_child_limit=2**30)
    a=StreamingOpening(d,t,net,x,y,**opts);b=StreamingOpening(d,t,net,x,y,**opts)
    a.advance(8,record=False);b.advance(8,record=False);items=[]
    for pi,p in enumerate(a.plans[:3]):
        tree=CombinatorialTree(k,p['second'],0,'cpu',4);node=int(tree.boundary[0])
        history=p['histories'][0]|(tree.masks[node]<<(p['second']+1))
        items.append(dict(plan=pi,batch=0,leaf=0,last=int(tree.lasts[node]),history=str(history)))
    a.grow(items);b.grow(items);a.advance(4,record=False);b.advance(4,record=False)
    migrated=migrate_split(b.store,2**30);assert migrated['parents']>0
    child_cache=None
    if children:
        from scripts.pbs_h100_child_residency import ResidentChildPages
        child_cache=ResidentChildPages(b.global_manager,2**30)
        assert child_cache.resident
        b.fast_global_roots=True
    def compare():
        for name in ('reg','p','sums','value_sum'):
            for aa,bb in zip(getattr(a.top,name),getattr(b.top,name)):
                torch.testing.assert_close(aa,bb,atol=0,rtol=0)
        torch.testing.assert_close(a.early.host,b.early.host,atol=0,rtol=0)
        torch.testing.assert_close(a.global_manager.prob,b.global_manager.prob,atol=0,rtol=0)
        for pi in range(len(a.plans)):
            ea=a.load_part(pi);eb=b.load_part(pi)
            for (_,aa),(_,bb) in zip(state_arrays(ea),state_arrays(eb)):
                torch.testing.assert_close(aa,bb,atol=0,rtol=0)
    for n in (1,7,16):
        a.advance(n,record=False);b.advance(n,record=False);compare()
    if child_cache:child_cache.close()
    demigrate_split(b.store)
    a.advance(4,record=False);b.advance(4,record=False);compare()
    row=dict(passed=True,exact=True,updates=a.iteration,children=children,**migrated)
    name='h100_resident_children_gate' if children else 'h100_resident_split_gate'
    atomic(OUT/f'{name}.json',row);event(stage=name,**row)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--children',action='store_true');main(p.parse_args().children)
