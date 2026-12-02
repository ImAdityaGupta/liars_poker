"""Matched replay arithmetic with246 hands, growth and mixed kernel history."""
import gc
import json
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_stream_engine import partition_batches

@torch.no_grad()
def main(k=13,graph=False):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(301101)
    h=246
    d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.01;y=torch.rand_like(x)*.01;x[0,0]=0;y[0,1]=0
    folder=OUT/f'compact_recovery_check_v2_k{k}{"_graph" if graph else ""}';folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pi,plan in enumerate(partition_batches(k,350,3)[:2]):
        tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
        leaves=[i for i,n in enumerate(tree.boundary.tolist()) if int(tree.lasts[n]) in (6,7,8)]
        growth=[]
        for stage in range(3):
            items=[]
            for leaf in leaves[stage*3:stage*3+3]:
                node=int(tree.boundary[leaf]);history=plan['histories'][0]|(tree.masks[node]<<(plan['second']+1))
                items.append(dict(plan=pi,batch=0,leaf=leaf,last=int(tree.lasts[node]),history=str(history)))
            growth.append(dict(iteration=4*(stage+1),expansions=items))
        traces=[torch.rand(64,plan['batch'],h) for _ in range(3)]
        for z in traces:z[20:24]=0
        kernels=['legacy']*16+['fixed_tf32x3_v1']*48
        expected=None
        for compact in ((False,True,'graph') if graph else (False,True)):
            tick=time.perf_counter()
            from scripts.pbs_replay_graph import GraphPartitionReplay
            klass=GraphPartitionReplay if compact=='graph' else PartitionReplay
            r=klass(d,truth,net,plan,pi,traces,[x,y],precision='fixed12',
                growth=growth,counters=list(range(64)),average_start=12,averages=False,
                collect_early=True,child_kernels=kernels,compact_batches=compact,resident_reserve_bytes=2**30)
            r.overlay.fast_paths=True;r.overlay.fast_cf=True;r.overlay.bulk_support=True;r.overlay.fence_per_bundle=False
            r.advance(32);torch.cuda.synchronize();setup=time.perf_counter()-tick
            tick=time.perf_counter();r.advance();torch.cuda.synchronize();seconds=time.perf_counter()-tick
            state=[z.cpu().clone() for _,z in state_arrays(r.parent)]
            state.extend(z.cpu().clone() for z in r.early.rows[0])
            for g in r.overlay.groups[pi]:state.extend(z.cpu().clone() for _,z in state_arrays(r.overlay.load_child(g)))
            maximum=0.
            if expected is None:expected=state
            else:
                for u,v in zip(expected,state):
                    if u.numel():maximum=max(maximum,float((u-v).abs().max()))
                    torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
            row=dict(partition=pi,compact=compact,setup_seconds=setup,last32_seconds=seconds,max_error=maximum,
                     graph_steps=getattr(r,'graph_steps',None),eligible=getattr(r,'eligible',None),
                     peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            rows.append(row);atomic(folder/'result.json',dict(passed=False,rows=rows));print(json.dumps(row),flush=True)
            del r;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'result.json',dict(passed=True,rows=rows))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--claims',type=int,default=13);p.add_argument('--graph',action='store_true');a=p.parse_args();main(a.claims,a.graph)
