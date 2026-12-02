"""Check replay padding against live fixed12 growth with real246-hand width."""
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank

@torch.no_grad()
def main(a):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(301101)
    k,h=13,a.hands
    d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.01;y=torch.rand_like(x)*.01;x[0,0]=0;y[0,1]=0
    folder=OUT/a.tag;folder.mkdir(parents=True,exist_ok=True)
    writer=UpperTrace(folder,dict(compact_recovery_test=True,hands=h),create=True)
    args=dict(target_nodes=350,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',
        fast_storage=True,fast_children=True,fast_paths=True,fast_cf=True,early_average=True)
    stream=StreamingOpening(d,truth,net,x,y,trace_writer=writer,**args)
    for stage in range(3):
        stream.advance(4);items=[]
        for pi,plan in enumerate(stream.plans[:2]):
            tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
            leaves=[i for i,n in enumerate(tree.boundary.tolist()) if int(tree.lasts[n]) in (6,7,8)]
            for leaf in leaves[stage*3:stage*3+3]:
                node=int(tree.boundary[leaf]);history=plan['histories'][0]|(tree.masks[node]<<(plan['second']+1))
                items.append(dict(plan=pi,batch=0,leaf=leaf,last=int(tree.lasts[node]),history=str(history)))
        stream.grow(items)
    stream.advance(4)
    stream.stable_children=True;stream.configure_overlay()
    stream.advance(48)
    cols=TraceColumns(writer,prefix_indices(stream.top,stream.plans)).build()
    rows=[]
    for pi in range(2):
        parent=stream.load_part(pi);expected=[z.cpu().clone() for _,z in state_arrays(parent)]
        children={g['key']:[z.cpu().clone() for _,z in state_arrays(stream.overlay.load_child(g))] for g in stream.overlay.groups[pi]}
        base_early=[z.cpu().clone() for z in stream.early.rows[pi]]
        for compact in (False,True):
            tick=time.perf_counter()
            r=PartitionReplay(d,truth,net,stream.plans[pi],pi,cols.read(pi),[x,y],precision='fixed12',
                growth=writer.manifest['growth'],counters=writer.counters(),average_start=stream.stage_start,
                averages=False,collect_early=True,child_kernels=writer.child_kernels(),compact_batches=compact)
            r.overlay.fast_paths=True;r.overlay.fast_cf=True;r.overlay.bulk_support=True;r.overlay.fence_per_bundle=False
            r.advance(24);torch.cuda.synchronize();setup=time.perf_counter()-tick
            tick=time.perf_counter();r.advance();torch.cuda.synchronize();seconds=time.perf_counter()-tick
            maximum=0.
            def compare(aa,bb):
                nonlocal maximum
                for u,v in zip(aa,bb):
                    v=v.cpu()
                    if u.numel():maximum=max(maximum,float((u-v).abs().max()))
                    torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
            compare(expected,[z for _,z in state_arrays(r.parent)])
            compare(base_early,r.early.rows[0])
            for g in r.overlay.groups[pi]:compare(children[g['key']],[z for _,z in state_arrays(r.overlay.load_child(g))])
            row=dict(partition=pi,compact=compact,setup_seconds=setup,last40_seconds=seconds,max_error=maximum,
                     peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            rows.append(row);atomic(folder/'result.json',dict(passed=False,rows=rows));print(json.dumps(row),flush=True)
            del r;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'result.json',dict(passed=True,rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hands',type=int,default=246);p.add_argument('--tag',default='compact_recovery_check_v1');main(p.parse_args())
