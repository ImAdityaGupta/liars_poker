"""Matched per-group versus combined child solves, including averages/replay."""
from pathlib import Path
import tempfile
import shutil
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_gpu_state import state_arrays


@torch.no_grad()
def main(fast=False):
    torch.set_num_threads(1);torch.manual_seed(291130);rows=[]
    k,h=13,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=torch.rand(h,h,k,device='cuda');truth=(truth+truth.transpose(0,1)>.9).float()
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');y=torch.rand_like(x);x[0,0]=0;y[0,1]=0
    for precision in ('f32','fixed12'):
        folder=Path(tempfile.mkdtemp(prefix='batched_children_',dir=OUT))
        writer=UpperTrace(folder,dict(test=precision),create=True)
        args=dict(target_nodes=200,max_batch=3,precision=precision,algorithm='ANS',early_average=True)
        ref=StreamingOpening(d,truth,net,x,y,trace_writer=writer,**args)
        candidate=StreamingOpening(d,truth,net,x,y,**args)
        candidate.codec.split12=fast and precision=='fixed12'
        candidate.codec.reuse_output=fast
        plan=ref.plans[0];tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
        leaves=[i for i,node in enumerate(tree.boundary.tolist()) if int(tree.lasts[node])==7]
        assert len(leaves)>=8
        for stage in range(4):
            ref.advance(4);candidate.advance(4);items=[]
            for leaf in leaves[stage*2:stage*2+2]:
                node=int(tree.boundary[leaf]);history=plan['histories'][0]|tree.masks[node]<<(plan['second']+1)
                items.append(dict(plan=0,batch=0,leaf=leaf,last=7,history=str(history)))
            ref.grow(items);candidate.grow(items);ref.overlay.batch_children=False
            candidate.overlay.max_graph_shapes=2
            candidate.overlay.bulk_support=fast;candidate.overlay.fence_per_bundle=not fast
        ref.advance(48);candidate.advance(48)
        maximum=0.
        def compare(a,b):
            nonlocal maximum
            for (_,u),(_,v) in zip(state_arrays(a),state_arrays(b)):
                if u.numel():
                    maximum=max(maximum,float((u-v).abs().max()))
                    torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
        for pi in range(len(ref.plans)):
            compare(ref.load_part(pi),candidate.load_part(pi))
            for ga,gb in zip(ref.overlay.groups[pi],candidate.overlay.groups[pi]):
                compare(ref.overlay.load_child(ga),candidate.overlay.load_child(gb))
        torch.testing.assert_close(ref.early.host,candidate.early.host,atol=2e-5,rtol=2e-5)
        columns=TraceColumns(writer,prefix_indices(ref.top,ref.plans)).build()
        replay_args=dict(precision=precision,growth=writer.manifest['growth'],counters=writer.counters(),average_start=ref.stage_start)
        r=PartitionReplay(d,truth,net,plan,0,columns.read(0),[x,y],resident_children=False,**replay_args)
        q=PartitionReplay(d,truth,net,plan,0,columns.read(0),[x,y],**replay_args)
        r.overlay.batch_children=False;r.advance();q.advance();compare(r.parent,q.parent)
        for u,v in zip(r.parent.sums,q.parent.sums):torch.testing.assert_close(u,v,atol=2e-5,rtol=2e-5)
        for ga,gb in zip(r.overlay.groups[0],q.overlay.groups[0]):
            ea=r.overlay.load_child(ga);eb=q.overlay.load_child(gb);compare(ea,eb)
            r.overlay.average_store.load(ga['key'],ea);q.overlay.average_store.load(gb['key'],eb)
            for (_,u),(_,v) in zip(r.overlay.average_store.arrays(ea),q.overlay.average_store.arrays(eb)):
                torch.testing.assert_close(u,v,atol=2e-5,rtol=2e-5)
        row=dict(precision=precision,updates=ref.iteration,growth_stages=4,max_regret_error=maximum,passed=True)
        rows.append(row);atomic(OUT/('child_batching_fast.json' if fast else 'child_batching.json'),dict(rows=rows));event(stage='child_batching_passed',**row)
        shutil.rmtree(folder)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--fast',action='store_true');main(p.parse_args().fast)
