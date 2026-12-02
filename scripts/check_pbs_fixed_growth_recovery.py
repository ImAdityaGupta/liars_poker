"""Fixed12 + prefetch + two growth stages + exact restart continuation."""
from pathlib import Path
import shutil
import tempfile
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_stream_recovery import recover
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_gpu_state import state_arrays


@torch.no_grad()
def main(raw_children=False,fast=False,async_d2h=False,pinned_averages=False,pipeline=False,graphs=False,fast_cf=False,global_children=False,paired=False,hands=9,stable=False):
    torch.set_num_threads(1);torch.manual_seed(291129)
    k,h=12,hands;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.2;y=torch.rand_like(x)*.1;x[0,0]=0;y[0,1]=0
    folder=Path(tempfile.mkdtemp(prefix='fixed_growth_',dir=OUT));writer=UpperTrace(folder,dict(test=True),create=True)
    args=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,early_average=True)
    stream=StreamingOpening(d,t,net,x,y,trace_writer=writer,**args)
    for stage in range(2):
        stream.advance(16);items=[]
        for pi,plan in enumerate(stream.plans[:3]):
            tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
            leaf=min(stage,len(tree.boundary)-1);node=int(tree.boundary[leaf])
            history=plan['histories'][0]|(tree.masks[node]<<(plan['second']+1))
            items.append(dict(plan=pi,batch=0,leaf=leaf,last=int(tree.lasts[node]),history=str(history)))
        stream.grow(items)
    stream.advance(128);stream.trace_writer=None
    stream.stable_children=stable;stream.configure_overlay()
    restarted=StreamingOpening(d,t,net,x,y,lazy_arena=True,raw_children=raw_children or pipeline,
        fast_storage=fast or pipeline,fast_children=fast or pipeline,fast_readonly=fast or pipeline,
        async_d2h=async_d2h,pinned_averages=pinned_averages,fast_paths=pipeline,child_pages=pipeline,
        graph_children=graphs,resident_averages=pipeline,fused_pack=pipeline,
        fused_normalize=pipeline,fast_cf=fast_cf,
        global_children=global_children,
        stable_children=stable,merge_children=stable and global_children,
        async_slots=2 if pipeline else 1,raw_child_limit=2**30 if pipeline else 1048576,**args)
    if paired:
        from scripts.pbs_paired_state import PairedState
        restarted.store.pair_backend=PairedState(restarted.store)
    recover(restarted,writer)
    maximum=0.
    for extra in (0,1,8):
        stream.advance(extra);restarted.advance(extra)
        restarted.early.synchronize()
        torch.testing.assert_close(stream.early.host.cpu(),restarted.early.host.cpu(),atol=2e-6,rtol=2e-5)
        for name in ('reg','sums','p'):
            for aa,bb in zip(getattr(stream.top,name),getattr(restarted.top,name)):
                torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-5)
        for pi in range(len(stream.plans)):
            a=stream.load_part(pi);b=restarted.load_part(pi)
            pairs=[(a,b)]
            # Compare parent before loading children (separate child arenas).
            for (_,aa),(_,bb) in zip(state_arrays(a),state_arrays(b)):
                if aa.numel():
                    maximum=max(maximum,float((aa-bb).abs().max()));torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-5)
            for ga,gb in zip(stream.overlay.groups[pi],restarted.overlay.groups[pi]):
                a=stream.overlay.load_child(ga);b=restarted.overlay.load_child(gb)
                for (_,aa),(_,bb) in zip(state_arrays(a),state_arrays(b)):
                    if aa.numel():
                        maximum=max(maximum,float((aa-bb).abs().max()));torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-5)
        event(stage='fixed_growth_recovery_parity',updates=stream.iteration,max_error=maximum)
    if stable:
        mixed=StreamingOpening(d,t,net,x,y,lazy_arena=True,fast_storage=True,global_children=True,
            stable_children=True,merge_children=True,fast_cf=True,**args)
        recover(mixed,writer)
        torch.testing.assert_close(restarted.early.host.cpu(),mixed.early.host.cpu(),atol=2e-6,rtol=2e-5)
        for pi in range(len(stream.plans)):
            a=restarted.load_part(pi);b=mixed.load_part(pi)
            for (_,aa),(_,bb) in zip(state_arrays(a),state_arrays(b)):
                if aa.numel():torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-5)
            for ga,gb in zip(restarted.overlay.groups[pi],mixed.overlay.groups[pi]):
                a=restarted.overlay.load_child(ga);b=mixed.overlay.load_child(gb)
                for (_,aa),(_,bb) in zip(state_arrays(a),state_arrays(b)):
                    if aa.numel():torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-5)
        event(stage='mixed_child_kernel_recovery',updates=writer.count,passed=True)
    atomic(OUT/(f'global_stable_recovery_h{hands}.json' if stable else f'paired_global_recovery_h{hands}.json' if paired else f'global_transport_recovery_h{hands}.json' if global_children else 'pipeline_async_growth_recovery.json' if pipeline and async_d2h else 'pipeline_growth_recovery.json' if pipeline else 'pinned_growth_recovery.json' if pinned_averages else 'async_growth_recovery.json' if async_d2h else 'fast_growth_recovery.json' if fast else 'raw_growth_recovery.json' if raw_children else 'fixed_growth_recovery.json'),
           dict(passed=True,updates=stream.iteration,max_error=maximum,raw_children=raw_children))
    shutil.rmtree(folder)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--raw-children',action='store_true');p.add_argument('--fast',action='store_true')
    p.add_argument('--async-d2h',action='store_true');p.add_argument('--pinned-averages',action='store_true')
    p.add_argument('--pipeline',action='store_true')
    p.add_argument('--graphs',action='store_true')
    p.add_argument('--fast-cf',action='store_true')
    p.add_argument('--global-children',action='store_true')
    p.add_argument('--paired',action='store_true');p.add_argument('--hands',type=int,default=9)
    p.add_argument('--stable',action='store_true')
    a=p.parse_args();main(a.raw_children,a.fast,a.async_d2h,a.pinned_averages,a.pipeline,a.graphs,a.fast_cf,a.global_children,a.paired,a.hands,a.stable)
