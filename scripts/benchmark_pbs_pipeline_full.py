"""Matched complete-tree performance gate with a saved production topology.

Fresh regret state is used for a bounded throughput/correctness comparison.
This is not a trained policy or a resumable production run. Upper traces are
saved for numerical comparison only; production's trace is read-only.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import json
import statistics
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event,sha
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace


@torch.no_grad()
def main(a):
    source=OUT/a.source;folder=OUT/a.tag
    if folder.exists():raise ValueError('Choose a fresh benchmark tag')
    d,t,c,net,_,_=frozen_game(source,69)
    torch.set_num_threads(8);torch.manual_seed(161604)
    identity=json.loads((source/'trace.json').read_text())['identity']
    saved=UpperTrace(source,identity)
    x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,target_nodes=identity['target_nodes'],max_batch=identity['max_batch'],
        precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,early_average=True,
        raw_children=True,fast_storage=True,fast_children=True,fast_readonly=True,raw_child_limit=2**30,
        max_host_gib=140,fast_paths=a.paths,child_pages=a.pages,resident_averages=a.resident,
        async_d2h=a.async_slots>0,async_slots=max(1,a.async_slots),graph_children=a.graphs,fused_pack=a.fused_pack,
        global_children=a.global_children,stable_children=a.stable_children,merge_children=a.merge_children,progress=event)
    stream.codec.fused_normalize=a.fused_normalize
    stream.fast_cf=a.fast_cf
    if a.predecode:stream.store.prefetcher.predecode=True
    if a.paired:
        from scripts.pbs_paired_state import PairedState
        stream.store.pair_backend=PairedState(stream.store)
    for growth in saved.manifest.get('growth',[]):stream.grow(growth['expansions'])
    writer=UpperTrace(folder,dict(nonresumable_performance_probe=True,source=a.source,
        source_trace_sha=sha(source/'trace.json'),paths=a.paths,pages=a.pages,resident=a.resident,
        async_slots=a.async_slots,graphs=a.graphs),create=True)
    stream.trace_writer=writer
    from scripts.pbs_phase_timer import PhaseTimer
    timer=PhaseTimer();timer.attach(stream)
    rows=[]
    for i in range(a.updates):
        timer.enabled=a.phases and i==a.updates-1
        start=time.perf_counter();stream.advance(1);torch.cuda.synchronize()
        row=dict(update=stream.iteration,seconds=time.perf_counter()-start,
                 state_gib=stream.store.bytes/2**30,pinned_gib=stream.codec.pool.reserved/2**30,
                 gpu_gib=torch.cuda.memory_allocated()/2**30,free_gpu_gib=torch.cuda.mem_get_info()[0]/2**30,
                 graph_shapes=len(stream.overlay.engines) if stream.overlay else 0)
        if stream.overlay.child_pages is not None:
            b=stream.overlay.child_pages
            row.update(page_hits=b.hits,page_fallbacks=b.fallbacks,page_rebuilds=b.rebuilds,child_graphs=len(b.graphs))
        rows.append(row);atomic(folder/'timing.json',dict(rows=rows));event(stage='pipeline_full_update',tag=a.tag,**row)
        if timer.enabled:atomic(folder/'phases.json',timer.finish())
    stream.early.export(folder/'early')
    result=dict(tag=a.tag,passed=True,rows=rows,median_last3=statistics.median(r['seconds'] for r in rows[-3:]),
        extra_edges=stream.overlay.added_edges,updates=stream.iteration,flags=vars(a))
    atomic(folder/'complete.json',result);event(stage='pipeline_full_complete',tag=a.tag,seconds=result['median_last3'])
    if getattr(a,'checkpoint_probe',False):
        timer.enabled=False
        from scripts.benchmark_pbs_direct_checkpoint import probe
        probe(stream,folder,a.source)
    if a.sweep_after or a.sweep_writes:
        # Keep the initialized 118 GiB state, avoiding repeated allocation and
        # compilation. The six-update trace/export above remains authoritative
        # for numerical comparison. These later updates are throughput only.
        stream.trace_writer=None;timer.enabled=False
        modes=[(0,False,True),(0,True,True),(1,True,True),(2,True,True),(2,False,True),(2,True,False)]
        if a.sweep_writes:modes=[(0,False,True),(1,False,True),(2,False,True)]
        sweep=[]
        for rep in range(2):
            for slots,norm,pack in modes if rep==0 else reversed(modes):
                torch.cuda.synchronize()
                stream.codec.async_ring.clear();stream.codec.async_next=0;stream.codec.save_done=None
                stream.codec.encode_output=None;stream.codec.buffers.clear();stream.codec.packed_buffer=None
                if stream.store.pair_backend is not None:
                    c=stream.store.pair_backend.codec
                    c.async_ring.clear();c.async_next=0;c.save_done=None;c.encode_output=None
                stream.store.ready_events.clear()
                torch.cuda.empty_cache()
                stream.store.async_parents=slots>0;stream.codec.async_slots=max(1,slots)
                stream.codec.fused_normalize=norm;stream.codec.fused_pack=pack
                timer.enabled=rep==1
                tick=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize()
                row=dict(repeat=rep,async_slots=slots,fused_normalize=norm,fused_pack=pack,
                         seconds=time.perf_counter()-tick,gpu_gib=torch.cuda.memory_allocated()/2**30,
                         free_gpu_gib=torch.cuda.mem_get_info()[0]/2**30)
                if timer.enabled:row['phases']=timer.finish()
                sweep.append(row);atomic(folder/'sweep.json',sweep);event(stage='pipeline_sweep',tag=a.tag,**row)
    if a.sparsity:
        timer.enabled=False;stream.trace_writer=None
        from scripts.pbs_cf_support_probe import CFSupportProbe
        probe=CFSupportProbe(stream);stream.advance(1,record=False)
        result=probe.result();atomic(folder/'cf_support.json',result)
        event(stage='pipeline_cf_support',tag=a.tag,**{k:v for k,v in result.items() if k!='rows'})
    if (a.tag=='hardware_full10m' and (OUT/'hardware'/'TEST_RESIDENT').exists()) or getattr(a,'resident_probe',False):
        # Explicit opt-in on the larger temporary GPU, after the matched
        # six-update timing/trace/export have already been saved unchanged.
        from scripts.pbs_gpu_resident_probe import run
        run(stream,folder,timer)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='production_uniform6_10m_v1');p.add_argument('--tag',required=True)
    p.add_argument('--updates',type=int,default=6);p.add_argument('--paths',action='store_true');p.add_argument('--pages',action='store_true')
    p.add_argument('--resident',action='store_true');p.add_argument('--graphs',action='store_true');p.add_argument('--async-slots',type=int,default=0)
    p.add_argument('--fused-pack',action='store_true')
    p.add_argument('--phases',action='store_true')
    p.add_argument('--fused-normalize',action='store_true');p.add_argument('--sweep-after',action='store_true')
    p.add_argument('--sweep-writes',action='store_true')
    p.add_argument('--fast-cf',action='store_true')
    p.add_argument('--sparsity',action='store_true')
    p.add_argument('--global-children',action='store_true')
    p.add_argument('--paired',action='store_true')
    p.add_argument('--stable-children',action='store_true');p.add_argument('--merge-children',action='store_true')
    p.add_argument('--predecode',action='store_true')
    p.add_argument('--checkpoint-probe',action='store_true')
    p.add_argument('--resident-probe',action='store_true')
    main(p.parse_args())
