"""Recover compressed streamed state from durable upper decisions only."""
import gc
import torch
from scripts.pbs_upper_trace import prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_replay import PartitionReplay


@torch.no_grad()
def store_recovered_partition(stream,r,pi):
    """Finish child export before compressing the much larger parent arrays.

    Resident replay state and replay-only quantizers are dead at this point.
    Release them before nvCOMP's external allocation, not after an OOM poisons
    its CUDA context. Parent quantizers share the destination codec buffers.
    """
    if r.overlay is not None:
        source=r.overlay.store
        frames=source.export_frames() if hasattr(source,'export_frames') else source.frames.items()
        for key,frame in frames:stream.store.adopt(key,frame)
        del frames
        source.frames.clear()
        source.codec.buffers.clear()
        source.codec.packed_buffer=None
        source.codec.load_gpu=None
        r.overlay.store=None
        del source
    r.quant.clear()
    if stream.store.pair_backend is not None:
        stream.codec.buffers.clear();stream.codec.packed_buffer=None;stream.codec.encode_output=None
    gc.collect();torch.cuda.empty_cache()
    stream.store.save_half(pi,r.parent,0);stream.store.save_half(pi,r.parent,1)


@torch.no_grad()
def recover(stream,writer,*,progress=None):
    if stream.store.frames or stream.iteration:raise ValueError('Recovery requires a fresh streamed solver')
    growth=writer.manifest.get('growth',[])
    # Retain the historical group identities and boundaries, including a
    # growth commit made immediately before an interruption.
    for g in growth:
        stream.iteration=g['iteration'];stream.grow(g['expansions'])
    # Recovery has its own replay workspace. Do not keep a second unused
    # child arena resident merely because the growth metadata was restored.
    if stream.overlay is not None:stream.overlay.release_gpu()
    stage_start=stream.stage_start;stream.iteration=writer.count
    writer.restore_top(stream.top)
    if stage_start==writer.count:
        stream.top.counter.zero_()
        for z in [*stream.top.sums,*stream.top.value_sum]:z.zero_()
    columns=TraceColumns(writer,prefix_indices(stream.top,stream.plans),progress=progress).build()
    from scripts.pbs_replay_workspace import ReplayWorkspace
    workspace=ReplayWorkspace(stream.d,stream.truth,stream.net,stream.plans,growth=growth,averages=False,
                              leaf_rows=stream.leaf_rows,fast_cf=stream.fast_cf)
    workspace.arena.pin_metadata=stream.fast_storage
    if workspace.child_arena is not None:workspace.child_arena.pin_metadata=stream.fast_storage
    for pi,plan in enumerate(stream.plans):
        r=PartitionReplay(stream.d,stream.truth,stream.net,plan,pi,columns.read(pi),stream.roots,
                          precision=stream.precision,algorithm=stream.codec.algorithm,growth=growth,
                          counters=writer.counters(),average_start=stage_start,averages=False,progress=progress,workspace=workspace,
                          collect_early=stream.early is not None,quant_codec=stream.codec,child_kernels=writer.child_kernels())
        if r.overlay is not None:
            r.overlay.bulk_support=stream.fast_children
            r.overlay.fence_per_bundle=not stream.fast_children
            r.overlay.fast_cf=stream.fast_cf
            r.overlay.fast_paths=stream.fast_paths
        r.advance()
        if stream.early is not None:
            for dst,src in zip(stream.early.rows[pi],r.early.rows[0]):dst.copy_(src)
        store_recovered_partition(stream,r,pi)
        del r;gc.collect()
        if progress:progress(stage='state_recovery',partition=pi+1,partitions=len(stream.plans),
                             updates=writer.count,state_gib=stream.store.bytes/2**30,
                             gpu_allocated_gib=torch.cuda.memory_allocated()/2**30,
                             gpu_free_gib=torch.cuda.mem_get_info()[0]/2**30,
                             parent_graph_shapes=len(workspace.engines),child_graph_shapes=len(workspace.child_engines))
    del workspace;gc.collect();torch.cuda.empty_cache()
    stream.trace_writer=writer
    return stream
