"""Batch child solves across growth stages while preserving stored row identity.

Every original group's frame and quantization block layout remain unchanged.
Only independent, same-topology floating-point work is concatenated on GPU.
"""
from collections import defaultdict
from types import SimpleNamespace
import torch
from scripts.pbs_gpu_state import state_arrays


def frame_view(engine,offset,count,averages=False):
    leaves=len(engine.tree.boundary);lo=offset*leaves;hi=(offset+count)*leaves
    view=SimpleNamespace(tree=engine.tree,counter=engine.counter,
        reg=[z[offset:offset+count] for z in engine.reg],
        choice_reg=engine.choice_reg[lo:hi],response_reg=engine.response_reg[lo:hi])
    if averages:
        view.sums=[z[offset:offset+count] for z in engine.sums]
        view.choice_sum=engine.choice_sum[lo:hi];view.response_sum=engine.response_sum[lo:hi]
    return view


@torch.no_grad()
def prepare_batched(overlay,parent_index,seat,incoming,priors,iteration,values,global_iteration,average):
    deferred=overlay.store.codec.pool is not None and not getattr(overlay,'fence_per_bundle',True)
    global_fence=getattr(overlay,'defer_parent_fence',False)
    paged=False
    if getattr(overlay,'replay_inline',False):
        return _prepare_batched(overlay,parent_index,seat,incoming,priors,iteration,values,global_iteration,average,False,True)
    if getattr(overlay,'coalesced_children',False) and overlay.average_store is None:
        if overlay.child_pages is None:
            from scripts.pbs_child_pages import ChildPages
            overlay.child_pages=ChildPages(overlay.store)
        paged=overlay.child_pages.begin(parent_index,overlay.groups[parent_index])
    try:
        if paged and getattr(overlay,'graph_children',False) and global_iteration is None:
            def operation(counter):
                # Replay may follow any other parent's child topology. The
                # first activation must be captured too; Python's last-active
                # hint does not track device state across composite replays.
                overlay.active=None
                return _prepare_batched(overlay,parent_index,seat,incoming,priors,counter,values,global_iteration,average,True,True)
            overlay.child_pages.execute_graph(parent_index,seat,iteration,incoming,priors,values,overlay.arena.pool,operation)
            overlay.active=None
            result=None
        else:
            result=_prepare_batched(overlay,parent_index,seat,incoming,priors,iteration,values,global_iteration,average,paged)
        if paged:overlay.child_pages.finish(seat,defer=global_fence)
        return result
    finally:
        # All buffers and frame copies share one stream. A single parent fence
        # suffices; also complete outstanding writes before exception cleanup.
        if deferred and not global_fence:torch.cuda.current_stream().synchronize()


def _prepare_batched(overlay,parent_index,seat,incoming,priors,iteration,values,global_iteration,average,paged=False,inline=False):
    by_last=defaultdict(list)
    support=getattr(overlay,'precomputed_support',None)
    static=getattr(overlay,'graph_children',False)
    if support is None and not static and overlay.average_store is None and getattr(overlay,'bulk_support',False):
        support=torch.any(incoming[1-seat]*priors[1-seat]!=0,dim=-1).cpu().numpy()
    for group in overlay.groups[parent_index]:
        if global_iteration is not None and group['activate_iteration']>global_iteration:continue
        ii=group['slots']
        if static:active=True
        elif support is not None:
            if 'slots_cpu' not in group:group['slots_cpu']=ii.cpu().tolist()
            active=any(support[j] for j in group['slots_cpu'])
        elif overlay.average_store is None:
            active=bool(torch.any(incoming[1-seat][ii]*priors[1-seat]))
        else:active=True
        if not active:
            values[ii]=0;continue
        by_last[group['second']].append(group)
    for last,groups in by_last.items():
        limit=min(overlay.max_batch,max(1,overlay.target_nodes//groups[0]['nodes']))
        bundles=[];pending=[];count=0
        for group in groups:
            if pending and count+group['batch']>limit:
                bundles.append(pending);pending=[];count=0
            pending.append(group);count+=group['batch']
        if pending:bundles.append(pending)
        for bundle in bundles:
            batch=sum(g['batch'] for g in bundle)
            # Active CF support changes across updates. An exact-size CUDA
            # graph for every possible count can create thousands of shapes.
            # Zero-reach padding bounds this to logarithmically many shapes.
            capacity=(limit if getattr(overlay,'stable_math',False) and not getattr(overlay,'compact_replay_batches',False) else
                      min(limit,1<<(batch-1).bit_length()) if overlay.pad_children else batch)
            child=overlay.engine(dict(second=last,batch=capacity))
            if capacity>batch:
                for z in child.reg:z[batch:].zero_()
                leaves=len(child.tree.boundary)
                child.choice_reg[batch*leaves:].zero_();child.response_reg[batch*leaves:].zero_()
            indices=torch.cat([g['slots'] for g in bundle]);views=[];offset=0
            if paged:overlay.child_pages.load_bundle(bundle,child)
            else:
                for group in bundle:
                    view=frame_view(child,offset,group['batch'],overlay.average_store is not None)
                    overlay.store.load_view(group['key'],view)
                    if seat==0 and overlay.average_store is not None:overlay.average_store.load(group['key'],view)
                    views.append(view);offset+=group['batch']
            for s in (0,1):child.normalize(child.reg[s],s,out=child.p[s])
            own=[z[indices] for z in incoming]
            if capacity>batch:
                padded=[z.new_zeros(capacity,z.shape[-1]) for z in own]
                for dst,src in zip(padded,own):dst[:batch].copy_(src)
                own=padded
            roots=[z*p for z,p in zip(own,priors)]
            if inline:
                child.counter.copy_(iteration)
                if average:child.average_counter.copy_(iteration)
                else:child.average_counter.fill_(-1)
                result=child.half_pass(seat,roots,own)
            else:result=child.run_half(seat,roots,own,iteration,average=average)
            values[indices]=result[:batch]
            if paged:
                overlay.child_pages.save_bundle(bundle,child,seat)
                continue
            # All copies and scratch-buffer reuse are ordered on this stream.
            # Publish host-visible frames only after the whole bundle, avoiding
            # a CPU/GPU fence for every tiny child array. The finally fence also
            # makes allocator recovery and exception unwinding safe.
            deferred=overlay.store.codec.pool is not None
            try:
                for group,view in zip(bundle,views):
                    overlay.store.save_half(group['key'],view,seat,defer_sync=deferred)
                    if seat==0 and overlay.average_store is not None:overlay.average_store.save(group['key'],view)
            finally:
                if deferred and getattr(overlay,'fence_per_bundle',True):torch.cuda.current_stream().synchronize()
