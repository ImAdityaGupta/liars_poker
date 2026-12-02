"""Read-only growth scores from current regrets; final play remains averaged.

This is an explicit selection heuristic, not a replacement for CFR averaging.
It avoids replaying the entire historical solve at every tree-growth stage.
"""
from contextlib import contextmanager
import numpy as np
import torch
from scripts.pbs_stream_selection import response


@contextmanager
def current_leaf(e):
    saved=(e.choice_sum,e.response_sum,e.updating)
    e.choice_sum=e.choice_reg;e.response_sum=e.response_reg;e.updating=False
    try:yield e
    finally:e.choice_sum,e.response_sum,e.updating=saved


@torch.no_grad()
def current_overrides(stream,pi,e,roots):
    overlay=stream.overlay
    if overlay is None or not overlay.parent_items.get(pi):return None
    items=overlay.parent_items[pi]
    batch=torch.tensor([v['batch'] for v in items],device=e.d.device)
    nodes=e.tree.boundary[torch.tensor([v['leaf'] for v in items],device=e.d.device)].clone()
    reach=e.scratch_reaches(e.p,*roots);incoming=[r[batch,nodes].clone() for r in reach]
    values=[e.d.new_empty(len(items),len(e.d)) for _ in (0,1)]
    if getattr(overlay,'fast_readonly',False):
        current_batched_children(overlay,pi,incoming,values)
        return batch,nodes,values
    for group in overlay.groups[pi]:
        child=overlay.load_child(group);ii=group['slots'];child_roots=[r[ii] for r in incoming]
        with current_leaf(child):
            for seat in (0,1):
                policy,value=response(child,child.p,child_roots,seat,return_policy=False)
                values[seat][ii]=value;del policy
    return batch,nodes,values


@torch.no_grad()
def current_batched_children(overlay,pi,incoming,values):
    """Evaluate identical child topologies together; retain every stored frame."""
    from collections import defaultdict
    from scripts.pbs_child_batching import frame_view
    groups_by_last=defaultdict(list)
    for group in overlay.groups[pi]:groups_by_last[group['second']].append(group)
    for last,groups in groups_by_last.items():
        limit=min(overlay.max_batch,max(1,overlay.target_nodes//groups[0]['nodes']))
        bundles=[];pending=[];count=0
        for group in groups:
            if pending and count+group['batch']>limit:
                bundles.append(pending);pending=[];count=0
            pending.append(group);count+=group['batch']
        if pending:bundles.append(pending)
        for bundle in bundles:
            count=sum(g['batch'] for g in bundle)
            capacity=min(limit,1<<(count-1).bit_length()) if overlay.pad_children else count
            child=overlay.engine(dict(second=last,batch=capacity))
            if capacity>count:
                for z in child.reg:z[count:].zero_()
                leaves=len(child.tree.boundary)
                child.choice_reg[count*leaves:].zero_();child.response_reg[count*leaves:].zero_()
            offset=0
            for group in bundle:
                overlay.store.load_view(group['key'],frame_view(child,offset,group['batch']))
                offset+=group['batch']
            for seat in (0,1):child.normalize(child.reg[seat],seat,out=child.p[seat])
            ii=torch.cat([g['slots'] for g in bundle])
            roots=[z[ii] for z in incoming]
            if capacity>count:
                padded=[z.new_zeros(capacity,z.shape[-1]) for z in roots]
                for dst,src in zip(padded,roots):dst[:count].copy_(src)
                roots=padded
            with current_leaf(child):
                for seat in (0,1):
                    _,value=response(child,child.p,roots,seat,return_policy=False)
                    values[seat][ii]=value[:count]


@torch.no_grad()
def selection_scores_current(stream,*,progress=None):
    if stream.store.prefetcher is not None:stream.store.prefetcher.clear()
    top=stream.top;top.updating=False;p=top.p
    prefix=[r[:,top.tree.boundary].clone() for r in top.reaches(p,*stream.roots)]
    root_br=[stream.d.new_zeros(1,len(top.tree.boundary),len(stream.d)) for _ in (0,1)]
    # Both passes use exactly the same current child strategies and incoming
    # ranges. Their small root BR vectors can be reused without replaying the
    # grown children. Bound the cache rather than assuming few frontiers.
    cached={};cache_bytes=0;cache_limit=min(512*2**20,torch.cuda.mem_get_info()[0]//8)
    for pi,plan in enumerate(stream.plans):
        e=stream.load_part(pi);roots=[r[:,plan['positions']].squeeze(0) for r in prefix]
        overrides=current_overrides(stream,pi,e,roots)
        if overrides is not None:
            size=sum(z.numel()*z.element_size() for z in (*overrides[:2],*overrides[2]))
            if cache_bytes+size<=cache_limit:cached[pi]=overrides;cache_bytes+=size
        with current_leaf(e):
            for seat in (0,1):
                policy,value=response(e,e.p,roots,seat,overrides=overrides,return_policy=False)
                root_br[seat][:,plan['positions']]=value[None];del policy
        if progress:progress(stage='current_selection_values',partition=pi+1,partitions=len(stream.plans))
    profiles=[]
    for seat in (0,1):
        br,_=response(top,p,stream.roots,seat,frontier_values=root_br[seat])
        profile=list(p);profile[seat]=br
        profiles.append([r[:,top.tree.boundary].clone() for r in top.reaches(profile,*stream.roots)])
    mass=((stream.roots[0]@stream.d)*stream.roots[1]).sum()
    count=sum(p['batch']*p['leaves'] for p in stream.plans)
    scores=np.zeros((3,count),np.float32);offset=0
    for pi,plan in enumerate(stream.plans):
        e=stream.load_part(pi);roots=[r[:,plan['positions']].squeeze(0) for r in prefix]
        overrides=cached.pop(pi) if pi in cached else current_overrides(stream,pi,e,roots)
        bound=e.tree.boundary
        with current_leaf(e):
            for mode in range(3):
                policy=list(e.p);incoming=roots
                if mode:
                    seat=mode-1;policy[seat],_=response(e,e.p,roots,seat,overrides=overrides)
                    incoming=[r[:,plan['positions']].squeeze(0) for r in profiles[seat]]
                reaches=e.scratch_reaches(policy,*incoming);out=np.empty((plan['batch'],plan['leaves']),np.float32)
                for start in range(0,len(bound),4096):
                    ii=bound[start:start+4096]
                    out[:,start:start+len(ii)]=(((reaches[0][:,ii]@stream.d)*reaches[1][:,ii]).sum(-1)/mass).cpu().numpy()
                if stream.overlay:
                    for item in stream.overlay.parent_items.get(pi,[]):out[item['batch'],item['leaf']]=0
                scores[mode,offset:offset+out.size]=out.reshape(-1)
        offset+=plan['batch']*plan['leaves']
        if progress:progress(stage='current_selection_scores',partition=pi+1,partitions=len(stream.plans))
    assert np.isfinite(scores).all() and (scores>=0).all()
    return scores
