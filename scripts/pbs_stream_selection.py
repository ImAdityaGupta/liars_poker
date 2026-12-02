"""Read-only 50/25/25 frontier selection for a partitioned opening.

Two replay passes preserve the global BR prefix rather than independently
normalizing or optimizing each suffix. Selection never alters training state.
"""
from math import comb
import gc
import numpy as np
import torch
from scripts.pbs_upper_trace import prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_partition_export import export_partition
from scripts.pbs_combinatorial_tree import CombinatorialMasks


@torch.no_grad()
def response(e,p,roots,seat,*,frontier_values=None,overrides=None,return_policy=True):
    reach=(e.scratch_reaches if hasattr(e,'scratch_reaches') else e.reaches)(p,*roots)
    initial=e._workspace()[2] if hasattr(e,'arena') else e.d.new_empty(e.batch,e.tree.n,len(e.d))
    if frontier_values is None:
        if len(e.tree.boundary):e.leaves(reach,seat,initial_values=initial,best_response=True)
    else:initial[:,e.tree.boundary]=frontier_values
    if overrides is not None:
        batch,nodes,values=overrides;initial[batch,nodes]=values[seat]
    value,q=e.backup(p,reach,seat,None,best_response=True,initial_values=initial,return_q=return_policy)
    root=value[:,0].clone();del initial,value
    if not return_policy:return None,root
    groups=e.tree.decision_parent[seat]
    maxima=q.new_full((e.batch,len(e.tree.decision_nodes[seat]),len(e.d)),-torch.inf)
    maxima.scatter_reduce_(1,groups[None,:,None].expand_as(q),q,reduce='amax',include_self=True)
    for begin in range(0,q.shape[1],4096):
        sl=slice(begin,begin+4096);q[:,sl]=(q[:,sl]==maxima[:,groups[sl]]).to(q.dtype)
    return e.normalize(q,seat,out=q),root


def replay_part(stream,writer,columns,index,progress):
    return PartitionReplay(stream.d,stream.truth,stream.net,stream.plans[index],index,
        columns.read(index),stream.roots,precision=stream.precision,algorithm=stream.codec.algorithm,
        growth=writer.manifest.get('growth',[]),counters=writer.counters(),
        average_start=stream.stage_start,progress=progress,child_kernels=writer.child_kernels()).advance()


@torch.no_grad()
def child_overrides(r,roots):
    parent=r.parent;overlay=r.overlay
    if overlay is None:return None
    items=overlay.parent_items[r.index]
    batch=torch.tensor([i['batch'] for i in items],device=parent.d.device)
    nodes=parent.tree.boundary[torch.tensor([i['leaf'] for i in items],device=parent.d.device)]
    reach=parent.reaches(parent.average(),*roots);incoming=[z[batch,nodes].clone() for z in reach]
    values=[parent.d.new_zeros(len(items),len(parent.d)) for _ in (0,1)]
    for group in overlay.groups[r.index]:
        child=overlay.load_child(group);overlay.average_store.load(group['key'],child)
        ii=group['slots'];p=child.average();child_roots=[z[ii] for z in incoming]
        for seat in (0,1):
            policy,br=response(child,p,child_roots,seat);values[seat][ii]=br;del policy
    return batch,nodes,values


@torch.no_grad()
def selection_scores(stream,writer,*,progress=None):
    """Return three float32 host scores per unexpanded six-ply frontier."""
    columns=TraceColumns(writer,prefix_indices(stream.top,stream.plans),progress=progress).build()
    top=stream.top;top.updating=False;p=top.average()
    prefix=top.reaches(p,*stream.roots)
    prefix=[z[:,top.tree.boundary].clone() for z in prefix]
    root_br=[stream.d.new_zeros(1,len(top.tree.boundary),len(stream.d)) for _ in (0,1)]
    for pi,plan in enumerate(stream.plans):
        r=replay_part(stream,writer,columns,pi,progress);roots=[z[:,plan['positions']].squeeze(0) for z in prefix]
        own=r.parent.average();overrides=child_overrides(r,roots)
        for seat in (0,1):
            policy,v=response(r.parent,own,roots,seat,overrides=overrides)
            root_br[seat][:,plan['positions']]=v[None]
            del policy
        del r,own,overrides;gc.collect();torch.cuda.empty_cache()
        if progress:progress(stage='selection_global_values',partition=pi+1,partitions=len(stream.plans))
    profiles=[]
    for seat in (0,1):
        br,_=response(top,p,stream.roots,seat,frontier_values=root_br[seat]);profile=list(p);profile[seat]=br
        reaches=top.reaches(profile,*stream.roots)
        profiles.append([z[:,top.tree.boundary].clone() for z in reaches])
    mass=((stream.roots[0]@stream.d)*stream.roots[1]).sum()
    count=sum(pl['batch']*pl['leaves'] for pl in stream.plans)
    scores=np.zeros((3,count),np.float32);at=0
    for pi,plan in enumerate(stream.plans):
        r=replay_part(stream,writer,columns,pi,progress);e=r.parent;own=e.average()
        roots=[z[:,plan['positions']].squeeze(0) for z in prefix]
        overrides=child_overrides(r,roots);bound=e.tree.boundary;length=plan['batch']*plan['leaves']
        for mode in range(3):
            policy=list(own);incoming=roots
            if mode:
                seat=mode-1;policy[seat],_=response(e,own,roots,seat,overrides=overrides)
                incoming=[z[:,plan['positions']].squeeze(0) for z in profiles[seat]]
            reaches=e.reaches(policy,*incoming);out=np.empty((plan['batch'],plan['leaves']),np.float32)
            for begin in range(0,len(bound),4096):
                ii=bound[begin:begin+4096]
                out[:,begin:begin+len(ii)]=((((reaches[0][:,ii]@stream.d)*reaches[1][:,ii]).sum(-1))/mass).cpu().numpy()
            if r.overlay:
                for item in r.overlay.parent_items[pi]:out[item['batch'],item['leaf']]=0
            scores[mode,at:at+length]=out.reshape(-1)
        at+=length;del r,own,overrides;gc.collect();torch.cuda.empty_cache()
        if progress:progress(stage='selection_frontier_scores',partition=pi+1,partitions=len(stream.plans))
    assert np.isfinite(scores).all() and (scores>=0).all()
    return scores


def choose(stream,scores,budget):
    """Stable quota allocation in public-edge units, with no uniform floor."""
    # Vectorized cost/index arrays; do not construct 109M Python histories.
    starts=np.cumsum([0]+[p['batch']*p['leaves'] for p in stream.plans])
    costs=np.empty(starts[-1],np.int16)
    for pi,p in enumerate(stream.plans):
        n=stream.truth.shape[-1]-p['second']-1
        last=np.repeat(np.arange(3,n-1),[comb(j,3) for j in range(3,n-1)])
        remaining=n-last-1;cost=remaining*(remaining+5)//2
        assert len(cost)==p['leaves'];costs[starts[pi]:starts[pi+1]]=np.tile(cost,p['batch'])
    limits=[budget//2,budget//4,budget-budget//2-budget//4];assigned=[0]*4;selected=set();owners=[]
    def order(values,cap):
        # Exact stable ordering, generated in chunks. If cheap lower-scored
        # nodes are still needed, the generator continues rather than using
        # a fixed top-k cutoff that would silently change the selection.
        from scripts.pbs_rank_frontiers import ranked
        return ranked(values,costs,cap)
    used=0
    for bucket in range(4):
        values=scores[bucket] if bucket<3 else .5*scores[0]+.25*scores[1]+.25*scores[2]
        cap=limits[bucket] if bucket<3 else budget-used
        for i in order(values,cap):
            if cap-assigned[bucket]<3:break
            ii=int(i);cost=int(costs[i])
            if ii in selected or assigned[bucket]+cost>cap:continue
            selected.add(ii);owners.append((ii,bucket));assigned[bucket]+=cost;used+=cost
    items=[];trees={}
    for index in sorted(selected):
        pi=int(np.searchsorted(starts,index,side='right')-1);p=stream.plans[pi]
        bi,leaf=divmod(index-int(starts[pi]),p['leaves'])
        if p['second'] not in trees:trees[p['second']]=CombinatorialMasks(stream.truth.shape[-1]-p['second']-1,4)
        masks=trees[p['second']];local=masks[masks.offsets[4]+leaf]
        history=p['histories'][bi]|(local<<(p['second']+1))
        items.append(dict(plan=pi,batch=bi,leaf=leaf,last=local.bit_length()+p['second'],history=str(history)))
    return items,used,dict(selected=len(items),added=used,edge_quota=limits,edges_by_bucket=assigned,
        selected_mass=scores[:,sorted(selected)].sum(1).tolist(),total_frontier_mass=scores.sum(1).tolist())
