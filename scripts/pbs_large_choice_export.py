"""Bounded-memory export/selection for LargeChoiceEngine."""
import gc
from types import SimpleNamespace
import torch
from scripts.pbs_sog_committed import CommittedPlan

@torch.no_grad()
def export_large_engine(e,history,metrics):
    e.close();e.reg.clear();e.p.clear();e.choice_reg=None;e.choice_p=None
    gc.collect()
    p=e.average();e.sums.clear()
    cp=e.choice_sum
    for begin in range(0,len(cp),4096):
        z=cp[begin:begin+4096];mass=z.sum(1,keepdim=True)
        z.div_(mass.clamp_min(1e-30));z.masked_fill_(~(mass>0),.5)
    e.choice_average=lambda:cp
    roots=e.entered(average=True);reach=e.reaches(p,*roots)
    out=CommittedPlan(e.tree,history,metrics)
    out.root_own=[r.cpu().clone() for r in roots]
    out.p=[v.cpu() for v in p];root_br=[]
    for seat in (0,1):
        ids=out.anchor_nodes[seat];opponent=1-seat
        initial=e.d.new_empty(e.batch,e.tree.n,len(e.d))
        if len(e.tree.boundary):
            e.leaves(reach,opponent,initial_values=initial,best_response=opponent==e.tree.actor)
        br,_=e.backup(p,reach,opponent,None,best_response=True,initial_values=initial,return_q=False)
        del initial
        root_br.append(br[:,0].cpu());parts=[]
        for begin in range(0,len(ids),4096):
            ii=ids[begin:begin+4096];own=reach[seat][:,ii]
            mass=own@(e.d if seat==0 else e.d.T)
            parts.append((br[:,ii]/mass.clamp_min(1e-30)).cpu())
        empty=e.d.new_empty((e.batch,0,len(e.d)),device='cpu')
        out.own.append(empty)
        out.bounds.append(torch.cat(parts,1) if parts else empty.clone())
        del br,parts
    joint=((roots[0]@e.d)*roots[1]).sum(-1).cpu()
    out.metrics['entered_leaf_game_gap_mean']=float((
        sum((root_br[1-s]*roots[s].cpu()).sum(-1) for s in (0,1))/joint).mean())
    return out

@torch.no_grad()
def release_for_selection(e):
    """Offload retained action regrets before allocating selection workspace."""
    e.close()
    old=SimpleNamespace(tree=e.tree,reg=[z.cpu() for z in e.reg],
        gadget_reg=e.gadget_reg.cpu().clone(),gadget_p=e.gadget_p.cpu().clone())
    e.reg.clear();e.p.clear();e.choice_reg=None;e.choice_p=None
    p=e.average();e.sums.clear()
    cp=e.choice_sum
    for begin in range(0,len(cp),4096):
        z=cp[begin:begin+4096];mass=z.sum(1,keepdim=True)
        z.div_(mass.clamp_min(1e-30));z.masked_fill_(~(mass>0),.5)
    e.average=lambda:p
    e.choice_average=lambda:cp
    return old

@torch.no_grad()
def frontier_distributions_bounded(e):
    """Same ordinary/P1-BR/P2-BR score as the reference; bounded gathers."""
    if e.protected is not None:raise ValueError('Opening selection only')
    tr=e.tree;p=e.average();roots=e.entered(average=True)
    reach=e.reaches(p,*roots);ii=tr.boundary
    z=(roots[0]*(roots[1]@e.d.T)).sum(1,keepdim=True)
    assert bool((z>0).all())
    def mass(r):
        chunks=[]
        for begin in range(0,len(ii),8192):
            ids=ii[begin:begin+8192]
            chunks.append(((((r[0][:,ids]@e.d)*r[1][:,ids]).sum(-1)/z).mean(0)).cpu())
        return torch.cat(chunks).double() if chunks else e.d.new_empty(0,device='cpu',dtype=torch.float64)
    scores=[mass(reach)]
    for seat in (0,1):
        initial=e.d.new_empty(e.batch,tr.n,len(e.d))
        if len(ii):e.leaves(reach,seat,initial_values=initial,best_response=seat==tr.actor)
        value,q=e.backup(p,reach,seat,None,best_response=True,initial_values=initial)
        del initial,value
        groups=tr.decision_parent[seat]
        maxima=q.new_full((e.batch,len(tr.decision_nodes[seat]),len(e.d)),-torch.inf)
        maxima.scatter_reduce_(1,groups[None,:,None].expand_as(q),q,reduce='amax',include_self=True)
        response=torch.empty_like(q)
        for begin in range(0,q.shape[1],8192):
            sl=slice(begin,begin+8192)
            response[:,sl]=(q[:,sl]==maxima[:,groups[sl]]).to(q.dtype)
        del q,maxima
        normalized=e.normalize(response,seat);del response
        # The non-deviating player's own reach is unchanged. Recompute only
        # the responding player's reach instead of duplicating both arrays.
        from scripts.pbs_large_choice import _reach,tr as triton
        r=roots[seat].new_empty(e.batch,tr.n,e.hands[seat]);r[:,0]=roots[seat]
        for level,(parent,child,local) in zip(tr.levels,e.level_maps):
            if not len(parent):continue
            h=e.hands[seat];size=e.batch*len(parent)*h
            _reach[(triton.cdiv(size,256),)](r,normalized,parent,child,local,
                len(parent),tr.n,normalized.shape[1],h,seat==level['actor'],size,256,
                enable_fp_fusion=False)
        profile=list(reach);profile[seat]=r
        scores.append(mass(profile));del profile,r,normalized
    return torch.stack(scores).numpy()
