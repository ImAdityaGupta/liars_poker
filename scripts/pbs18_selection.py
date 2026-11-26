"""Read-only frontier selection diagnostics with exact whole-game attackers.

The full-game oracle is for the small testbed only. Responses see public history
and their own hand; opponent hands are integrated before maximizing actions.
"""
import numpy as np
import torch
from scripts.pbs_deviation_allocation import frontier_distributions


@torch.no_grad()
def exact_frontiers(e, exact, verify=False):
    tr = exact.tree
    p = exact.policy(e)
    r = tr.reaches(p, *e.base)
    v, _ = tr.backup(p, r)
    ids = torch.tensor([exact.node_lookup[e.tree.masks[n]]
                        for n in e.tree.boundary.cpu().tolist()], device=e.d.device)
    z = (e.base[0]*(e.base[1]@e.d.T)).sum(1, keepdim=True)
    def mass(rr):
        return (((rr[0][:, ids]@e.d)*rr[1][:, ids]).sum(-1)/z).mean(0)
    reaches = [mass(r)]
    damages = []
    gains = []
    for seat in (0, 1):
        bv, q = tr.backup(p, r, br=seat)
        best = bv[seat]
        edge = torch.where(tr.actors[tr.parent] == seat)[0]
        parent = tr.parent[edge]
        a = q[seat][:, edge]
        maxima = a.new_full((len(p), tr.n, tr.h), -torch.inf)
        maxima.scatter_reduce_(1, parent[None,:,None].expand_as(a), a,
                               reduce='amax', include_self=True)
        tied = (a == maxima[:,parent]).to(a.dtype)
        sums = torch.zeros_like(maxima)
        sums.index_add_(1, parent, tied)
        response = p.clone()
        response[:,edge] = tied/sums[:,parent].clamp_min(1)
        rr = tr.reaches(response, *e.base)
        reaches.append(mass(rr))
        delta = best[:,ids]-v[seat][:,ids]
        # Counterfactual values already include the opponent's reach/deal mass.
        damage = ((rr[seat][:,ids]*delta.clamp_min(0)).sum(-1)/z).mean(0)
        damages.append(damage)
        gain = ((best[:,0]-v[seat][:,0])*e.base[seat]).sum(1)/z[:,0]
        gains.append(float(gain.mean()))
        if verify:
            actual, _ = tr.backup(response, rr)
            torch.testing.assert_close(actual[seat][:,0], best[:,0], atol=2e-7, rtol=2e-5)
            # Descendant gains can exceed root gain: the attacker may sacrifice
            # value earlier to reach an advantageous suffix. Do not assume a
            # nonnegative decomposition of root gain over frontier nodes.
            assert float(delta.min()) >= -2e-7
        del bv, q, best, a, maxima, sums, tied, response, rr
    out = dict(reach=torch.stack(reaches).double().cpu().numpy(),
               damage=torch.stack(damages).double().cpu().numpy(), root_gain=gains)
    assert np.isfinite(out['reach']).all() and np.isfinite(out['damage']).all()
    assert (out['reach'] >= 0).all() and (out['damage'] >= 0).all()
    return out


@torch.no_grad()
def selection_scores(e, rule, exact):
    if rule in ('continue', 'continue_response'):
        p=e.average();roots=e.entered(average=True);r=e.reaches(p,*roots);b=e.tree.boundary
        z=(roots[0]*(roots[1]@e.d.T)).sum(1,keepdim=True)
        gate=e.choice_average()[:,1].reshape(e.batch,len(b),e.hands[0])
        def continuing(rr,g):
            return ((((rr[0][:,b]*g)@e.d)*rr[1][:,b]).sum(-1)/z).mean(0)
        scores=[continuing(r,gate)]
        if rule=='continue':return scores[0][None].double().cpu().numpy(),[1.]
        _,profiles,_=frontier_distributions(e,return_policies=True)
        rx,ry=(rr[:,b].reshape(-1,rr.shape[-1]) for rr in r)
        _,q=e.leaf_actions(rx,ry,e.choice_average(),0)
        tied=(q==q.amax(1,keepdim=True)).to(q.dtype)
        best_gate=(tied[:,1]/tied.sum(1)).reshape_as(gate)
        for s in (0,1):
            rr=e.reaches(profiles[s],*roots)
            scores.append(continuing(rr,best_gate if s==0 else gate))
        return torch.stack(scores).double().cpu().numpy(),[.5,.25,.25]
    if rule in ('reach', 'explore'):
        p = e.average()
        if rule == 'explore':
            p=[.9*p[s]+.1/e.tree.degrees[e.tree.parents[s]][None,:,None] for s in (0,1)]
        r = e.reaches(p, *e.base); b = e.tree.boundary
        z = (e.base[0]*(e.base[1]@e.d.T)).sum(1, keepdim=True)
        score = (((r[0][:,b]@e.d)*r[1][:,b]).sum(-1)/z).mean(0)
        return score[None].double().cpu().numpy(), [1.]
    if rule == 'restricted':
        return frontier_distributions(e), [.5, .25, .25]
    out = exact_frontiers(e, exact)
    if rule == 'exact_reach': return out['reach'], [.5, .25, .25]
    if rule == 'damage': return out['damage'], [.5, .5]
    if rule == 'damage_mix': return np.vstack((out['reach'][:1],out['damage'])), [.5,.25,.25]
    raise ValueError(rule)


def candidates(tree, max_depth=12):
    nodes = tree.boundary.cpu().tolist()
    masks = np.array([tree.masks[n] for n in nodes], dtype=np.int64)
    remaining = tree.k-tree.lasts[tree.boundary].cpu().numpy()-1
    costs = remaining*(remaining+5)//2
    valid = (costs > 0) & np.array([int(m).bit_count()+2 <= max_depth for m in masks])
    return masks, costs, valid


def choose(tree, scores, shares, budget, max_depth=12):
    """Budget quotas are edges; only positive scores enter priority rankings.

    Deterministic remainder filling is shared across rules. Normalize each
    channel for pooling because damage and reach need not share units.
    """
    masks, costs, valid = candidates(tree, max_depth)
    scores = np.asarray(scores, dtype=float)
    assert scores.shape == (len(shares), len(masks))
    assert np.isfinite(scores).all() and (scores >= 0).all()
    selected = set(); used = 0
    caps = [int(budget*x) for x in shares]
    caps[-1] += budget-sum(caps)
    for score, cap in zip(scores, caps):
        spent = 0
        for i in np.argsort(-score, kind='stable'):
            if not valid[i] or i in selected or score[i] <= 0: continue
            cost = int(costs[i])
            if spent+cost <= cap:
                selected.add(int(i)); used += cost; spent += cost
    norm = scores/np.maximum(scores[:,valid].sum(1, keepdims=True), 1e-300)
    pooled = np.asarray(shares)@norm
    for i in np.argsort(-pooled, kind='stable'):
        if not valid[i] or i in selected or pooled[i] <= 0: continue
        cost = int(costs[i])
        if used+cost <= budget: selected.add(int(i)); used += cost
    indices = sorted(selected)
    assert used <= budget
    return masks[indices].tolist(), used, dict(
        selected=len(indices), budget=int(budget), spent=used,
        coverage=scores[:,indices].sum(1).tolist(), total_scores=scores.sum(1).tolist())
