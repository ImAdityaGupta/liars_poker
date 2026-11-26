"""Opening growth from ordinary reach and two unilateral CALL/M responses.

Selection is read-only: no regrets, averages, or played policies are changed.
Root gadgets are deliberately unsupported here; this experiment changes only
the unprotected opening. Both responses use the same frozen opponent average.
"""
import numpy as np
import torch


@torch.no_grad()
def frontier_distributions(engine, return_policies=False):
    if engine.protected is not None:
        raise ValueError('This allocation experiment supports unprotected openings only')
    tr = engine.tree
    p = engine.average()
    roots = engine.entered(average=True)
    reach = engine.reaches(p, *roots)
    ii = tr.boundary
    z = (roots[0] * (roots[1] @ engine.d.T)).sum(1, keepdim=True)
    if not torch.all(z > 0):
        raise ValueError('No compatible root mass')
    def mass(r):
        return (((r[0][:, ii] @ engine.d) * r[1][:, ii]).sum(-1) / z).mean(0)
    scores = [mass(reach)]
    policies, values = [], []
    for seat in (0, 1):
        leaves = engine.leaves(reach, seat) if len(ii) else None
        if len(ii) and seat == tr.actor:
            rx, ry = (r[:, ii].reshape(-1, r.shape[-1]) for r in reach)
            _, leaf_q = engine.leaf_actions(rx, ry, engine.choice_average(), seat)
            leaves = leaf_q.amax(1).reshape(engine.batch, len(ii), engine.hands[seat])
            del leaf_q, rx, ry
        value, q = engine.backup(p, reach, seat, leaves, best_response=True)
        values.append(value[:, 0].clone())
        del value, leaves
        groups = tr.decision_parent[seat]
        maxima = q.new_full((engine.batch, len(tr.decision_nodes[seat]), engine.hands[seat]), -torch.inf)
        maxima.scatter_reduce_(1, groups[None, :, None].expand_as(q), q, reduce='amax', include_self=True)
        # Split exactly tied actions for coverage; every supported action is a BR.
        response = engine.normalize((q == maxima[:, groups]).to(q.dtype), seat)
        del q, maxima
        profile = list(p)
        profile[seat] = response
        r = engine.reaches(profile, *roots)
        scores.append(mass(r))
        del r
        if return_policies:
            policies.append(profile)
    out = torch.stack(scores).double().cpu().numpy()
    assert np.isfinite(out).all() and (out >= -1e-12).all()
    if return_policies:
        return out, policies, values
    return out


def choose_expansions(tree, scores, budget, *, cost_power=0., max_depth=8):
    """Reserve 50/25/25 of EDGE budget, deduplicate, then fill unused budget."""
    if cost_power not in (0., .5):
        raise ValueError('Only the preregistered no-cost and sqrt-cost rules are supported')
    scores = np.asarray(scores, dtype=np.float64)
    ids = tree.boundary.cpu().tolist()
    if scores.shape != (3, len(ids)) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Expected three finite nonnegative frontier reach vectors')
    masks = [tree.masks[i] for i in ids]
    remaining = (tree.k-tree.lasts[tree.boundary]-1).cpu().numpy()
    costs = remaining*(remaining+5)//2
    eligible = np.array([m.bit_count()+2 <= max_depth for m in masks]) & (costs > 0)
    adjusted = np.zeros_like(scores)
    adjusted[:, eligible] = scores[:, eligible] / costs[eligible]**cost_power
    limits = [budget//2, budget//4, budget-budget//2-budget//4]
    selected, used, owners = set(), 0, []
    assigned = [0, 0, 0, 0]
    for bucket, cap in enumerate(limits):
        for i in np.argsort(-adjusted[bucket], kind='stable'):
            if i in selected or not eligible[i] or adjusted[bucket, i] <= 0:
                continue
            cost = int(costs[i])
            if assigned[bucket]+cost <= cap:
                selected.add(int(i)); used += cost; assigned[bucket] += cost
                owners.append((int(i), bucket))
    # Pool remainders and unused quotas; raw probabilities share root units.
    pooled = .5*adjusted[0]+.25*adjusted[1]+.25*adjusted[2]
    for i in np.argsort(-pooled, kind='stable'):
        if i in selected or not eligible[i] or pooled[i] <= 0:
            continue
        cost = int(costs[i])
        if used+cost <= budget:
            selected.add(int(i)); used += cost; assigned[3] += cost
            owners.append((int(i), 3))
    chosen = sorted(selected)
    assert used <= budget and len(chosen) == len(set(chosen))
    detail = dict(selected=len(chosen), added=used, cost_power=cost_power,
        edge_quota=limits, edges_by_bucket=assigned,
        selected_mass=[float(x[chosen].sum()) for x in scores],
        total_frontier_mass=scores.sum(1).tolist(),
        selected_depths={str(depth):sum(masks[i].bit_count()==depth for i in chosen)
                         for depth in sorted({masks[i].bit_count() for i in chosen})},
        selection=[dict(history=str(masks[i]), edges=int(costs[i]), bucket=b,
            reach=scores[:,i].tolist()) for i,b in owners])
    return [masks[i] for i in chosen], used, detail


@torch.no_grad()
def opening_rows(engine):
    """Only copy the root rows, avoiding an average of the full tree."""
    tr = engine.tree
    assert tr.last == -1 and tr.actor == 0 and engine.batch == 1
    edges = tr.seat_edges[0]
    local = torch.where(tr.parents[0] == 0)[0]
    sums = engine.sums[0][0, local].double()
    total = sums.sum(0, keepdim=True)
    avg = torch.where(total > 0, sums/total.clamp_min(1e-300), 1/len(local))
    current = engine.p[0][0, local].double()
    columns = tr.column[edges[local]].cpu().numpy()
    assert np.array_equal(columns, np.arange(1, tr.k+1))
    weights = engine.d.double().sum(1)
    weights /= weights.sum()
    return avg.T.cpu().numpy(), current.T.cpu().numpy(), weights.cpu().numpy()


def summarize_opening(rows, weights, categories):
    rows = np.asarray(rows, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    np.testing.assert_allclose(rows.sum(1), 1, rtol=2e-6, atol=2e-7)
    marginal = weights @ rows
    names = list(dict.fromkeys(categories))
    entropy = float(weights @ (-(rows*np.log2(np.maximum(rows, 1e-300))).sum(1)))
    return dict(claim_percent=(100*marginal).tolist(), entropy_bits=entropy,
        categories={name:float(100*marginal[np.array(categories)==name].sum()) for name in names})
