"""Numerical primitives for opt-in stable local CFR; no absolute reach cutoff."""
import torch


def linear_cfr_avg_difference(value, previous, counter, roundoff_zero=False):
    """counter=t-1; avoid subtracting two O(t*value) floating-point products."""
    result = value + (counter / 2) * (value - previous)
    if roundoff_zero:
        # A genuine zero increment can remain +/- one ulp of the *operands*.
        # Using the tiny result itself as the scale would miss cancellation.
        scale=value.abs()+(counter/2)*(value.abs()+previous.abs())
        tolerance=8*torch.finfo(value.dtype).eps*scale
        result=torch.where(result.abs()>tolerance,result,0.)
    return result


def centered_advantages(q, p, axis, legal=None):
    """Compute q-E_p[q] around an anchor, suppressing only roundoff-sized deltas.

    Eight ulps of the local action-value scale is a numerical convention, not
    a rigorous error bound for upstream neural inference. It scales with each
    infoset's CF values; genuine small-reach decisions are not globally cut off.
    Normalizing p removes spurious advantages from a slightly non-unit sum.
    """
    legal = torch.ones_like(q, dtype=torch.bool) if legal is None else legal.bool()
    masked = torch.where(legal, q, -torch.inf)
    anchor = masked.amax(axis, keepdim=True)
    anchor = torch.where(torch.isfinite(anchor), anchor, 0.)
    delta = torch.where(legal, q-anchor, 0.)
    weights = p*legal
    mass = weights.sum(axis, keepdim=True)
    mean = (weights*delta).sum(axis, keepdim=True)/torch.where(mass>0,mass,1.)
    advantage = delta-mean
    scale = torch.where(legal, q.abs(), 0.).amax(axis, keepdim=True)
    tolerance = 8*torch.finfo(q.dtype).eps*scale
    return torch.where(legal & (advantage.abs()>tolerance), advantage, 0.)


def tree_advantages(tree, q, p):
    """Packed-edge equivalent; first legal action anchors each parent."""
    anchor = q[:,tree.offsets[tree.parent]]
    delta = q-anchor
    weighted = q.new_zeros((len(q),tree.n,tree.h))
    mass = torch.zeros_like(weighted)
    weighted.index_add_(1,tree.parent,delta*p)
    mass.index_add_(1,tree.parent,p)
    mean = weighted/torch.where(mass>0,mass,1.)
    advantage = delta-mean[:,tree.parent]
    # Bound scale using max over edges, not root mass: low-reach branches retain
    # their own floating-point resolution. No historical cumulative-regret clip.
    scale = torch.zeros_like(weighted)
    scale.scatter_reduce_(1,tree.parent[None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
    tolerance = 8*torch.finfo(q.dtype).eps*scale[:,tree.parent]
    return torch.where(advantage.abs()>tolerance,advantage,0.)
