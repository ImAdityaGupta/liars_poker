"""Exact joint payoff of a frozen solved profile via grouped reach products.

This recovers the fixed policy's payoff for every hand pair. It is not the
equilibrium value at every possible PBS, and off-range policy behavior can be
poorly constrained. Deal compatibility is applied when contracting values,
not included in the stored conditional hand-pair payoff matrix.
"""
import torch


@torch.no_grad()
def extract(solution,net,*,profile=None,choice=None):
    e=solution.e;tree=e.tree;assert e.protected is None
    assert not e.updating
    d=e.d;b=e.batch;h=len(d)
    # Separate strategy reach from the root PBS/chance factors.
    profile=solution.p if profile is None else profile
    reach=e.reaches(profile,torch.ones(b,h,device=d.device,dtype=d.dtype),torch.ones(b,h,device=d.device,dtype=d.dtype))
    payoff=d.new_zeros(b,h,h);total=torch.zeros_like(payoff)
    for level in tree.levels:
        actor=level['actor']
        for claim,edges in level['calls']:
            nodes=tree.parent[edges];local=tree.local[edges]
            x=reach[0][:,nodes];y=reach[1][:,nodes]
            if actor==0:x=x*profile[0][:,local]
            else:y=y*profile[1][:,local]
            probability=torch.bmm(x.transpose(1,2),y)
            exact=net.call_utility[claim] if actor==0 else -net.call_utility[claim].T
            payoff.add_(probability*exact);total.add_(probability)
    if len(tree.boundary):
        count=len(tree.boundary);actor=tree.actor
        cp=(e.choice_average() if choice is None else choice).view(b,count,2,h)
        claims=tree.lasts[tree.boundary]
        for claim in claims.unique().tolist():
            ids=torch.where(claims==claim)[0];nodes=tree.boundary[ids]
            xx=reach[0][:,nodes];yy=reach[1][:,nodes]
            matrices=(net.call_utility[claim],(net.call_utility[claim]+net.correction[claim]).clamp(-1,1))
            for action,matrix in enumerate(matrices):
                x,y=xx,yy
                if actor==0:x=x*cp[:,ids,action]
                else:y=y*cp[:,ids,action];matrix=-matrix.T
                probability=torch.bmm(x.transpose(1,2),y)
                payoff.add_(probability*matrix);total.add_(probability)
    assert float((total-1).abs().max())<5e-5
    assert float(payoff.abs().max())<1.00005
    return payoff,dict(max_probability_sum_error=float((total-1).abs().max()),max_payoff=float(payoff.abs().max()))
