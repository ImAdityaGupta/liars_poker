"""Data-independent last-claim policy and exact full continuation evaluation."""
import time
import torch
from torch import nn
from scripts.pbs_representation import RepresentationValue
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_compact_runtime import SharedMassTree


class ZeroResidual(nn.Module):
    def __init__(self,h):super().__init__();self.h=h
    def forward(self,f):return f.new_zeros((len(f),2*self.h))


@torch.no_grad()
def evaluate_fixed_policy(deal,truth,policy):
    """policy[state, own_hand, absolute_action], shared by both global seats.

    State is latest claim+1, action0 CALL and action c+1 the actual claim c.
    Result contains P1 payoffs * chance/blocker weights, for either actor.
    No policy observes the opponent hand. Both hands are used only for scoring.
    """
    h=deal.shape[0];k=truth.shape[-1]
    result=deal.new_zeros((2,k+1,h,h))
    for last in range(k-1,-2,-1):
        ix=last+1;p=policy[ix]
        call=(1-2*truth[:,:,max(0,last)]) if last>=0 else torch.zeros_like(deal)
        for actor in (0,1):
            value=(p[:,0,None]*call if actor==0 else -p[None,:,0]*call)
            if last<k-1:
                values=result[1-actor,last+2:]
                value=value+(torch.einsum('ia,aij->ij',p[:,last+2:],values) if actor==0
                    else torch.einsum('ja,aij->ij',p[:,last+2:],values))
            result[actor,ix]=value
    return result*deal


@torch.no_grad()
def build_baseline(d,t,c,updates=256,log=None):
    log=log or (lambda **kw:None);start=time.perf_counter()
    net=RepresentationValue(d,t,c,kind='base').eval();net.trunk=ZeroResidual(len(c))
    k=t.shape[-1];h=len(c);policy=d.new_zeros((k+1,h,k+1));prior=d.new_full((1,h),1/h)
    for last in range(k-1,-2,-1):
        tree=SharedMassTree(d,t,last,0,depth=2)
        engine=RepresentationEngine(tree,net,1,values=True,graph=d.is_cuda,refresh=1)
        engine.run(prior,prior,updates)
        p=engine.averages[0][0][0]
        policy[last+1,:,0]=p[0]
        policy[last+1,:,last+2:]=p[1:].T
        if last%8==0 or last==-1:log(kind='baseline_policy',last=last,completed=k-last,total=k+1,seconds=time.perf_counter()-start)
        del engine,tree
    assert float((policy.sum(-1)-1).abs().max())<2e-5
    payoff=evaluate_fixed_policy(d,t,policy)
    assert bool(torch.isfinite(payoff).all())
    assert float((payoff.abs()-d).clamp_min(0).max())<1e-8
    return dict(policy=policy.cpu(),payoff=payoff.cpu(),updates=updates,seconds=time.perf_counter()-start,
        description='Symmetric fixed last-claim policy: average shallow CFR-AVG solve with exact CALL frontier at initial full-support PBS; exact full-game backward evaluation. Not an equilibrium claim.')
