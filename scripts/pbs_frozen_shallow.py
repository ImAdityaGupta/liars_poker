"""Exact evaluation of a frozen two-action/then-CALL policy profile.

The policies depend on public last claim and own hand, not the queried PBS.
Current PBS reach factors still enter every conditional value. This is a
cheap legal-policy baseline, not a fresh equilibrium solve at those beliefs.
"""
import torch
from scripts.pbs18_value_v2 import valid_range


def profile_payoff(engine):
    """Chance-weighted P1 payoff matrix of the engine's first average profile."""
    assert len(engine.x)==1
    return profile_payoffs(engine)[0]


def profile_payoffs(engine):
    """Batched version, one matrix for each separately solved public belief."""
    assert engine.mode == 'call'
    p0,p1=engine.averages[0]
    result=p0[:,0,:,None]*engine.call
    if engine.n:
        raises=p1.clone();raises[:,:,0]=0
        reply=p1[:,:,0,None,:]*engine.u-torch.einsum('rabj,bij->raij',raises,engine.u)
        result=result+(p0[:,1:,:,None]*reply).sum(1)
    return result if engine.a==0 else -result.transpose(1,2)


def matrix_values(deal,payoff,last,x,y,actor):
    """Grouped GEMMs; avoids allocating one H-by-H matrix per PBS row."""
    x,y=valid_range(x),valid_range(y)
    actor=torch.as_tensor(actor,device=x.device).long().expand(len(x))
    output=[torch.empty_like(x),torch.empty_like(y)]
    keys=2*last+actor
    for key in keys.unique().tolist():
        ix=torch.where(keys==key)[0];u=payoff[key%2,key//2]
        output[0][ix]=(y[ix]@u.T)/(y[ix]@deal.T).clamp_min(1e-30)
        output[1][ix]=-(x[ix]@u)/(x[ix]@deal).clamp_min(1e-30)
    return tuple(output)
