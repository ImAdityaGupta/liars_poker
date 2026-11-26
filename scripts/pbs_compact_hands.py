"""Chance-mass-bounded private-hand restriction for conditional tail solves.

If discarded root joint mass is delta, any extension of the kept-hand policy
has full conditional win-rate gap <= delta + (1-delta)*kept_gap. Each seat's
worst-case win rate is >= (1-delta)*its kept-game guarantee. This says nothing
about safety relative to earlier whole-game histories or incorrect root beliefs.
"""
import torch


def keep_mass(marginal,budget):
    order=marginal.argsort(stable=True);cut=marginal[order].cumsum(0)<=budget
    keep=torch.ones(len(marginal),device=marginal.device,dtype=torch.bool);keep[order[cut]]=False
    return keep.nonzero().flatten()


@torch.no_grad()
def compact_game(d,t,x,y,budget=1e-4):
    assert len(x)==len(y)==1 and 0<=budget<1
    joint=x[0,:,None].double()*d.double()*y[0,None,:].double();joint/=joint.sum()
    a,b=keep_mass(joint.sum(1),budget/2),keep_mass(joint.sum(0),budget/2)
    retained=float(joint[a][:,b].sum());h=max(len(a),len(b))
    deal=d.new_zeros(h,h);truth=t.new_zeros(h,h,t.shape[-1])
    deal[:len(a),:len(b)]=d[a][:,b];truth[:len(a),:len(b)]=t[a][:,b]
    xx=x.new_zeros(1,h);yy=y.new_zeros(1,h)
    xx[0,:len(a)]=x[0,a];yy[0,:len(b)]=y[0,b]
    xx/=xx.sum();yy/=yy.sum()
    return deal,truth,xx,yy,dict(p1=a,p2=b,retained_mass=retained,discarded_mass=max(0.,1-retained))


def gap_bound_percent(kept_gap_percent,discarded_mass):
    return 100*discarded_mass+(1-discarded_mass)*kept_gap_percent


@torch.no_grad()
def lift_policy(full_tree,small_tree,policy,mapping):
    for key in ('parent','child','column'):assert torch.equal(getattr(full_tree,key),getattr(small_tree,key))
    result=full_tree.uniform.expand(len(policy),-1,-1).clone()
    for seat,key in ((0,'p1'),(1,'p2')):
        edges=torch.where(full_tree.actors[full_tree.parent]==seat)[0];hands=mapping[key]
        result[:,edges[:,None],hands[None]]=policy[:,edges[: ,None],torch.arange(len(hands),device=hands.device)[None]]
    return result
