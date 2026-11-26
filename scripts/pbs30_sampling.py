"""Block traversal that rejects impossible joint beliefs after exploration."""
import torch
from scripts.pbs18_core import normalize
from scripts.pbs18_value_v2 import valid_range


@torch.no_grad()
def advance_block(tree,policy,x,y,exploration=.25,root_nodes=None):
    n=len(x);device=x.device;nodes=torch.zeros(n,device=device,dtype=torch.long) if root_nodes is None else root_nodes.clone()
    x=x.clone();y=y.clone();alive=torch.ones(n,device=device,dtype=torch.bool)
    boundary=torch.zeros(tree.n,device=device,dtype=torch.bool);boundary[tree.boundary]=True
    explorer=torch.randint(2,(n,),device=device)
    cols=torch.arange(tree.k+1,device=device);rows=torch.arange(n,device=device)
    fallbacks=0;impossible=0;deal=tree.d.double()
    for level in range(tree.depth+1):
        # Nonzero individual factors need not admit any legal joint deal.
        # Such an exploratory branch has no conditional posterior; do not
        # invent one or send an all-zero distribution to multinomial.
        joint=x.double()*(y.double()@deal.T)
        invalid=alive&(joint.sum(1)==0)
        impossible+=int(invalid.sum());alive&=~invalid
        active=alive&~boundary[nodes]
        if not bool(active.any()):break
        actor=(tree.actor+level)%2
        degree=tree.degrees[nodes].long()
        edge=(tree.offsets[nodes,None]+cols[None]).clamp_max(tree.e-1)
        legal=cols[None]<degree[:,None]
        mass=joint if actor==0 else y.double()*(x.double()@deal)
        marginal=normalize(mass).float()
        probs=(policy[rows[:,None],edge]*marginal[:,None]).sum(2)*legal
        exploratory=(explorer==actor)&(torch.rand(n,device=device)<exploration)
        probs=torch.where(exploratory[:,None],legal.float(),probs)
        probs=torch.where(active[:,None],probs,(cols==0)[None].float())
        if not bool((torch.isfinite(probs).all(1)&(probs>=0).all(1)&(probs.sum(1)>0)).all()):
            raise RuntimeError('Invalid action probabilities at a compatible PBS; sampler refuses to hide a policy error')
        action=torch.multinomial(probs,1).flatten();selected=edge[rows,action]
        child=tree.child[selected];raised=active&(child>=0)
        factor=x if actor==0 else y;updated=factor*policy[rows,selected]
        fallbacks+=int((raised&(updated.sum(1)==0)).sum())
        factor.copy_(torch.where(raised[:,None],valid_range(updated),factor))
        alive&=~(active&(child<0));nodes=torch.where(raised,child,nodes)
    keep=alive&boundary[nodes]
    return dict(indices=rows[keep],nodes=nodes[keep],last=tree.lasts[nodes[keep]],actor=tree.actors[nodes[keep]],
                x=x[keep],y=y[keep],fallbacks=fallbacks,impossible_joint=impossible)
