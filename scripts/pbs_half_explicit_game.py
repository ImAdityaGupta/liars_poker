"""An explicit fixed-payoff game for the half-CALL leaf function.

After two free actions: with probability .5 CALL; otherwise the next actor
chooses an action and the other player CALLs. Collapse the coin into the final
action payoffs. This is a validation reference, not a production replacement.
"""
import torch
from scripts.pbs_call_depth import CallTree


class HalfExtensionTree(CallTree):
    def __init__(self,d,t,last,actor,free_depth=2):
        assert free_depth in (2,4)
        self.free_depth=free_depth
        super().__init__(d,t,last,actor,depth=free_depth+1)
        self.mixture_groups=[]
        nodes=torch.tensor([m.bit_count()==free_depth for m in self.masks],device=d.device)
        ids=torch.where(nodes[self.parent])[0]
        for claim in self.lasts[self.parent[ids]].unique().tolist():
            take=ids[self.lasts[self.parent[ids]]==claim]
            self.mixture_groups.append((claim,take))

    def backup_one(self,p,r,seat,br=False):
        v=p.new_zeros((len(p),self.n,self.h));q=torch.zeros_like(p)
        for claim,ids in self.end_groups:
            par=self.parent[ids];decision=self.actors[par]
            factor=r[:,par]*torch.where((decision!=seat)[None,:,None],p[:,ids],1.)
            u=self.claim_u[claim]
            z=factor@u.T if seat==0 else -(factor@u)
            q[:,ids]=z*(2*self.terminal_caller[ids]-1)[None,:,None]
        for claim,ids in self.mixture_groups:
            par=self.parent[ids];decision=self.actors[par]
            factor=r[:,par]*torch.where((decision!=seat)[None,:,None],p[:,ids],1.)
            u=self.claim_u[claim]
            z=factor@u.T if seat==0 else -(factor@u)
            forced=z*(2*decision-1)[None,:,None]
            q[:,ids]=.5*(q[:,ids]+forced)
        for level in reversed(self.levels):
            edges,raises=level['edges'],level['raises'];actor=level['actor']
            q[:,raises]=v[:,self.child[raises]]
            if br and actor==seat:
                work=torch.full_like(v,-torch.inf)
                work.scatter_reduce_(1,self.parent[edges][None,:,None].expand(len(p),-1,self.h),q[:,edges],reduce='amax',include_self=True)
                v[:,level['nodes']]=work[:,level['nodes']]
            else:v.index_add_(1,self.parent[edges],q[:,edges]*(p[:,edges] if actor==seat else 1.))
        return v,q


@torch.no_grad()
def extend_half_policy(tree,short_tree,short_policy,x,y,call):
    """Copy the first two decisions, append the optimal one-sided leaf policy."""
    p=tree.uniform.expand(len(x),-1,-1).clone()
    # Both packed trees enumerate prefixes by depth then public bit mask.
    short_par=short_tree.parent.cpu().tolist();short_cols=short_tree.column.cpu().tolist()
    parents=tree.parent.cpu().tolist();cols=tree.column.cpu().tolist()
    lookup={(short_tree.masks[parent],column):e for e,(parent,column) in enumerate(zip(short_par,short_cols))}
    dst=[];src=[]
    for e in range(tree.e):
        mask=tree.masks[parents[e]]
        if mask.bit_count()<tree.free_depth:dst.append(e);src.append(lookup[(mask,cols[e])])
    p[:,dst]=short_policy[:,src]
    reach=tree.reaches(p,x,y)
    leaf_ids=torch.tensor([i for i,mask in enumerate(tree.masks) if mask.bit_count()==tree.free_depth],device=x.device)
    for last in tree.lasts[leaf_ids].unique().tolist():
        nodes=leaf_ids[tree.lasts[leaf_ids]==last];actor=tree.actor
        ids=tree.offsets[nodes,None]+torch.arange(tree.k-last,device=x.device)[None]
        # All actions use only own hand plus public opponent factor.
        payoff=torch.cat((call[last:last+1],-call[last+1:]),0)
        vals=torch.einsum('bnj,aij->bnai',reach[1][:,nodes],payoff) if actor==0 else torch.einsum('bni,aij->bnaj',reach[0][:,nodes],payoff)
        choice=vals.argmax(2)
        p[:,ids.flatten()]=torch.zeros_like(vals).scatter_(2,choice[:,:,None],1).flatten(1,2)
    return p
