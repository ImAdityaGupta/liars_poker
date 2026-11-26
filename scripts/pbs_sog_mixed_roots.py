"""Batch distinct latest-claim PBSs in one shared superset tree.

The root's legal raises and exact CALL payoff vary by batch row. Descendant
claims have their ordinary payoffs. Invalid first branches have zero policy
probability and are excluded from root BRs. No gadget is supported by this
teacher-only prototype. Shared growth can choose a different restricted tree
than independently grown teachers, so comparison must use matching subtrees.
"""
from functools import partial
import torch
from scripts import pbs_sog as sog
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine


class MixedRootChoiceEngine(FastExplicitChoiceEngine):
    def __init__(self,*args,actual_lasts,**kw):
        super().__init__(*args,**kw)
        assert self.protected is None,'Mixed-root prototype is an ungadgeted teacher'
        self.actual_lasts=torch.as_tensor(actual_lasts,device=self.d.device,dtype=torch.long)
        assert len(self.actual_lasts)==self.batch and self.tree.last>=0
        assert bool((self.actual_lasts>=self.tree.last).all())
        self.root_edges=torch.arange(int(self.tree.offsets[0]),int(self.tree.offsets[0]+self.tree.degrees[0]),device=self.d.device)
        self.root_local=self.tree.local[self.root_edges];self.root_columns=self.tree.column[self.root_edges]
        assert int(self.root_columns[0])==0
        # Python scalar indexing with a CUDA scalar synchronizes the stream;
        # materialize topology constants before CUDA graph capture.
        self.root_call_local=int(self.root_local[0])
        self.allowed=(self.root_columns[None]>self.actual_lasts[:,None]+1);self.allowed[:,0]=True
        self.root_payoff=self.u[self.actual_lasts]*(1 if self.tree.actor==1 else -1)

    @torch.no_grad()
    def set_roots(self,actual_lasts):
        """Replace root inputs in-place, preserving captured CUDA addresses.

        The superset topology and batch size must be unchanged. Call configure
        afterwards to reset regrets/averages for an independent teacher solve.
        """
        lasts=torch.as_tensor(actual_lasts,device=self.d.device,dtype=torch.long)
        assert lasts.shape==self.actual_lasts.shape
        assert bool(((lasts>=self.tree.last)&(lasts<self.tree.k)).all())
        self.actual_lasts.copy_(lasts)
        self.allowed.copy_(self.root_columns[None]>lasts[:,None]+1)
        self.allowed[:,0]=True
        self.root_payoff.copy_(self.u[lasts]*(1 if self.tree.actor==1 else -1))

    def normalize(self,z,seat):
        result=super().normalize(z,seat)
        if seat!=self.tree.actor:return result
        root=z[:,self.root_local]*self.allowed[:,:,None];mass=root.sum(1,keepdim=True)
        uniform=self.allowed[:,:,None]/self.allowed.sum(1)[:,None,None]
        result[:,self.root_local]=torch.where(mass>0,root/torch.where(mass>0,mass,1.),uniform)
        return result

    def reset(self,x,y):
        super().reset(x,y)
        self.p[self.tree.actor].copy_(self.normalize(self.reg[self.tree.actor],self.tree.actor))

    def backup(self,p,reaches,seat,leaves,best_response=False,**kw):
        v,q=super().backup(p,reaches,seat,leaves,best_response,**kw)
        factor=reaches[1-seat][:,0]
        if seat!=self.tree.actor:factor=factor*p[self.tree.actor][:,self.root_call_local]
        call=(torch.bmm(self.root_payoff,factor[:,:,None]).squeeze(-1) if seat==0 else
              -torch.bmm(factor[:,None],self.root_payoff).squeeze(1))
        if seat==self.tree.actor:
            q[:,self.root_call_local]=call
            qr=q[:,self.root_local]
            if best_response:v[:,0]=qr.masked_fill(~self.allowed[:,:,None],-torch.inf).amax(1)
            else:v[:,0]=(qr*p[seat][:,self.root_local]).sum(1)
        else:
            child=self.tree.child[self.root_edges[1:]]
            v[:,0]=call+v[:,child].sum(1)
        return v,q


class MixedRootChoiceSearch(sog.SOGSearch):
    def __init__(self,*args,actual_lasts,**kw):
        super().__init__(*args,**kw);self.actual_lasts=actual_lasts
    def solve(self,*args,**kwargs):
        previous=sog.SOGEngine;sog.SOGEngine=partial(MixedRootChoiceEngine,actual_lasts=self.actual_lasts)
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=previous


def matching_extensions(tree,actual_last):
    shift=actual_last-tree.last
    return [m>>shift for n,m in enumerate(tree.masks)
            if m and not (m&((1<<shift)-1)) and m.bit_count()%2==0 and int(tree.degrees[n])>1]
