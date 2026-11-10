"""Research probe: values at internal public nodes of an averaged local solve.

These are one-action policy-evaluation labels, NOT automatically equilibrium
targets. Validate against a fresh child solve before considering them for replay.
"""
import torch
from scripts.pbs_leaf_refresh import RefreshEngine
from scripts.pbs_pipeline_runtime import ResearchRefreshEngine
from scripts.pbs18_value_v2 import valid_range


class AveragePolicyMixin:
    def __init__(self,tree,net,batch,*args,**kw):
        n,h=tree.remaining,tree.h
        self.sum0=tree.d.new_zeros((batch,n+1,h))
        self.sum1=tree.d.new_zeros((batch,n,n,h))
        super().__init__(tree,net,batch,*args,**kw)

    def reset(self):
        super().reset();self.sum0.zero_();self.sum1.zero_()

    def step(self):
        super().step()
        # Each player acts once in this local tree; its own pre-decision reach
        # is constant across iterates, so this IS its reach-weighted average.
        self.sum0.add_(self.counter*self.p0);self.sum1.add_(self.counter*self.p1)

    @torch.no_grad()
    def child_targets(self):
        denominator=self.counter*(self.counter+1)/2
        p0,p1=self.sum0/denominator,self.sum1/denominator
        self.p0.copy_(p0);self.p1.copy_(p1);self.refresh_now=True
        q0,q1,_=self.backup()
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        first=x[:,None]*p0[:,1:]
        ma=self.root_mass[self.a][:,None]
        mb=first@self.d
        va=q0[:,1:]/ma.clamp_min(1e-30)
        vb=(q1*p1).sum(2)/mb.clamp_min(1e-30)
        reach=(first*(y@self.d.T)[:,None]).sum(2)
        reach/=((x*(y@self.d.T)).sum(1)[:,None]).clamp_min(1e-30)
        actor_x,actor_y=valid_range(first),y[:,None].expand_as(first)
        xx,yy=(actor_x,actor_y) if self.a==0 else (actor_y,actor_x)
        v0,v1=(va,vb) if self.a==0 else (vb,va)
        last=(torch.arange(self.n,device=x.device)+self.tree.last+1)[None].expand(len(x),-1)
        return dict(last=last,actor=torch.full_like(last,self.b),x=xx,y=yy,
                    v0=v0,v1=v1,reach=reach,averaged_policy=self.pack(p0,p1))


class AveragedBaseEngine(AveragePolicyMixin,RefreshEngine):pass
class AveragedResearchEngine(AveragePolicyMixin,ResearchRefreshEngine):pass
