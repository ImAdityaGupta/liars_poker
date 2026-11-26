"""Isolated simultaneous-update SoG experiment; unchanged default solver.

Both players see the same pre-update strategy/ranges. A leaf forward supplies
both value heads, so the second player's update reuses the same prediction.
"""
import torch
from scripts import pbs_sog as sog

class PairProxy:
    def __init__(self,net):self.net=net;self.last_values=None
    def __getattr__(self,name):return getattr(self.net,name)
    def compose(self,*args):
        self.last_values=self.net.compose(*args);return self.last_values

class PairLeaf(sog.BatchedSOGLeaf):
    def __init__(self,net,*args,**kw):
        self.proxy=PairProxy(net);super().__init__(self.proxy,*args,**kw);self.other=None
    def value(self,rx,ry,seat):
        if seat==0:
            self.slot=0;v=super().value(rx,ry,0)
            self.other=self.proxy.last_values[1]*(rx@self.net.deal)
            return v
        if self.other is None:raise RuntimeError('The paired leaf must be queried for P1 before P2')
        return self.other

class SimultaneousEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net=None,**kw):
        super().__init__(tree,d,truth,batch,net=net,**kw)
        if net is not None:
            last=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
            self.leaf=PairLeaf(net,last,tree.actor,kw.get('leaf_chunk',16384))

    def step(self,observer=None):
        tr=self.tree;weight=self.counter+1;roots=self.entered()
        reaches=self.reaches(self.p,*self.ones)
        for s in (0,1):
            factor=self.gadget_p[:,1,None,:] if self.protected is not None and s!=self.protected else 1.
            self.sums[s].add_(weight*reaches[s][:,tr.parents[s]]*self.p[s]*factor)
            reaches[s].mul_(roots[s][:,None])
        self.gadget_sum.add_(weight*self.gadget_p)
        gadget_values=None
        for seat in (0,1):
            leaves=self.leaves(reaches,seat) if len(tr.boundary) else None
            values,q=self.backup(self.p,reaches,seat,leaves)
            self.value_sum[seat].add_(weight*values[:,0])
            if self.protected is not None and seat!=self.protected:gadget_values=values[:,0]
            delta=q-q[:,tr.anchor[seat]]
            z=q.new_zeros(self.batch,len(tr.decision_nodes[seat]),self.hands[seat])
            z.index_add_(1,tr.decision_parent[seat],delta*self.p[seat])
            mass=torch.zeros_like(z);mass.index_add_(1,tr.decision_parent[seat],self.p[seat])
            advantage=delta-(z/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,tr.decision_parent[seat]]
            scale=torch.zeros_like(z)
            scale.scatter_reduce_(1,tr.decision_parent[seat][None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
            advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:,tr.decision_parent[seat]],advantage,0.)
            self.reg[seat].add_(advantage).clamp_min_(0)
        # Neither policy nor the gadget changes before BOTH backups complete.
        if self.protected is not None:
            compat=self.base[self.protected]@(self.d if self.protected==0 else self.d.T)
            gq=torch.stack((self.optout*compat,gadget_values),1)
            delta=gq-gq[:,:1]
            advantage=delta-(delta*self.gadget_p).sum(1,keepdim=True)/self.gadget_p.sum(1,keepdim=True)
            advantage=torch.where(advantage.abs()>8*torch.finfo(gq.dtype).eps*gq.abs().amax(1,keepdim=True),advantage,0.)
            self.gadget_reg.add_(advantage).clamp_min_(0)
            total=self.gadget_reg.sum(1,keepdim=True)
            self.gadget_p.copy_(torch.where(total>0,self.gadget_reg/total.clamp_min(1e-30),.5))
        for s in (0,1):self.p[s].copy_(self.normalize(self.reg[s],s))
        self.counter.add_(1)

class SimultaneousSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        old=sog.SOGEngine;sog.SOGEngine=SimultaneousEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=old
