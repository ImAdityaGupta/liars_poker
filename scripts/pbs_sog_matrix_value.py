"""Restricted learned frontier: one bounded payoff matrix per latest claim.

This cannot represent a general equilibrium value function. It does represent
a fixed zero-sum leaf game, so both counterfactual heads are exactly compatible
and linear in the opponent factor. Seats share an actor-relative matrix.
"""
import torch
from torch import nn
from types import SimpleNamespace
from scripts import pbs_sog as sog
from scripts.pbs_sog_call_search import DirectCallLeaf

class MatrixValue(nn.Module):
    baseline_kind='call'
    def __init__(self,d,t):
        super().__init__();self.register_buffer('deal',d);self.h=len(d)
        assert torch.allclose(d,d.T) and torch.equal(t,t.transpose(0,1)), 'Symmetric hand-size game required'
        self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        self.correction=nn.Parameter(torch.zeros_like(self.call_utility))
        self.register_buffer('call_payoff',self.call_utility*d[None])
    @torch.no_grad()
    def prepare(self):self.call_payoff.copy_((self.call_utility+self.correction).clamp(-1,1)*self.deal[None])
    def predict(self,last,x,y,actor,bounded=True):
        u=self.call_utility[last]+self.correction[last]
        if bounded:u=u.clamp(-1,1)
        u=u*self.deal[None];a=actor[:,None,None]
        p1=torch.where(a==0,u,-u.transpose(1,2))
        v0=torch.bmm(p1,y[:,:,None]).squeeze(-1)/(y@self.deal.T).clamp_min(1e-30)
        v1=-torch.bmm(x[:,None],p1).squeeze(1)/(x@self.deal).clamp_min(1e-30)
        return torch.cat((v0,v1),1)

class MatrixEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net,**kwargs):
        super().__init__(tree,d,truth,batch,net=net,**kwargs)
        # P2's actor-relative utility has transposed private-hand axes.
        payoff=net.call_payoff if tree.actor==0 else net.call_payoff.transpose(1,2)
        self.leaf=DirectCallLeaf(SimpleNamespace(deal=d,call_payoff=payoff),
            tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),tree.actor)
        self.learned=False

class MatrixSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=MatrixEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original


class ChoiceMatrixValue(MatrixValue):
    """A coherent two-action leaf game: exact CALL or a learned fixed matrix.

    Each acting private hand chooses the better action against the opponent
    factor. The other player's values include that same hand-dependent choice.
    This is a restricted approximation, not a model of every continuation.
    """
    def predict(self,last,x,y,actor,bounded=True):
        u=self.call_utility[last]+self.correction[last]
        if bounded:u=u.clamp(-1,1)
        u=u*self.deal[None];exact=self.call_utility[last]*self.deal[None]
        own=torch.where(actor[:,None]==0,x,y);opponent=torch.where(actor[:,None]==0,y,x)
        vc=torch.bmm(exact,opponent[:,:,None]).squeeze(-1)
        vl=torch.bmm(u,opponent[:,:,None]).squeeze(-1)
        choose=(vl>=vc).to(x.dtype)
        va=torch.maximum(vc,vl)/(opponent@self.deal.T).clamp_min(1e-30)
        vo=-(torch.bmm((own*choose)[:,None],u)+torch.bmm((own*(1-choose))[:,None],exact)).squeeze(1)
        vo=vo/(own@self.deal).clamp_min(1e-30)
        return torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)


class ChoiceMatrixLeaf:
    grouped=False
    def __init__(self,net,last,actor):
        self.actor=actor;self.h=len(net.deal)
        self.groups=[(torch.where(last==c)[0],net.call_utility[c]*net.deal,net.call_payoff[c]) for c in last.unique().tolist()]
        width=max((len(ids) for ids,_,_ in self.groups),default=0)
        self.shape=(len(self.groups),width,self.h)
        self.padded=len(self.groups)*width<=2.5*max(1,len(last))
        if self.padded and len(last):
            self.positions=torch.empty_like(last)
            for i,(ids,_,_) in enumerate(self.groups):self.positions[ids]=i*width+torch.arange(len(ids),device=last.device)
            self.exact=torch.stack([u for _,u,_ in self.groups]);self.learned=torch.stack([u for _,_,u in self.groups])
    def value(self,rx,ry,seat):
        own,opponent=(rx,ry) if self.actor==0 else (ry,rx)
        if self.padded and len(own):
            other=own.new_zeros(self.shape);other.reshape(-1,self.h)[self.positions]=opponent
            vc=torch.bmm(other,self.exact.transpose(1,2));vl=torch.bmm(other,self.learned.transpose(1,2))
            if seat==self.actor:out=torch.maximum(vc,vl)
            else:
                a=own.new_zeros(self.shape);a.reshape(-1,self.h)[self.positions]=own
                choose=(vl>=vc).to(own.dtype)
                out=-torch.bmm(a*choose,self.learned)-torch.bmm(a*(1-choose),self.exact)
            return out.reshape(-1,self.h)[self.positions]
        out=torch.empty_like(own)
        for ids,exact,learned in self.groups:
            vc=opponent[ids]@exact.T;vl=opponent[ids]@learned.T
            if seat==self.actor:out[ids]=torch.maximum(vc,vl)
            else:
                choose=(vl>=vc).to(own.dtype)
                out[ids]=-(own[ids]*choose)@learned-(own[ids]*(1-choose))@exact
        return out


class ChoiceMatrixEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net,**kwargs):
        super().__init__(tree,d,truth,batch,net=net,**kwargs)
        self.leaf=ChoiceMatrixLeaf(net,tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),tree.actor)
        self.learned=False


class ChoiceMatrixSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=ChoiceMatrixEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original
