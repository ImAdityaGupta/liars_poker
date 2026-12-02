"""Bounded row/column adjustments to one frozen matrix, conditioned on PBS.

M_ij = (1-lambda_i-mu_j) base_ij + a_i + b_j,
|a_i| <= lambda_i <= .5 and |b_j| <= mu_j <= .5.
Both heads contract the same matrix, without constructing one per PBS.
"""
import torch
from torch import nn
from scripts.pbs_m_structure import features


class PotentialM(nn.Module):
    kind='potential'
    def __init__(self,d,t,c,base,width=32):
        super().__init__();self.h=len(d)
        self.register_buffer('deal',d);self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        self.register_buffer('base',base.clamp(-1,1))
        self.register_buffer('hand_features',features(c))
        self.encoder=nn.Linear(2*self.h,width);self.claim=nn.Embedding(len(base),width)
        self.hand=nn.Linear(self.hand_features.shape[1],width,bias=False)
        self.head=nn.Linear(width,4*width);self.bias=nn.Parameter(base.new_tensor([-4.,0.,-4.,0.]))
        self.width=width
        nn.init.normal_(self.head.weight,std=.01);nn.init.zeros_(self.head.bias)

    def coefficients(self,last,own,other):
        own=own/own.sum(-1,keepdim=True).clamp_min(1e-30)
        other=other/other.sum(-1,keepdim=True).clamp_min(1e-30)
        embedding=self.claim.weight[last] if isinstance(last,int) else self.claim(last)
        z=torch.nn.functional.silu(self.encoder(torch.log1p(self.h*torch.cat((own,other),-1)))+embedding)
        z=self.head(z).reshape(-1,4,self.width)
        params=torch.einsum('bkw,hw->bhk',z,self.hand(self.hand_features))/self.width**.5+self.bias
        lam=.5*params[:,:,0].sigmoid();mu=.5*params[:,:,2].sigmoid()
        return lam,lam*params[:,:,1].tanh(),mu,mu*params[:,:,3].tanh()

    def predict(self,last,x,y,actor,bounded=True,details=False):
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        lam,a,mu,b=self.coefficients(last,own,other)
        u=self.base[last]*self.deal;exact=self.call_utility[last]*self.deal
        mass=other@self.deal.T
        qc=torch.bmm(exact,other[:,:,None]).squeeze(-1)
        qm=(1-lam)*torch.bmm(u,other[:,:,None]).squeeze(-1)
        qm-=torch.bmm(u,(other*mu)[:,:,None]).squeeze(-1)
        qm+=a*mass+(other*b)@self.deal.T
        choose=(qm>=qc).to(x);w=own*choose
        other_value=(torch.bmm((w*(1-lam))[:,None],u).squeeze(1)
            -mu*torch.bmm(w[:,None],u).squeeze(1)+(w*a)@self.deal+b*(w@self.deal)
            +torch.bmm((own*(1-choose))[:,None],exact).squeeze(1))
        va=torch.maximum(qc,qm)/mass.clamp_min(1e-30)
        vo=-other_value/(own@self.deal).clamp_min(1e-30)
        result=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
        return (result,qc/mass.clamp_min(1e-30),qm/mass.clamp_min(1e-30)) if details else result

    def matrices(self):return self.base[:,None]

    @torch.no_grad()
    def prepare(self):self.call_payoff=self.base*self.deal

    @torch.no_grad()
    def check(self,last,x,y,actor):
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        lam,a,mu,b=self.coefficients(last,own,other)
        m=(1-lam[:,:,None]-mu[:,None])*self.base[last]+a[:,:,None]+b[:,None]
        assert float(m.abs().max())<=1.000001
        qc=(self.call_utility[last]*self.deal*other[:,None]).sum(-1)
        qm=(m*self.deal*other[:,None]).sum(-1);p=(qm>=qc).to(x)
        va=torch.maximum(qc,qm)/(other@self.deal.T).clamp_min(1e-30)
        vo=-((own*p)[:,:,None]*m*self.deal+(own*(1-p))[:,:,None]*self.call_utility[last]*self.deal).sum(1)/(own@self.deal).clamp_min(1e-30)
        expected=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
        actual=self.predict(last,x,y,actor)
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
        torch.testing.assert_close(actual,self.predict(last,x*2,y*.13,actor),atol=3e-6,rtol=2e-5)
        weights=torch.cat((x*(y@self.deal.T),y*(x@self.deal)),1)
        zero=(actual*weights).sum(1)/weights.sum(1).clamp_min(1e-30)
        assert float(zero.abs().max())<3e-6
        return dict(materialized_error=float((actual-expected).abs().max()),zero_sum_error=float(zero.abs().max()))
