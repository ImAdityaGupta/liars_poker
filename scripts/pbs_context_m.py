"""Coherent PBS-conditioned payoff experiments, isolated from frozen policies.

Global experts share one mixture across hands. Row experts have a mixture for
each hypothetical acting hand, computed from the entire public PBS, never the
actual deal. Both value heads contract the same bounded effective matrix.
"""
import torch
from torch import nn


class ContextM(nn.Module):
    def __init__(self, deal, truth, base, kind='row2', width=32):
        super().__init__()
        self.kind=kind;self.h=len(deal);self.width=width
        self.k=4 if kind=='global4' else 2
        claims=base.shape[0]
        self.register_buffer('deal',deal)
        self.register_buffer('call_utility',1-2*truth.permute(2,0,1))
        noise=.10*(1-base.abs())[:,None]*torch.randn(claims,self.k,self.h,self.h,device=base.device).tanh()
        noise-=noise.mean(1,keepdim=True)
        self.experts=nn.Parameter((base[:,None]+noise).clamp(-1,1))
        self.context=nn.Linear(2*self.h,width)
        self.claim=nn.Embedding(claims,width)
        if kind=='global4':
            self.head=nn.Linear(width,self.k)
            nn.init.normal_(self.head.weight,std=.02);nn.init.zeros_(self.head.bias)
        else:
            self.hand_weights=nn.Parameter(.02*torch.randn(claims,self.h,width,device=base.device))
            self.hand_bias=nn.Parameter(base.new_zeros(claims,self.h))
        nn.init.normal_(self.claim.weight,std=.02)

    def matrices(self):return self.experts.clamp(-1,1)

    def gate(self,last,own,other):
        own=own/own.sum(-1,keepdim=True).clamp_min(1e-30)
        other=other/other.sum(-1,keepdim=True).clamp_min(1e-30)
        features=torch.log1p(self.h*torch.cat((own,other),-1))
        embedding=self.claim.weight[last] if isinstance(last,int) else self.claim(last)
        hidden=torch.nn.functional.silu(self.context(features)+embedding)
        if self.kind=='global4':return self.head(hidden).softmax(-1)[:,None,:].expand(-1,self.h,-1)
        z=(hidden@self.hand_weights[last].T if isinstance(last,int) else
           torch.bmm(self.hand_weights[last],hidden[:,:,None]).squeeze(-1))+self.hand_bias[last]
        g=z.sigmoid()
        return torch.stack((g,1-g),-1)

    def predict(self,last,x,y,actor,bounded=True,details=False):
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        g=self.gate(last,own,other)
        u=self.matrices()[last]*self.deal[None,None]
        exact=self.call_utility[last]*self.deal
        qc=torch.bmm(exact,other[:,:,None]).squeeze(-1)
        qk=torch.einsum('bkij,bj->bik',u,other)
        qm=(g*qk).sum(-1);choose=(qm>=qc).to(x.dtype)
        mass=other@self.deal.T
        va=torch.maximum(qc,qm)/mass.clamp_min(1e-30)
        vo=-(torch.einsum('bik,bkij->bj',(own*choose)[:,:,None]*g,u)+
              torch.bmm((own*(1-choose))[:,None],exact).squeeze(1))
        vo=vo/(own@self.deal).clamp_min(1e-30)
        result=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
        return (result,qc/mass.clamp_min(1e-30),qm/mass.clamp_min(1e-30)) if details else result

    @torch.no_grad()
    def prepare(self):
        self.call_payoff=self.matrices().mean(1)*self.deal
        self.weighted_experts=self.matrices()*self.deal[None,None]


def continuation_parts(net,last,x,y,actor):
    if isinstance(net,ContextM) or getattr(net,'kind',None)=='potential':return net.predict(last,x,y,actor,details=True)
    pred=net.predict(last,x,y,actor)
    own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
    if hasattr(net,'experts'):
        g=net.gate(last,own,other)[:,None,None];m=net.matrices()[last]
        matrix=g*m[:,0]+(1-g)*m[:,1]
    else:matrix=(net.call_utility+net.correction).clamp(-1,1)[last]
    mass=(other@net.deal.T).clamp_min(1e-30)
    qc=torch.bmm(net.call_utility[last]*net.deal,other[:,:,None]).squeeze(-1)/mass
    qm=torch.bmm(matrix*net.deal,other[:,:,None]).squeeze(-1)/mass
    return pred,qc,qm


def choice_gradient_prediction(net,last,x,y,actor,temperature):
    """Identical hard-choice forward values; experimental smooth backward pass.

    This is a biased fitting surrogate, not a change to the deployed leaf game.
    It exposes the opponent-head dependence on which acting hands choose CALL.
    Both heads receive the same zero-forward-probability perturbation.
    """
    pred,qc,qm=continuation_parts(net,last,x,y,actor)
    if temperature<=0:return pred,qc,qm
    own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
    if isinstance(net,ContextM):
        g=net.gate(last,own,other)
        matrix=(net.matrices()[last]*g.permute(0,2,1)[:,:,:,None]).sum(1)
    elif getattr(net,'kind',None)=='potential':
        lam,a,mu,b=net.coefficients(last,own,other)
        matrix=(1-lam[:,:,None]-mu[:,None])*net.base[last]+a[:,:,None]+b[:,None]
    elif hasattr(net,'experts'):
        g=net.gate(last,own,other)[:,None,None];m=net.matrices()[last]
        matrix=g*m[:,0]+(1-g)*m[:,1]
    else:matrix=(net.call_utility+net.correction).clamp(-1,1)[last]
    soft=((qm-qc)/temperature).sigmoid();delta=soft-soft.detach()
    a=delta*(qm-qc)
    b=-torch.bmm((own*delta)[:,None],(matrix-net.call_utility[last])*net.deal).squeeze(1)/(own@net.deal).clamp_min(1e-30)
    correction=torch.cat((torch.where(actor[:,None]==0,a,b),torch.where(actor[:,None]==0,b,a)),1)
    return pred+correction,qc,qm


@torch.no_grad()
def check_model(net,x,y,last,actor):
    """Independent materialization, posterior zero sum, range scaling, seats."""
    own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
    g=net.gate(last,own,other)
    matrix=(net.matrices()[last]*g.permute(0,2,1)[:,:,:,None]).sum(1)
    assert float(matrix.abs().max())<=1.000001
    mass=other@net.deal.T
    qc=(net.call_utility[last]*net.deal*other[:,None]).sum(-1)
    qm=(matrix*net.deal*other[:,None]).sum(-1)
    p=(qm>=qc).to(x)
    a=torch.maximum(qc,qm)/mass.clamp_min(1e-30)
    v=-((own*p)[:,:,None]*matrix*net.deal+(own*(1-p))[:,:,None]*net.call_utility[last]*net.deal).sum(1)
    v=v/(own@net.deal).clamp_min(1e-30)
    expected=torch.cat((torch.where(actor[:,None]==0,a,v),torch.where(actor[:,None]==0,v,a)),1)
    actual=net.predict(last,x,y,actor)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(net.predict(last,x*3,y*.17,actor),actual,atol=2e-6,rtol=2e-5)
    swapped=net.predict(last,y,x,1-actor).reshape(-1,2,net.h).flip(1).flatten(1)
    torch.testing.assert_close(swapped,actual,atol=2e-6,rtol=2e-5)
    posterior=torch.cat((x*(y@net.deal.T),y*(x@net.deal)),1)
    zero=(actual*posterior).sum(1)/posterior.sum(1).clamp_min(1e-30)
    assert float(zero.abs().max())<2e-6
    return dict(materialization_max_error=float((actual-expected).abs().max()),zero_sum_max=float(zero.abs().max()))


def load_context(path,d,t,c):
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    from scripts.pbs_m_structure import StructuredM
    item=torch.load(path,map_location=d.device,weights_only=False)
    state=item['state'];kind=item['kind']
    if kind=='dense':model=ChoiceMatrixValue(d,t)
    elif kind=='ranges':model=StructuredM(d,t,c,state['base'],'ranges').to(d.device)
    elif kind=='potential':
        from scripts.pbs_potential_m import PotentialM
        model=PotentialM(d,t,c,state['base']).to(d.device)
    else:model=ContextM(d,t,state['experts'].mean(1),kind).to(d.device)
    model.load_state_dict(state);model.eval().requires_grad_(False);model.prepare()
    return model
