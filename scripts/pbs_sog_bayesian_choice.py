"""Learn a tiny two-sided Bayesian continuation game, not independent heads.

The current actor may CALL or continue. After continuing, the opponent chooses
one of two learned payoff matrices, separately for each of its private hands.
This is an abstract continuation, not a legal-action abstraction of the game.
Both players' counterfactual values come from the same strategy profile.
"""
import torch
from torch import nn
from scripts import pbs_sog as sog


def normalize_positive(reg):
    mass=reg.sum(1,keepdim=True)
    return torch.where(mass>0,reg/torch.where(mass>0,mass,1.),.5)


def flat_actions(call,matrices,own,other,pa,po,role):
    """Batched [row,own-hand,other-hand] payoff matrices include deal weights."""
    if role==0:
        vc=torch.bmm(call,other[:,:,None]).squeeze(-1)
        cont=sum(torch.bmm(matrices[:,a],(other*po[:,a])[:,:,None]).squeeze(-1) for a in (0,1))
        return torch.stack((vc,cont),1)
    prefix=-torch.bmm((own*pa[:,0])[:,None],call).squeeze(1)
    return torch.stack([prefix-torch.bmm((own*pa[:,1])[:,None],matrices[:,a]).squeeze(1) for a in (0,1)],1)


def solve_flat(call,matrices,own,other,updates):
    """Differentiable alternating CFR+, used only to fit the small model.

    The model's inference-time search includes these decisions explicitly and
    does not invoke this inner fitting solver during each outer CFR update.
    """
    shape=(len(own),2,own.shape[1]);p=[own.new_full(shape,.5) for _ in (0,1)]
    reg=[torch.zeros_like(z) for z in p];sums=[torch.zeros_like(z) for z in p]
    weight=updates*(updates+1)/2
    for i in range(updates):
        sums=[s+(i+1)*z for s,z in zip(sums,p)]
        for role in (0,1):
            q=flat_actions(call,matrices,own,other,*p,role)
            delta=q-q[:,:1];adv=delta-(delta*p[role]).sum(1,keepdim=True)
            reg[role]=(reg[role]+adv).clamp_min(0)
            p[role]=normalize_positive(reg[role])
    return [s/weight for s in sums]


class BayesianMatrixValue(nn.Module):
    baseline_kind='call'
    def __init__(self,d,t,fit_updates=32):
        super().__init__();self.fit_updates=fit_updates;self.register_buffer('deal',d)
        assert torch.allclose(d,d.T) and torch.equal(t,t.transpose(0,1))
        self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        self.correction=nn.Parameter(d.new_zeros(t.shape[-1],2,len(d),len(d)))
        self.register_buffer('call_payoff',self.call_utility*d[None])
        self.register_buffer('future_payoff',d.new_zeros(self.correction.shape))

    @torch.no_grad()
    def prepare(self):
        self.future_payoff.copy_((self.call_utility[:,None]+self.correction).clamp(-1,1)*self.deal[None,None])

    def predict(self,last,x,y,actor,bounded=True):
        u=self.call_utility[last,None]+self.correction[last]
        if bounded:u=u.clamp(-1,1)
        u=u*self.deal[None,None];call=self.call_payoff[last]
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        p=solve_flat(call,u,own,other,self.fit_updates)
        va=(flat_actions(call,u,own,other,*p,0)*p[0]).sum(1)/(other@self.deal.T).clamp_min(1e-30)
        vo=(flat_actions(call,u,own,other,*p,1)*p[1]).sum(1)/(own@self.deal).clamp_min(1e-30)
        return torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)


class BayesianChoiceEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net,**kw):
        super().__init__(tree,d,truth,batch,net=net,**kw)
        last=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        self.groups=[(torch.where(last==c)[0],net.call_payoff[c],net.future_payoff[c]) for c in last.unique().tolist()]
        width=max((len(ids) for ids,_,_ in self.groups),default=0)
        self.padshape=(len(self.groups),width,len(d));self.positions=torch.empty_like(last)
        for g,(ids,_,_) in enumerate(self.groups):self.positions[ids]=g*width+torch.arange(len(ids),device=d.device)
        if len(last):
            self.exact=torch.stack([v for _,v,_ in self.groups]);self.future=torch.stack([v for _,_,v in self.groups])
        shape=(len(last),2,len(d))
        self.inner_p=[d.new_full(shape,.5) for _ in (0,1)]
        self.inner_reg=[torch.zeros_like(p) for p in self.inner_p]
        self.inner_sum=[torch.zeros_like(p) for p in self.inner_p]
        self.updating=False;self.learned=False

    def reset(self,x,y):
        super().reset(x,y)
        for p,r,s in zip(self.inner_p,self.inner_reg,self.inner_sum):p.fill_(.5);r.zero_();s.zero_()

    def inner_average(self):return [normalize_positive(s) for s in self.inner_sum]

    def actions(self,own,other,p,role):
        def pad(x):
            z=x.new_zeros(self.padshape);z.reshape(-1,len(self.d))[self.positions]=x;return z
        def unpad(x):return x.reshape(-1,len(self.d))[self.positions]
        if role==0:
            vc=unpad(torch.bmm(pad(other),self.exact.transpose(1,2)))
            cont=sum(unpad(torch.bmm(pad(other*p[1][:,a]),self.future[:,a].transpose(1,2))) for a in (0,1))
            return torch.stack((vc,cont),1)
        prefix=-unpad(torch.bmm(pad(own*p[0][:,0]),self.exact));advance=pad(own*p[0][:,1])
        return torch.stack([prefix-unpad(torch.bmm(advance,self.future[:,a])) for a in (0,1)],1)

    def leaves(self,reaches,seat):
        if not len(self.tree.boundary):return None
        role=0 if seat==self.tree.actor else 1
        own,other=(reaches[self.tree.actor][:,self.tree.boundary].reshape(-1,len(self.d)),
                   reaches[1-self.tree.actor][:,self.tree.boundary].reshape(-1,len(self.d)))
        if self.updating and seat==0:
            for s,r in enumerate((own,other)):self.inner_sum[s].add_((self.counter+1)*r[:,None]*self.inner_p[s])
        p=self.inner_p if self.updating else self.inner_average();q=self.actions(own,other,p,role)
        value=(q*p[role]).sum(1)
        if self.updating:
            delta=q-q[:,:1];adv=delta-(delta*p[role]).sum(1,keepdim=True)
            adv=torch.where(adv.abs()>8*torch.finfo(q.dtype).eps*q.abs().amax(1,keepdim=True),adv,0.)
            self.inner_reg[role].add_(adv).clamp_min_(0)
            self.inner_p[role].copy_(normalize_positive(self.inner_reg[role]))
        return value.reshape(self.batch,len(self.tree.boundary),len(self.d))

    def step(self,observer=None):
        self.updating=True
        try:return super().step(observer)
        finally:self.updating=False

    @torch.no_grad()
    def inspect(self):
        p=self.average();reach=self.reaches(p,*self.entered(average=True));values=[];br=[]
        for seat in (0,1):
            leaves=self.leaves(reach,seat) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,seat,leaves)[0]);brleaves=leaves
            if len(self.tree.boundary):
                own,other=(reach[self.tree.actor][:,self.tree.boundary].reshape(-1,len(self.d)),
                           reach[1-self.tree.actor][:,self.tree.boundary].reshape(-1,len(self.d)))
                q=self.actions(own,other,self.inner_average(),0 if seat==self.tree.actor else 1)
                brleaves=q.max(1).values.reshape(self.batch,len(self.tree.boundary),len(self.d))
            br.append(self.backup(p,reach,seat,brleaves,best_response=True)[0])
        return p,reach,values,br


class BayesianChoiceSearch(sog.SOGSearch):
    def solve(self,*a,**kw):
        previous=sog.SOGEngine;sog.SOGEngine=BayesianChoiceEngine
        try:return super().solve(*a,**kw)
        finally:sog.SOGEngine=previous
