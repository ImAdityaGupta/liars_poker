"""Fixed-seat PBS alternatives. Full ranges are retained in every candidate."""
import torch
from torch import nn
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs55_bounded_value import bounded_heads
from scripts.pbs18_core import normalize
from liars_poker.env import rules_for_spec
from scripts.pbs55_runtime import SPEC


def descriptors(c):
    rules=rules_for_spec(SPEC);device=c.device;dtype=c.dtype;k=len(rules.claims)
    req=torch.zeros(k+1,6,device=device,dtype=dtype)
    cat=torch.zeros(k+1,6,device=device,dtype=dtype)
    categories={(1,):0,(2,):1,(2,2):2,(3,):3,(2,3):4,(4,):5}
    for last in range(k):
        needs=list(rules.claim_requirements(last))
        for rank,n in needs:req[last+1,rank-1]=n
        cat[last+1,categories[tuple(sorted(n for _,n in needs))]]=1
    missing=(req[:,None]-c[None]).clamp_min(0)
    supplied=torch.minimum(req[:,None],c[None])
    hist=torch.nn.functional.one_hot(missing.sum(-1).long(),6).to(dtype)
    moments=torch.stack([c[:,i]*c[:,j]/16 for i in range(6) for j in range(i,6)],1)
    hand=torch.cat((c/4,torch.nn.functional.one_hot(c.long(),5).flatten(1).to(dtype),
                    (c>=2).sum(1,keepdim=True)/2,(c>=3).sum(1,keepdim=True),
                    (c==4).sum(1,keepdim=True)),1)
    hand=torch.cat((hand[None].expand(k+1,-1,-1),missing/4,supplied/4),-1)
    return req/4,cat,missing/4,hist,moments,hand


class SharedHandDecoder(nn.Module):
    """One context per PBS; hand and seat identities are explicit, never swapped."""
    def __init__(self,input_size,h,k,hand_features,mean=False,width=512,hidden=32,deep=False,conditional=0):
        super().__init__();self.h=h;self.k=k;self.mean=mean
        self.register_buffer('hand_features',hand_features)
        self.register_buffer('seat_ids',hand_features.new_tensor([0.,1.]))
        self.conditional=conditional
        layers=[nn.Linear(input_size-2*h*conditional,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU()]
        if deep:layers.extend((nn.Linear(width,width),nn.SiLU()))
        self.context=nn.Sequential(*layers,nn.Linear(width,2*hidden+int(mean)))
        self.hand=nn.Linear(hand_features.shape[-1],hidden,bias=False)
        self.local=nn.Linear(4+conditional,hidden,bias=False)
        self.out=nn.Sequential(nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1)) if deep else nn.Linear(hidden,1)
        self.hidden=hidden
        final=self.out[-1] if deep else self.out
        nn.init.zeros_(final.weight);nn.init.zeros_(final.bias)
        if mean:
            nn.init.zeros_(self.context[-1].weight[-1:]);nn.init.zeros_(self.context[-1].bias[-1:])

    def forward(self,f):
        n=len(f);h=self.h;start=self.k+3;mp=start+2*h+54
        last=f[:,:self.k+1].argmax(1)
        context_f=torch.cat((f[:,:-2*h*(1+self.conditional)],f[:,-2*h:]),1) if self.conditional else f
        ctx=self.context(context_f)
        hand=self.hand(self.hand_features)[last]
        own=torch.stack((f[:,start:start+h],f[:,start+h:start+2*h]),1)
        marginal=torch.stack((f[:,mp:mp+h],f[:,mp+h:mp+2*h]),1)
        baseline=f[:,-2*h:].reshape(n,2,h)
        # Log features here deliberately absent; likelihoods and posteriors
        # have different semantics and both remain explicit.
        seat=self.seat_ids[None,:,None].expand(n,-1,h)
        local=torch.stack((own,marginal,baseline,seat),-1)
        if self.conditional:
            conditional=f[:,-2*h*(1+self.conditional):-2*h].reshape(n,2,h,self.conditional)
            local=torch.cat((local,conditional),-1)
        z=ctx[:,:2*self.hidden].reshape(n,2,1,self.hidden)+hand[:,None]+self.local(local)
        raw=self.out(torch.nn.functional.silu(z)).reshape(n,2*h)
        return torch.cat((raw,ctx[:,-1:]),1) if self.mean else raw


class RepresentationValue(SeatValue):
    def __init__(self,d,t,c,kind='structured',baseline='call',width=512):
        super().__init__(d,t,c,width=width)
        self.kind=kind;self.baseline_kind=baseline;self.width=width
        self.structured=kind in ('structured','shared','shared_deep','mean','shared_mean','structured_scaled','structured_density','policy_dual','augmented_density','conditional_shared','augmented_conditional')
        self.conditional=kind in ('conditional_shared','augmented_conditional')
        self.extra_call=kind=='policy_dual'
        self.extra_density=kind=='augmented_density'
        self.mean_head=kind in ('mean','shared_mean')
        self.raw_width=2*self.h+int(self.mean_head)
        req,cat,missing,hist,moments,hand=descriptors(c)
        for name,value in [('requirements',req),('categories',cat),('missing',missing),
                           ('missing_hist',hist),('moments',moments)]:self.register_buffer(name,value)
        self.extra=78 if self.structured else 0
        self.extra+=2*self.h if self.extra_call else 0
        self.extra+=4*self.h if self.extra_density else 0
        self.extra+=18*self.h if self.conditional else 0
        if self.conditional:
            # E[opponent descriptors | each possible own hand, public range].
            # All hands are evaluated; no actual hidden opponent hand is used.
            ff=torch.cat((c/4,self.hand_summary[:,-3:]),1)
            self.register_buffer('conditional0',(d.T[:,:,None]*ff[:,None,:]).reshape(self.h,-1))
            self.register_buffer('conditional1',(d[:,:,None]*ff[:,None,:]).reshape(self.h,-1))
        self.input_size+=self.extra
        if kind in ('shared','shared_mean','shared_deep','conditional_shared'):
            self.trunk=SharedHandDecoder(self.input_size,self.h,self.k,hand,self.mean_head,width,
                hidden=64 if kind=='shared_deep' else 32,deep=kind=='shared_deep',conditional=9 if self.conditional else 0)
        else:
            self.trunk=nn.Sequential(nn.Linear(self.input_size,width),nn.SiLU(),
                nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                nn.Linear(width,self.raw_width))
            nn.init.zeros_(self.trunk[-1].weight);nn.init.zeros_(self.trunk[-1].bias)
        self.trunk.to(device=d.device,dtype=d.dtype)
        if baseline=='policy':
            payoff=d.new_zeros((2,self.k+1,self.h,self.h))
            payoff[0,1:]=self.call_payoff;payoff[1,1:]=-self.call_payoff
            self.register_buffer('baseline_payoff',payoff)
        elif baseline!='call':raise ValueError(baseline)

    def config(self):return dict(kind=self.kind,baseline=self.baseline_kind,width=self.width)

    def feature_parts(self,last,x,y,actor,m0,m1,c0,c1,exact_call=None):
        base=super().feature_parts(last,x,y,actor,m0,m1,c0,c1)
        if self.kind in ('scaled','pow2_scaled','structured_scaled','density','structured_density'):
            # Input preconditioning only: the true ranges used by masses and
            # projection are unchanged. These transforms retain all information.
            start=self.k+3;mp=start+2*self.h+54
            scale=1<<(self.h-1).bit_length() if self.kind=='pow2_scaled' else self.h
            transform=(lambda z:torch.log1p(self.h*z)) if 'density' in self.kind else (lambda z:scale*z)
            base=torch.cat((base[:,:start],transform(base[:,start:start+2*self.h]),
                base[:,start+2*self.h:mp],transform(base[:,mp:mp+2*self.h]),base[:,mp+2*self.h:]),1)
        if not self.structured:return base
        ix=last+1
        hist=self.missing_hist[ix];missing=self.missing[ix]
        extra=torch.cat((self.requirements[ix],self.categories[ix],
            torch.bmm(m0[:,None],hist).squeeze(1),torch.bmm(m1[:,None],hist).squeeze(1),
            torch.bmm(m0[:,None],missing).squeeze(1),torch.bmm(m1[:,None],missing).squeeze(1),
            m0@self.moments,m1@self.moments),1)
        if self.extra_call:
            if exact_call is None:exact_call=super().call_values(last,x,y,actor)
            extra=torch.cat((extra,*exact_call),1)
        if self.extra_density:extra=torch.cat((extra,torch.log1p(self.h*x),torch.log1p(self.h*y),
            torch.log1p(self.h*m0),torch.log1p(self.h*m1)),1)
        if self.conditional:
            q0=(y@self.conditional0).reshape(-1,self.h,9)/(y@self.deal.T).clamp_min(1e-30)[:,:,None]
            q1=(x@self.conditional1).reshape(-1,self.h,9)/(x@self.deal).clamp_min(1e-30)[:,:,None]
            extra=torch.cat((extra,q0.flatten(1),q1.flatten(1)),1)
        return torch.cat((base[:,:-2*self.h],extra,base[:,-2*self.h:]),1)

    def call_values(self,last,x,y,actor,masses=None):
        if self.baseline_kind=='call':return super().call_values(last,x,y,actor,masses)
        mass0,mass1=masses if masses is not None else (y@self.deal.T,x@self.deal)
        actor=torch.as_tensor(actor,device=x.device).long().expand(len(x))
        u=self.baseline_payoff[actor,last+1]
        return (torch.bmm(u,y[:,:,None]).squeeze(-1)/mass0.clamp_min(1e-30),
                -torch.bmm(x[:,None],u).squeeze(1)/mass1.clamp_min(1e-30))

    def compose(self,residual,b0,b1,m0,m1):
        a,b=residual[:,:self.h],residual[:,self.h:2*self.h]
        if self.mean_head:
            v=residual[:,-1:]
            a=v+a-(a*m0).sum(1,keepdim=True)
            b=-v+b-(b*m1).sum(1,keepdim=True)
        if self.kind=='rational':
            # Avoid a hard clip for interior baselines. At an exact +/-1
            # baseline, outward residuals still saturate. At zero this exactly
            # reproduces the baseline; the residual remains signed.
            a=(b0+a)/(1+a.abs());b=(b1+b)/(1+b.abs())
            shift=((a*m0).sum(1)+(b*m1).sum(1))[:,None]/2
            return (a-shift)/(1+shift.abs()),(b-shift)/(1+shift.abs())
        return bounded_heads(b0+a,b1+b,m0,m1)

    def from_features(self,f,x,y,unused):
        m0,m1=self.marginals(x,y)
        return self.compose(self.trunk(f),f[:,-2*self.h:-self.h],f[:,-self.h:],m0,m1)


def make_model(d,t,c,config,state=None):
    net=RepresentationValue(d,t,c,**config).to(d.device)
    if state is not None:
        full=set(net.state_dict());compact=set(dict(net.named_parameters()))
        if net.baseline_kind=='policy':compact.add('baseline_payoff')
        if set(state)==full:net.load_state_dict(state)
        elif set(state)==compact:
            result=net.load_state_dict(state,strict=False)
            assert set(result.missing_keys)==full-compact and not result.unexpected_keys
        else:raise ValueError('Model state does not match full or validated compact format')
    return net


def compact_state(net):
    """Store learned parameters and any nontrivial baseline; rebuild game buffers."""
    state={name:p.detach() for name,p in net.named_parameters()}
    if net.baseline_kind=='policy':state['baseline_payoff']=net.baseline_payoff.detach()
    return state
