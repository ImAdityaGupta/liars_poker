"""Fixed global P1/P2 features. Only the learned residual may be cached."""
import torch
from scripts.pbs_pipeline_research import ResearchValue
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize


class SeatValue(ResearchValue):
    def __init__(self,d,t,c,width=512):
        super().__init__(d,t,c,variant='all',width=width,head='residual')
        self.input_size-=2*self.h
        self.input_size+=2
        self.trunk[0]=torch.nn.Linear(self.input_size,width,device=d.device,dtype=d.dtype)

    def call_values(self,last,x,y,actor,masses=None):
        mass0,mass1=masses if masses is not None else (y@self.deal.T,x@self.deal)
        # Small training minibatches only. Search uses grouped matrices.
        u=self.call_payoff[last.clamp_min(0)]
        a=torch.as_tensor(actor,device=x.device).expand(len(x))
        sign=(1-2*a).to(x.dtype)[:,None]*(last>=0)[:,None]
        return (sign*torch.bmm(u,y[:,:,None]).squeeze(-1)/mass0.clamp_min(1e-30),
                -sign*torch.bmm(x[:,None,:],u).squeeze(1)/mass1.clamp_min(1e-30))

    def feature_parts(self,last,x,y,actor,m0,m1,c0,c1):
        a=(actor.to(device=x.device,dtype=torch.long).expand(len(x)) if torch.is_tensor(actor)
           else torch.full((len(x),),actor,device=x.device,dtype=torch.long))
        return torch.cat((torch.nn.functional.one_hot(last+1,self.k+1).to(x.dtype),
            torch.nn.functional.one_hot(a,2).to(x.dtype),x,y,m0@self.hand_summary,m1@self.hand_summary,m0,m1,c0,c1),1)

    def features(self,last,x,y,actor):
        x,y=valid_range(x),valid_range(y)
        masses=y@self.deal.T,x@self.deal
        m0,m1=normalize(x*masses[0]),normalize(y*masses[1])
        c0,c1=self.call_values(last,x,y,actor,masses)
        f=self.feature_parts(last,x,y,actor,m0,m1,c0,c1)
        return f,x,y,torch.zeros((len(x),1),device=x.device,dtype=torch.bool)

    def from_features(self,f,x,y,unused):
        return self.project(self.raw_from_features(f),*self.marginals(x,y))

    def counterfactual(self,last,raw_x,raw_y,actor):
        v=self.nonterminal(last,raw_x,raw_y,actor)
        return v[0]*(raw_y@self.deal.T),v[1]*(raw_x@self.deal)


class LeafService:
    """Group by public last claim, chunk network work; no [leaves,H,H] array.

    The matrix operations, exact CALL and projection always use fresh beliefs.
    Cache contains only trunk residuals, and is invalidated on every solve.
    """
    def __init__(self,net,last,actor,chunk=4096):
        self.net,self.last,self.actor,self.chunk=net,last,actor,chunk
        self.groups=[(torch.where(last==c)[0],net.call_payoff[c]) for c in sorted(set(last.tolist()))]
        self.cache={}

    def clear(self):self.cache.clear()

    def __call__(self,raw_x,raw_y,slot=0,refresh=True):
        net=self.net;x,y=valid_range(raw_x),valid_range(raw_y)
        mass0,mass1=y@net.deal.T,x@net.deal
        m0,m1=normalize(x*mass0),normalize(y*mass1)
        c0,c1=torch.empty_like(x),torch.empty_like(y)
        sign=1-2*self.actor
        for ids,u in self.groups:
            c0[ids]=sign*(y[ids]@u.T)/mass0[ids].clamp_min(1e-30)
            c1[ids]=-sign*(x[ids]@u)/mass1[ids].clamp_min(1e-30)
        if refresh or slot not in self.cache:
            residual=torch.empty((len(x),2*net.h),device=x.device,dtype=x.dtype)
            for begin in range(0,len(x),self.chunk):
                s=slice(begin,begin+self.chunk)
                f=net.feature_parts(self.last[s],x[s],y[s],self.actor,m0[s],m1[s],c0[s],c1[s])
                residual[s]=net.trunk(f)
            self.cache[slot]=residual
        raw=self.cache[slot]+torch.cat((c0,c1),1)
        v0,v1=net.project(raw,m0,m1)
        return v0*(raw_y@net.deal.T),v1*(raw_x@net.deal)
