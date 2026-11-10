"""Actor-symmetric PBS values with explicit all-claim card features."""
import torch
from torch import nn
from scripts.pbs18_core import normalize


def valid_range(x):
    total=x.sum(-1,keepdim=True)
    return torch.where(total>0,normalize(x),torch.full_like(x,1/x.shape[-1]))


class ValidRangeWrapper(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,last,x,y,actor):
        return self.model(last,valid_range(x),valid_range(y),actor)


class FeatureValueNet(nn.Module):
    def __init__(self,deal,truth,counts,width=512,rich=True):
        super().__init__();self.width=width;self.rich=rich;self.h=len(counts);self.k=truth.shape[-1]
        self.register_buffer('deal',deal);self.register_buffer('truth',truth)
        self.register_buffer('counts',counts)
        size=self.k+1+2*self.h
        if rich:size+=4*self.h+2*self.h*self.k
        self.trunk=nn.Sequential(nn.Linear(size,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2*self.h))

    def marginals(self,x,y):
        return normalize(x*(y@self.deal.T)),normalize(y*(x@self.deal))

    def features(self,last,x,y,actor):
        x=valid_range(x);y=valid_range(y)
        a=actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),),actor)
        swap=(a==1)[:,None]
        x,y=torch.where(swap,y,x),torch.where(swap,x,y)
        fields=[nn.functional.one_hot(last+1,self.k+1).float(),x,y]
        if self.rich:
            # Every possible future claim, conditional on each candidate own hand.
            u=(self.truth*self.deal[:,:,None]).reshape(self.h,-1)
            f0=(y@u).reshape(-1,self.h,self.k)/(y@self.deal.T).clamp_min(1e-30)[:,:,None]
            f1=(x@u).reshape(-1,self.h,self.k)/(x@self.deal).clamp_min(1e-30)[:,:,None]
            fields.extend([x.sqrt(),y.sqrt(),torch.log(x.clamp_min(1e-6))/14,
                           torch.log(y.clamp_min(1e-6))/14,f0.flatten(1),f1.flatten(1)])
        return torch.cat(fields,1),x,y,swap

    def from_features(self,f,x,y,swap):
        raw=self.trunk(f);v0,v1=raw[:,:self.h],raw[:,self.h:]
        m0,m1=self.marginals(x,y)
        shift=((v0*m0).sum(1)+(v1*m1).sum(1))[:,None]/2
        v0,v1=v0-shift,v1-shift
        return torch.where(swap,v1,v0),torch.where(swap,v0,v1)

    def forward(self,last,x,y,actor):
        pred=self.from_features(*self.features(last,x,y,actor))
        x=valid_range(x);y=valid_range(y)
        # Forced final CALL is always exact, including unobserved hand rows.
        u=self.truth[:,:,-1]*self.deal
        a=actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),),actor)
        sign=2*a[:,None]-1
        c0=sign*(2*(y@u.T)/(y@self.deal.T).clamp_min(1e-30)-1)
        c1=-sign*(2*(x@u)/(x@self.deal).clamp_min(1e-30)-1)
        forced=(last==self.k-1)[:,None]
        return tuple(torch.where(forced,c,p) for c,p in zip((c0,c1),pred))


def load_value_model(path,deal,truth,counts):
    from scripts.pbs18_core import ValueNet
    state=torch.load(path,map_location=deal.device,weights_only=True)
    if state.get('architecture')=='features_v2':
        net=FeatureValueNet(deal,truth,counts,width=state['width'],rich=state['rich'])
    else:net=ValueNet(deal,truth,counts,width=state['width'],residual=state['residual'])
    net.to(deal.device);net.load_state_dict(state['model']);net.eval()
    return net
