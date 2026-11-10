"""Cheap bounded, zero-sum-preserving head for the compact PBS model."""
import torch
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize


def bounded_heads(v0,v1,m0,m1):
    shift=((v0*m0).sum(-1)+(v1*m1).sum(-1))[:,None]/2
    v0=(v0-shift).clamp(-1,1);v1=(v1-shift).clamp(-1,1)
    correction=((v0*m0).sum(-1)+(v1*m1).sum(-1))[:,None]/2
    scale=1+correction.abs()
    return (v0-correction)/scale,(v1-correction)/scale


class BoundedCompactValue(SharedCompactValue):
    def from_features(self,f,x,y,swap):
        raw=self.trunk(f);m0,m1=self.marginals(x,y)
        v0,v1=bounded_heads(raw[:,:self.h],raw[:,self.h:],m0,m1)
        return torch.where(swap,v1,v0),torch.where(swap,v0,v1)

    def nonterminal(self,last,x,y,actor):
        return self.from_features(*self.features(last,x,y,actor))

    def counterfactual(self,last,raw_x,raw_y,actor):
        x,y=valid_range(raw_x),valid_range(raw_y)
        sx,sy=raw_x.sum(-1,keepdim=True),raw_y.sum(-1,keepdim=True)
        if actor==1:x,y,sx,sy=y,x,sy,sx
        mass0,mass1=y@self.deal.T,x@self.deal
        m0,m1=normalize(x*mass0),normalize(y*mass1)
        f=torch.cat((torch.nn.functional.one_hot(last+1,self.k+1).to(x.dtype),x,y,
            m0@self.hand_summary,m1@self.hand_summary),1)
        raw=self.trunk(f);v0,v1=bounded_heads(raw[:,:self.h],raw[:,self.h:],m0,m1)
        result=(v0*(mass0*sy),v1*(mass1*sx))
        return result if actor==0 else result[::-1]
