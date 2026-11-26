"""Experimental PBS baseline: half immediate CALL, half best action vs CALL.

Only public ranges and the acting player's own hand determine its action.
The policy's values are returned in fixed P1/P2 order. No production search
runtime is switched to this module by importing it.
"""
import torch
from scripts.pbs_representation import RepresentationValue
from scripts.pbs18_value_v2 import valid_range


def best_action_then_call(deal, call, last, x, y, actor):
    """One public root, batched beliefs; CALL remains a legal first action."""
    if last < 0:
        raise ValueError('This leaf baseline requires an existing claim.')
    # Canonical first axis is acting player's hand. Swap both chance and payoff
    # axes for P2; this also works with unequal hand counts.
    if actor == 1:
        deal,call,x,y=deal.T,call.transpose(1,2),y,x
    u=torch.cat((call[last:last+1],-call[last+1:]),0)
    m0,m1=y@deal.T,x@deal
    action_values=torch.einsum('bj,aij->bai',y,u)/m0[:,None].clamp_min(1e-30)
    choice=action_values.argmax(1)
    policy=torch.zeros_like(action_values).scatter_(1,choice[:,None],1)
    v0=(policy*action_values).sum(1)
    v1=-torch.einsum('bi,bai,aij->bj',x,policy,u)/m1.clamp_min(1e-30)
    return (v0,v1) if actor==0 else (v1,v0)


def grouped_best_action_then_call(deal,call,last,x,y,actor):
    x,y=valid_range(x),valid_range(y)
    actor=torch.as_tensor(actor,device=x.device).long().expand(len(x))
    result=(torch.empty_like(x),torch.empty_like(y))
    keys=2*last+actor
    for key in keys.unique().tolist():
        ix=torch.where(keys==key)[0]
        values=best_action_then_call(deal,call,key//2,x[ix],y[ix],key%2)
        for s in (0,1):result[s][ix]=values[s]
    return result


class HalfCallValue(RepresentationValue):
    """Both arms share features/parameters; only the residual offset differs."""
    def __init__(self,d,t,c,offset='half',kind='augmented_density',width=512):
        super().__init__(d,t,c,kind=kind,baseline='call',width=width)
        if offset not in ('call','half'):raise ValueError(offset)
        if not isinstance(self.trunk,torch.nn.Sequential):
            raise ValueError('The matched screen uses the existing dense trunk.')
        self.offset=offset;self.base_inputs=self.input_size
        self.input_size+=2*self.h
        self.trunk[0]=torch.nn.Linear(self.input_size,width,device=d.device,dtype=d.dtype)

    def features(self,last,x,y,actor):
        base,x,y,unused=super().features(last,x,y,actor)
        one=grouped_best_action_then_call(self.deal,self.call_payoff,last,x,y,actor)
        mixture=.5*(base[:,-2*self.h:]+torch.cat(one,1))
        return torch.cat((base,mixture),1),x,y,unused

    def from_cached(self,f,m0,m1):
        baseline=f[:,-2*self.h:] if self.offset=='half' else f[:,self.base_inputs-2*self.h:self.base_inputs]
        return self.compose(self.trunk(f),baseline[:,:self.h],baseline[:,self.h:],m0,m1)

    def from_features(self,f,x,y,unused):
        return self.from_cached(f,*self.marginals(x,y))

    def config(self):
        return dict(kind=self.kind,width=self.width,offset=self.offset,alpha=.5)
