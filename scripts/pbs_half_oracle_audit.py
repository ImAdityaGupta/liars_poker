"""Isolated oracle modes for auditing the modified CFR-AVG shortcut.

`average_exact` selects the one-action continuation at average beliefs but
scores that frozen continuation against the CURRENT counterfactual factors.
No finite difference, neural approximation, private hand leakage, or clipping
of effective leaf utilities is involved. Production engines are unchanged.
"""
import torch
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from scripts.pbs18_value_v2 import valid_range


def score_half_choice(stencil,average_opponent,current_own,current_opponent,need=None):
    """Choose with average beliefs, contract frozen action with current factors.

    Canonical actor-first hand order; outputs are counterfactual values. `need`
    selects the updated seat and avoids the unused matrix contraction.
    """
    opp=valid_range(average_opponent)
    q=(opp[None]@stencil.call.transpose(1,2)).transpose(0,1)*stencil.sign
    choice=q.masked_fill(~stencil.legal,-torch.inf).argmax(1)
    own_value=other_value=None
    if need in (None,0):
        current=(current_opponent[None]@stencil.call.transpose(1,2)).transpose(0,1)*stencil.sign
        chosen=current.gather(1,choice[:,None]).squeeze(1)
        forced=current.gather(1,stencil.last[:,None,None].expand(-1,1,current.shape[-1])).squeeze(1)
        own_value=.5*(forced+chosen)
    if need in (None,1):
        weights=torch.zeros_like(q).scatter_(1,choice[:,None],current_own[:,None])*stencil.sign
        other=-(weights.flatten(1)@stencil.flat)
        callweights=torch.zeros_like(q).scatter_(1,stencil.last[:,None,None].expand(-1,1,q.shape[-1]),current_own[:,None])
        othercall=-(callweights.flatten(1)@stencil.flat)
        other_value=.5*(othercall+other)
    return own_value,other_value


class HalfOracleEngine(SimpleLeafEngine):
    def __init__(self,*args,oracle_mode='average_exact',**kw):
        self.oracle_mode=oracle_mode
        super().__init__(*args,mode='half',**kw)

    def step(self):
        if self.oracle_mode=='modified_linear_regret':
            discount=self.counter/(self.counter+1)
            self.reg0.mul_(discount);self.reg1.mul_(discount)
        return super().step()

    def leaf_values(self,ranges,need):
        if not self.correcting or self.oracle_mode.startswith('modified'):
            return super().leaf_values(ranges,need)
        if self.oracle_mode=='current':return self.direct_values(ranges,need)
        assert self.oracle_mode=='average_exact'
        p0,p1=self.averages[self.phase]
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        ax=(x[:,None]*p0[:,1:])[:,self.ni].reshape(-1,self.h)
        ay=(y[:,None]*p1[:,self.ni,self.nj]).reshape(-1,self.h)
        vx,vy=ranges if self.a==0 else ranges[::-1]
        needed=None if need is None else (0 if need==self.a else 1)
        result=[torch.zeros_like(vx),torch.zeros_like(vy)]
        for sl,stencil in self.stencils:
            # The maximizing hand knows only its own cards and the public
            # opponent factor. There is no optimization per joint deal.
            values=score_half_choice(stencil,ay[sl],vx[sl],vy[sl],needed)
            for seat in (0,1):
                if values[seat] is not None:result[seat][sl]=values[seat]
        return tuple(result) if self.a==0 else tuple(result[::-1])
