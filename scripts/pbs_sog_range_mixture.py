"""Isolated previous-opponent-range mixture for the resolving gadget.

The unnormalized entering factor is alpha * gadget_follow * uniform +
(1-alpha) * previous_opponent_factor. Keep that same realization factor in
the opponent's policy averaging. This changes the auxiliary objective; it is
not advertised as an exact full-game safety certificate with learned leaves.
"""
from functools import partial
from types import SimpleNamespace
import torch
from scripts import pbs_sog as sog
from scripts.pbs_sog_call_search import DirectCallLeaf
from scripts.pbs18_value_v2 import valid_range


class RangeMixtureEngine(sog.SOGEngine):
    def __init__(self,*args,alpha=.5,prior=None,direct_call=False,bound_mode='frozen_br',**kwargs):
        super().__init__(*args,**kwargs);self.alpha=alpha
        self.bound_mode=bound_mode;self.collect_nodes=False
        self.node_value_sum=([self.d.new_zeros(self.batch,self.tree.n,h) for h in self.hands]
                             if bound_mode=='mean_cf' else None)
        self.prior=None if prior is None else valid_range(prior).clone()
        if direct_call:
            self.leaf=DirectCallLeaf(kwargs['net'],self.tree.lasts[self.tree.boundary].expand(self.batch,-1).reshape(-1),self.tree.actor)
            self.learned=False
        if self.protected is not None and alpha!=1:
            assert self.prior is not None

    def reset(self,x,y):
        super().reset(x,y)
        if self.node_value_sum is not None:
            for z in self.node_value_sum:z.zero_()

    def backup(self,p,reaches,seat,leaves,best_response=False,**kwargs):
        result=super().backup(p,reaches,seat,leaves,best_response,**kwargs)
        if self.collect_nodes and self.node_value_sum is not None and not best_response and seat==0:
            # Both summary heads must describe the same pre-update profile as
            # the accumulated policy. The ordinary alternating P2 backup has
            # already changed P1, which is a different profile at rare nodes.
            self.node_value_sum[0].add_((self.counter+1)*result[0])
            other=None
            if len(self.tree.boundary):
                rx,ry=(r[:,self.tree.boundary].reshape(-1,r.shape[-1]) for r in reaches)
                if self.learned:
                    # The phase-zero forward already produced both heads.
                    # Reuse it, with the same input reaches and exact baseline.
                    self.leaf.slot=0;self.leaf.fresh=False
                other=self.leaf.value(rx,ry,1).reshape(self.batch,len(self.tree.boundary),self.hands[1])
            value=super().backup(p,reaches,1,other)[0]
            self.node_value_sum[1].add_((self.counter+1)*value)
        return result

    def entered(self,average=False):
        roots=super().entered(average)
        if self.protected is not None and self.alpha!=1:
            s=1-self.protected
            roots[s]=self.alpha*roots[s]+(1-self.alpha)*self.prior
        return roots

    def step(self,observer=None):
        correction=None
        if self.protected is not None and self.alpha!=1:
            s=1-self.protected
            r=self.reaches(self.p,*self.ones)[s][:,self.tree.parents[s]]
            factor=self.entered()[s]/self.base[s].clamp_min(1e-30)-self.gadget_p[:,1]
            correction=(self.counter+1)*r*self.p[s]*factor[:,None]
        self.collect_nodes=True
        try:super().step(observer)
        finally:self.collect_nodes=False
        if correction is not None:self.sums[s].add_(correction).clamp_min_(0)


class RangeMixtureSearch(sog.SOGSearch):
    def __init__(self,*args,alpha=.5,direct_call=False,bound_mode='frozen_br',**kwargs):
        super().__init__(*args,**kwargs);self.alpha=alpha;self.direct_call=direct_call;self.bound_mode=bound_mode
    def solve(self,*args,summary=None,**kwargs):
        original=sog.SOGEngine
        prior=None if summary is None else summary.opponent_range
        sog.SOGEngine=partial(RangeMixtureEngine,alpha=self.alpha,prior=prior,direct_call=self.direct_call,bound_mode=self.bound_mode)
        try:return super().solve(*args,summary=summary,**kwargs)
        finally:sog.SOGEngine=original


class RangeMixtureBlock(sog.PolicyBlock):
    def __init__(self,solution,seat):
        super().__init__(solution,seat)
        r=solution.reach[1-seat]
        self.opponent_range=valid_range(r.reshape(-1,r.shape[-1])).reshape_as(r).cpu()
        e=solution.e
        if e.bound_mode=='mean_cf':
            weight=e.counter*(e.counter+1)/2
            own=solution.reach[seat];mass=own@(e.d if seat==0 else e.d.T)
            self.bounds=(e.node_value_sum[1-seat]/weight/mass.clamp_min(1e-30)).cpu()
    def summary(self,history,device):
        old=super().summary(history,device);n=self.index[history]
        return SimpleNamespace(**vars(old),opponent_range=self.opponent_range[:,n].to(device))


class RangeMixturePolicy(sog.SOGPolicy):
    def __init__(self,*args,**kwargs):
        original=sog.PolicyBlock;sog.PolicyBlock=RangeMixtureBlock
        try:super().__init__(*args,**kwargs)
        finally:sog.PolicyBlock=original
    def block(self,*args,**kwargs):
        original=sog.PolicyBlock;sog.PolicyBlock=RangeMixtureBlock
        try:return super().block(*args,**kwargs)
        finally:sog.PolicyBlock=original
