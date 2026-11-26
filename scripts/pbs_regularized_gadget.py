"""Optional forced-reference branch in the resolving gadget.

Chance selects the ordinary exit/enter gadget with probability alpha, or a
forced-enter branch with the saved opponent range with probability 1-alpha.
The branch is NOT revealed in the real subgame: both use the same policy rows.
Never normalize the gadget's enter mass. Both action and leaf averages include
the combined own reach. All original engines and frozen manifests stay intact.
"""
import gc
from dataclasses import dataclass
import torch
from scripts.pbs_sog import ResolveSummary
from scripts.pbs_sog_committed import CommittedBlock, CommittedPlan, CommittedPolicy
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts import pbs_large_search as large_search


@dataclass
class RegularizedSummary(ResolveSummary):
    opponent_reference: torch.Tensor
    reference_fallback: bool = False


def reference_at(plan, history, seat, device):
    """Realization factor from the previous *played average*, before the reply."""
    value = plan.root_own[seat].to(device).clone()
    prefix = plan.history
    block = plan.block(seat)
    for claim in range(prefix.bit_length(), history.bit_length()):
        if history & (1 << claim):
            if int(plan.actors[plan.index[prefix]]) == seat:
                value.mul_(block.rows(prefix)[:, claim+1].to(device)[None])
            prefix |= 1 << claim
    total = value.sum(-1, keepdim=True)
    fallback = bool((total <= 1e-30).any())
    value = torch.where(total > 1e-30, value/total.clamp_min(1e-30),
                        torch.full_like(value, 1/value.shape[-1]))
    return value, fallback


class RegularizedBlock(CommittedBlock):
    def summary(self, history, device):
        old = super().summary(history, device)
        reference, fallback = reference_at(self.plan, history, 1-self.seat, device)
        return RegularizedSummary(old.history, old.seat, old.own,
                                  old.opponent_value, reference, fallback)


class RegularizedEngine(LargeChoiceEngine):
    def __init__(self, *args, reference, alpha=.5, **kwargs):
        if not 0 <= alpha <= 1: raise ValueError('alpha must be in [0,1]')
        self.alpha = float(alpha)
        super().__init__(*args, **kwargs)
        if self.protected is None: raise ValueError('Regularization requires a resolving gadget')
        self.reference = reference.to(self.d).clone()
        if self.reference.shape != self.base[1-self.protected].shape:
            raise ValueError('Reference range shape mismatch')
        if not bool(torch.isfinite(self.reference).all()) or bool((self.reference < 0).any()):
            raise ValueError('Invalid reference range')
        total = self.reference.sum(-1, keepdim=True)
        if bool((total <= 0).any()): raise ValueError('Empty reference range')
        self.reference.div_(total)

    def entered(self, average=False):
        roots = list(self.base)
        p = (self.gadget_sum/self.gadget_sum.sum(1,keepdim=True).clamp_min(1e-30)
             if average else self.gadget_p)
        opponent = 1-self.protected
        roots[opponent] = self.alpha*self.base[opponent]*p[:,1] + (1-self.alpha)*self.reference
        return roots

    def average_factor(self):
        # base[opponent] is uniform/full support in production. Dividing out
        # this time-constant factor preserves the original averaging units.
        opponent = 1-self.protected
        return self.alpha*self.gadget_p[:,1] + (1-self.alpha)*self.reference/self.base[opponent].clamp_min(1e-30)

    def _accumulate(self, reaches, weight):
        from scripts.pbs_large_choice import _average, tr
        mixed = torch.stack((self.gadget_p[:,0], self.average_factor()), 1)
        for seat in (0,1):
            p=self.p[seat];size=p.numel()
            if size:
                _average[(tr.cdiv(size,256),)](self.sums[seat],p,reaches[seat],
                    self.tree.parents[seat],mixed,self.counter,p.shape[1],self.tree.n,
                    p.shape[2],seat!=self.protected,size,256,enable_fp_fusion=False)
        self.gadget_sum.add_(weight*self.gadget_p)

    def step(self, observer=None):
        if self.fused: return super().step(observer)
        # Small CPU/reference path. Production uses the inherited fused kernels.
        self.updating=True
        try:
            tr=self.tree;weight=self.counter+1
            for seat in (0,1):
                roots=self.entered();reaches=self.reaches(self.p,*self.ones)
                if seat==0:
                    for s in (0,1):
                        factor=self.average_factor()[:,None,:] if s!=self.protected else 1.
                        self.sums[s].add_(weight*reaches[s][:,tr.parents[s]]*self.p[s]*factor)
                    self.gadget_sum.add_(weight*self.gadget_p)
                for s in (0,1): reaches[s].mul_(roots[s][:,None])
                leaves=self.leaves(reaches,seat) if len(tr.boundary) else None
                values,q=self.backup(self.p,reaches,seat,leaves)
                self.value_sum[seat].add_(weight*values[:,0])
                if seat!=self.protected:
                    compat=self.base[self.protected]@(self.d if self.protected==0 else self.d.T)
                    gq=torch.stack((self.optout*compat,values[:,0]),1)
                    gd=gq-gq[:,:1]
                    ga=gd-(gd*self.gadget_p).sum(1,keepdim=True)/self.gadget_p.sum(1,keepdim=True)
                    ga=torch.where(ga.abs()>8*torch.finfo(gq.dtype).eps*gq.abs().amax(1,keepdim=True),ga,0.)
                    self.gadget_reg.add_(ga).clamp_min_(0)
                    total=self.gadget_reg.sum(1,keepdim=True)
                    self.gadget_p.copy_(torch.where(total>0,self.gadget_reg/total.clamp_min(1e-30),.5))
                delta=q-q[:,tr.anchor[seat]]
                z=q.new_zeros(self.batch,len(tr.decision_nodes[seat]),self.hands[seat])
                z.index_add_(1,tr.decision_parent[seat],delta*self.p[seat])
                mass=torch.zeros_like(z);mass.index_add_(1,tr.decision_parent[seat],self.p[seat])
                advantage=delta-(z/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,tr.decision_parent[seat]]
                scale=torch.zeros_like(z)
                scale.scatter_reduce_(1,tr.decision_parent[seat][None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
                advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:,tr.decision_parent[seat]],advantage,0.)
                self.reg[seat].add_(advantage).clamp_min_(0)
                self.p[seat].copy_(self.normalize(self.reg[seat],seat))
            self.counter.add_(1)
        finally: self.updating=False


class RegularizedSearch(large_search.LargeChoiceSearch):
    def __init__(self,*args,alpha=.5,**kwargs):
        super().__init__(*args,**kwargs);self.alpha=alpha

    def solve(self,history,x,y,*,summary=None,**kwargs):
        if not isinstance(summary,RegularizedSummary):
            raise ValueError('The saved opponent reference range is required')
        original=large_search.LargeChoiceEngine
        def factory(*args,**opts):
            return RegularizedEngine(*args,reference=summary.opponent_reference,
                                     alpha=self.alpha,**opts)
        # Search is synchronous/single-threaded, including all growth stages.
        large_search.LargeChoiceEngine=factory
        try: result=super().solve(history,x,y,summary=summary,**kwargs)
        finally: large_search.LargeChoiceEngine=original
        result.metrics.update(gadget_alpha=self.alpha,reference_fallback=summary.reference_fallback)
        return result


class RegularizedPolicy(CommittedPolicy):
    def __init__(self,search,seat,opening,**kwargs):
        super().__init__(search,seat,RegularizedBlock(opening.plan,seat),**kwargs)

    @torch.no_grad()
    def block(self,history):
        if self.opening.covers(history): return self.opening
        assert history.bit_count()>=2
        anchor=history^(1<<(history.bit_length()-1))
        previous=anchor^(1<<(anchor.bit_length()-1))
        parent=self.block(previous)
        if parent.covers(history): return parent
        if anchor in self.blocks:
            self.blocks.move_to_end(anchor);return self.blocks[anchor]
        summary=parent.summary(anchor,self.search.d.device)
        u=self.search.d.new_full((1,len(self.search.d)),1/len(self.search.d))
        result=self.search.solve(anchor,u,u,summary=summary)
        block=RegularizedBlock(CommittedPlan.from_solution(result),self.seat)
        self.seconds+=result.metrics['seconds'];self.solves+=1
        self.blocks[anchor]=block
        while len(self.blocks)>self.max_blocks:self.blocks.popitem(last=False)
        del result;gc.collect()
        assert block.covers(history)
        return block
