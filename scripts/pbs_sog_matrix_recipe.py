"""Optional recipe changes for the coherent continuation-game experiment.

Search budgets depend only on public history. Damping mixes bounded payoff
matrices, never behavioral policies or independently predicted value heads.
"""
import torch

from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.pbs_sog_counterfactual_choice import CounterfactualChoiceEngine
from scripts.pbs_sog_mixed_roots import MixedRootChoiceEngine


class EarlyBudgetMixin:
    def __init__(self, *args, early_extra_edges=0, early_plies=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.early_extra_edges = early_extra_edges
        self.early_plies = early_plies

    def solve(self, history, *args, **kwargs):
        old = self.extra_edges
        if self.early_extra_edges and history.bit_count() <= self.early_plies:
            self.extra_edges = self.early_extra_edges
        try:
            q = super().solve(history, *args, **kwargs)
            q.metrics['extra_edge_budget'] = self.extra_edges
            return q
        finally:
            self.extra_edges = old


class BudgetChoiceSearch(EarlyBudgetMixin, FastExplicitChoiceSearch):
    pass


class RelativeMixedChoiceEngine(MixedRootChoiceEngine):
    relative_frontier_average = True
    accumulate_frontier_average = CounterfactualChoiceEngine.accumulate_frontier_average


@torch.no_grad()
def damp_payoffs(net, previous_correction, fraction):
    """Project a fitted step onto a convex mixture of old/new bounded games.

    fraction=1 preserves the original parameterization exactly. Optimizer
    moments remain those of the fitting process, as with projected Adam.
    """
    assert 0 < fraction <= 1
    if fraction < 1:
        old = (net.call_utility + previous_correction.to(net.correction)).clamp(-1, 1)
        new = (net.call_utility + net.correction).clamp(-1, 1)
        net.correction.copy_(torch.lerp(old, new, fraction) - net.call_utility)
    net.prepare()


@torch.no_grad()
def mix_saved_payoffs(net, corrections, weights=None):
    assert corrections
    weights = [1/len(corrections)] * len(corrections) if weights is None else weights
    assert len(weights) == len(corrections) and min(weights) >= 0
    assert abs(sum(weights)-1) < 1e-7
    payoff = torch.zeros_like(net.correction)
    for correction, weight in zip(corrections, weights):
        payoff.add_((net.call_utility + correction.to(payoff)).clamp(-1, 1), alpha=weight)
    net.correction.copy_(payoff - net.call_utility)
    net.prepare()
