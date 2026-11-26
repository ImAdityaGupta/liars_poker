"""Small, exact-use cache for the current receding SoG policy's opening.

That policy plays the opening's first action in each seat, then resolves from
the state after its own action. Deeper opening rows inform the root solution
and handoff bounds, but are never queried as played rows. Retain precisely the
rows and summaries that this policy uses; do not change its resolving rule.
"""
import torch
from scripts.pbs_sog import PolicyBlock, ResolveSummary


class OpeningBlock(PolicyBlock):
    @torch.no_grad()
    def __init__(self, solution, seat):
        assert solution.history == 0 and solution.protected is None
        e = solution.e
        self.seat, self.k, self.history = seat, e.tree.k, 0
        self.metrics = solution.metrics
        self.row_table, self.summaries = {}, {}
        for history, node in solution.index.items():
            if history.bit_count() == seat:
                self.row_table[history] = solution.rows(history)[0].cpu()
        histories = [h for h in solution.index if h.bit_count() == seat+1]
        nodes = [solution.index[h] for h in histories]
        own = solution.reach[seat][:, nodes]
        mass = own @ (e.d if seat == 0 else e.d.T)
        bounds = (solution.br[1-seat][:, nodes]/mass.clamp_min(1e-30)).cpu()
        own = (own/own.sum(-1, keepdim=True).clamp_min(1e-30)).cpu()
        for i, h in enumerate(histories):
            self.summaries[h] = own[:, i].clone(), bounds[:, i].clone()

    def rows(self, history):
        return self.row_table[history]

    def summary(self, history, device):
        own, bound = self.summaries[history]
        return ResolveSummary(history, self.seat, own.to(device), bound.to(device))
