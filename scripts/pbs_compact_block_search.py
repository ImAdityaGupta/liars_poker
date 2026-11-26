"""Playable full-belief adapter for compact recursive HALF0 blocks.

The original search supplies only the unchanged opening topology. Later blocks
use compact hands, then lift both sampled and belief policies to all hands.
This supports fixed-opponent play; the existing fixed-depth BlockPopulation is
NOT a validated own-attacker implementation for these variable-depth policies.
"""
import torch
from scripts.pbs_recursive_growth import grow_search, FullHandRows


class CompactBlockSearch:
    def __init__(self, opening, *, base_depth=2, max_depth=6, mass_budget=1e-4,
                 selection_updates=8, passes=3, added_edges=16000,
                 deviation_share=.25, terminal_cutoff=12, graph=True):
        self.opening = opening
        self.d, self.t = opening.d, opening.t
        self.recipe = dict(base_depth=base_depth, max_depth=max_depth, mass_budget=mass_budget,
            selection_updates=selection_updates, passes=passes, added_edges=added_edges,
            deviation_share=deviation_share, graph=graph)
        self.terminal_cutoff = terminal_cutoff
        self.active_tree = None; self.last_metrics = None

    def __getattr__(self, name): return getattr(self.opening, name)

    def depth(self, last):
        remaining = self.t.shape[-1]-last-1
        return 2*((remaining+1)//2) if remaining <= self.terminal_cutoff else self.recipe['base_depth']

    def tree(self, last, actor):
        if self.active_tree is not None and (last, actor) == (self.active_tree.last, self.active_tree.actor):
            return self.active_tree
        return self.opening.tree(last, actor)

    def clear(self):
        # The selected topology must survive until its entire block is played.
        pass

    @torch.no_grad()
    def solve(self, last, actor, x, y, updates, draws=None, values=False, trace=False, **kw):
        if values or trace: raise NotImplementedError('Playable adapter: value-label/trace interface is not implemented')
        if last < 0: raise ValueError('Supply the frozen opening separately')
        options = dict(self.recipe)
        remaining = self.t.shape[-1]-last-1
        if remaining <= self.terminal_cutoff:
            options.update(base_depth=max(2, 2*((remaining+1)//2)), passes=0)
        # Selection ignores the private draw. Once selected, later CFR updates
        # cannot affect the sampled pre-update policy, so skip those updates.
        limit = updates if draws is None else int(draws.max())
        result = grow_search(self.d, self.t, x, y, last, actor, updates=limit,
            draws=draws, log=kw.get('log'), **options)
        self.active_tree = result['engine'].tree
        self.last_metrics = dict(result['metrics'], canonical_updates=updates, executed_final_updates=limit)
        edges = torch.arange(self.active_tree.e, device=self.d.device)
        output = {key: FullHandRows(self.active_tree, result[key], result['mapping'],
            self.d, self.t, x, y).rows(edges) for key in ('sampled_policy', 'belief_policy')}
        output.update(values=(torch.zeros_like(x), torch.zeros_like(y)), trace=None, belief_trace=None)
        return output
