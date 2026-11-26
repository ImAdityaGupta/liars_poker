"""Same committed CALL/M policy with the validated bounded GPU solver.

Opening uses 50/25/25 selection; protected later solves retain ordinary
entering-reach selection, without the old 1% uniform floor. All hands remain.
"""
import gc
import time
import torch
from scripts.pbs_sog import SOGSearch, Solution, retain_growth_state
from scripts.pbs_gsg_search import select_growth
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_growth import transfer_large


class LargeChoiceSearch(SOGSearch):
    @torch.no_grad()
    def solve(self, history, x, y, *, summary=None, updates=None, grow=True):
        last, actor = history.bit_length()-1, history.bit_count()%2
        if summary is not None:
            assert history == summary.history
            roots = [torch.full_like(x, 1/x.shape[-1]), torch.full_like(y, 1/y.shape[-1])]
            roots[summary.seat] = summary.own
            x, y = roots
        protected = summary.seat if summary is not None else None
        optout = summary.opponent_value if summary is not None else None
        remaining = self.t.shape[-1]-last-1
        terminal = remaining <= self.terminal_cutoff
        depth = max(2, 2*((remaining+1)//2)) if terminal else 2
        passes = self.passes if grow and not terminal else 0
        extensions, old, used, stages = [], None, 0, []
        began = time.perf_counter()
        for stage in range(passes+1):
            tree = LargeTree(self.t.shape[-1], last, actor, self.d.device, depth, extensions)
            e = LargeChoiceEngine(tree, self.d, self.t, len(x), net=self.net,
                                  protected=protected, graph=self.graph)
            e.compile(x, y, optout)
            if old is not None:
                transfer_large(old, e)
                del old
                old = None
            count = (updates or self.updates) if stage == passes else self.selection_updates
            for begin in range(0, count, 128):
                e.advance(min(128, count-begin))
                if self.progress:
                    self.progress(dict(history=str(history), batch=len(x), last=last,
                        growth_stage=stage, edges=tree.e, update=min(begin+128,count),
                        updates=count, seconds=time.perf_counter()-began))
            if stage == passes:
                break
            # Selection needs only ordinary reach, not two extra full BR backups.
            p = e.average()
            roots = e.entered(average=True)
            reach = e.reaches(p, *roots)
            ids = tree.boundary
            mass = ((reach[0][:,ids] @ self.d)*reach[1][:,ids]).sum(-1)
            new, cost, detail = select_growth(tree, mass, torch.zeros_like(mass),
                self.extra_edges*(stage+1)//max(1,passes)-used, self.max_depth, share=0.)
            extensions.extend(new)
            used += cost
            stages.append(dict(edges=tree.e, added=cost, updates=count, **detail))
            del p, reach, mass
            if not new:
                break
            old = retain_growth_state(e)
            e.close()
            del e
            gc.collect()
        if stage < passes:
            e.advance(updates or self.updates)
        e.close()
        result = Solution(e, history, protected)
        result.metrics = dict(seconds=time.perf_counter()-began, edges=tree.e, nodes=tree.n,
                              updates=int(e.counter), stages=stages, terminal=terminal)
        entering = e.entered(average=True)
        joint = ((entering[0]@self.d)*entering[1]).sum(-1)
        brsum = sum((result.br[s][:,0]*entering[s]).sum(-1) for s in (0,1))
        result.metrics['entered_leaf_game_gap_mean'] = float((brsum/joint.clamp_min(1e-30)).mean())
        if protected is not None:
            prior = ((e.base[0]@self.d)*e.base[1]).sum(-1)
            result.metrics['guard_entry_mean'] = float((joint/prior.clamp_min(1e-30)).mean())
        return result
