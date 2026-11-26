"""Budgeted recursive growth and lazy full-hand policy access."""
import time
import torch
from scripts.pbs_rectangular_search import PublicTree, RectEngine, compact_root


def synchronize(device):
    if torch.device(device).type == 'cuda': torch.cuda.synchronize(device)


def choose_extensions(tree, reach, deviation, budget, max_depth, deviation_share=.25):
    """Public selection; no actual dealt hand or scoring distribution is used."""
    masks = [tree.masks[i] for i in tree.boundary.cpu().tolist()]
    remaining = tree.k-tree.lasts[tree.boundary]-1
    costs = (remaining*(remaining+5)//2).cpu().tolist()
    rr, dd = reach.mean(0).cpu().tolist(), deviation.mean(0).cpu().tolist()
    eligible = [i for i, m in enumerate(masks) if m.bit_count()+2 <= max_depth and costs[i] > 0]
    selected, used = [], 0
    # Reserve a fraction of the budget for deviations, then spend the rest on
    # ordinary reach. A final pass recycles budget stranded by coarse branches.
    for score, cap in ((dd, int(budget*deviation_share)), (rr, budget)):
        order = sorted(eligible, key=lambda i: (-score[i], masks[i]))
        for i in order:
            if i in selected or score[i] <= 0: continue
            if used+costs[i] <= cap: selected.append(i); used += costs[i]
    return [masks[i] for i in selected], used


@torch.no_grad()
def grow_search(d, truth, x, y, last, actor, *, base_depth=2, max_depth=6,
                mass_budget=1e-4, selection_updates=16, passes=3,
                added_edges=20000, deviation_share=.25, updates=512,
                draws=None, graph=True, log=None, leaf_chunk=1024, leaf_band=0):
    start = time.perf_counter()
    cd, ct, cx, cy, mapping = compact_root(d, truth, x, y, mass_budget)
    synchronize(d.device); compact_seconds = time.perf_counter()-start
    extensions, used, stages = [], 0, []
    last_engine = None
    for stage in range(passes):
        began = time.perf_counter()
        tree = PublicTree(truth.shape[-1], last, actor, d.device, base_depth, extensions)
        band = leaf_band or (16 if len(tree.boundary)*len(cx) < 4096 else 1)
        engine = RectEngine(tree, cd, ct, len(cx), graph=graph, leaf_chunk=leaf_chunk, leaf_band=band)
        synchronize(d.device); setup_seconds = time.perf_counter()-began
        began = time.perf_counter()
        engine.run(cx, cy, selection_updates)
        synchronize(d.device); solve_seconds = time.perf_counter()-began
        began = time.perf_counter()
        reach, deviation = engine.frontier_scores(deviation_share > 0)
        new, cost = choose_extensions(tree, reach, deviation,
            added_edges*(stage+1)//passes-used, max_depth, deviation_share)
        extensions.extend(new); used += cost
        synchronize(d.device)
        row = dict(stage=stage, edges=tree.e, setup_seconds=setup_seconds,
            solve_seconds=solve_seconds, graph_seconds=engine.graph_seconds,
            selection_seconds=time.perf_counter()-began, selected=len(new), used_edges=used)
        stages.append(row)
        if log: log(kind='growth_stage', **row)
        # Reuse the final engine and graph if no new nodes were added. The
        # allocator is left intact: no gc.collect/empty_cache between stages.
        last_engine = engine if not new else None
        if new: del engine
    began = time.perf_counter()
    if last_engine is None:
        tree = PublicTree(truth.shape[-1], last, actor, d.device, base_depth, extensions)
        band = leaf_band or (16 if len(tree.boundary)*len(cx) < 4096 else 1)
        engine = RectEngine(tree, cd, ct, len(cx), graph=graph, leaf_chunk=leaf_chunk, leaf_band=band)
    else: engine = last_engine; tree = engine.tree
    synchronize(d.device); final_setup = time.perf_counter()-began
    began = time.perf_counter()
    result = engine.run(cx, cy, updates, draws,
        log=None if log is None else lambda **kw: log(kind='final_solve', **kw))
    synchronize(d.device)
    metrics = dict(hands=list(cd.shape), discarded_mass=mapping['discarded_mass'].cpu().tolist(),
        edges=tree.e, nodes=tree.n, depth=tree.depth, boundary_depths=sorted({tree.masks[i].bit_count() for i in tree.boundary.cpu().tolist()}),
        compact_seconds=compact_seconds, stages=stages, final_setup_seconds=final_setup,
        final_seconds=time.perf_counter()-began, graph_seconds=engine.graph_seconds,
        total_seconds=time.perf_counter()-start)
    result.update(engine=engine, mapping=mapping, metrics=metrics)
    return result


class FullHandRows:
    """Lazy [batch, edge, full hand] policy for a compressed even block.

    Omitted hands use a fixed root-PBS HALF0 action rule at each public node.
    This fallback is independent of the private sampled iterate. Full external
    beliefs are neither truncated nor mutated. Policy rows are materialized
    only when requested, avoiding a full-hand copy of the entire tree.
    """
    def __init__(self, tree, policies, mapping, d, truth, x, y):
        if d.shape[0] != d.shape[1]: raise ValueError('Legacy playable adapter requires common full hand indexing')
        self.tree, self.policies, self.mapping = tree, policies, mapping
        self.device = d.device; self.h = d.shape[0]; self.batch = len(x)
        self.fallback = []
        call = (1-2*truth.permute(2, 0, 1))*d[None]
        for seat, opp in ((0, y), (1, x)):
            u = call if seat == 0 else call.transpose(1, 2)
            q = (opp[None]@u.transpose(1, 2)).permute(1, 0, 2)
            rules = []
            for last in range(-1, tree.k):
                if last < 0:
                    choice = (-q).argmax(1)+1
                    rule = q.new_zeros(self.batch, tree.k+1, self.h).scatter_(1, choice[:, None], 1.)
                else:
                    actions = torch.cat((q[:, last:last+1], -q[:, last+1:]), 1)
                    chosen = actions.argmax(1)
                    column = torch.where(chosen == 0, 0, chosen+last+1)
                    rule = q.new_zeros(self.batch, tree.k+1, self.h).scatter_(1, column[:, None], .5)
                    rule[:, 0] += .5
                rules.append(rule)
            self.fallback.append(torch.stack(rules, 1))

    def rows(self, edges):
        edges = torch.as_tensor(edges, device=self.device, dtype=torch.long)
        tr = self.tree; result = self.policies[0].new_empty(self.batch, len(edges), self.h)
        for seat, key in ((0, 'p1'), (1, 'p2')):
            ix = torch.where(tr.actors[tr.parent[edges]] == seat)[0]; ee = edges[ix]
            result[:, ix] = self.fallback[seat][:, tr.lasts[tr.parent[ee]]+1, tr.column[ee]]
            result[:, ix[:, None], self.mapping[key][None]] = self.policies[seat][:, tr.local[ee]]
        return result
