"""Depth 2/3/4 CFR-AVG, with realization-weighted averages and block handoff.

Research implementation: exact terminal branches; learned frontier CFVs use
the modified CFR-AVG finite difference. Separate histories for alternating
half steps. Sample the pre-update current profile, propagate its matching
average profile. No policy pruning, private-hand-dependent tree, or warm solve.
"""
import gc
import time
import torch
from scripts.pbs18_core import normalize
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_fixed_seat import LeafService
from scripts.pbs_representation_runtime import RepresentationSearch
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference, tree_advantages


class PersistentLeaf(LeafService):
    """Fixed residual-buffer addresses for interleaved eager/CUDA-graph steps."""
    def __call__(self, raw_x, raw_y, slot=0, refresh=True):
        net = self.net; x, y = valid_range(raw_x), valid_range(raw_y)
        mass0, mass1 = y @ net.deal.T, x @ net.deal
        m0, m1 = normalize(x * mass0), normalize(y * mass1)
        c0, c1 = torch.empty_like(x), torch.empty_like(y)
        sign = 1 - 2 * self.actor
        for ids, u in self.groups:
            c0[ids] = sign * (y[ids] @ u.T) / mass0[ids].clamp_min(1e-30)
            c1[ids] = -sign * (x[ids] @ u) / mass1[ids].clamp_min(1e-30)
        if slot not in self.cache: self.cache[slot] = x.new_empty((len(x), 2 * net.h))
        if refresh:
            for begin in range(0, len(x), self.chunk):
                s = slice(begin, begin + self.chunk)
                f = net.feature_parts(self.last[s], x[s], y[s], self.actor, m0[s], m1[s], c0[s], c1[s])
                self.cache[slot][s].copy_(net.trunk(f))
        if hasattr(net, 'compose'): v0, v1 = net.compose(self.cache[slot], c0, c1, m0, m1)
        else: v0, v1 = net.project(self.cache[slot] + torch.cat((c0, c1), 1), m0, m1)
        return v0 * (raw_y @ net.deal.T), v1 * (raw_x @ net.deal)


class BroadAvgEngine:
    def __init__(self, tree, net, batch=1, refresh=4, graph=False, chunk=8192, stable_numerics=False):
        self.tree, self.net, self.batch, self.refresh = tree, net, batch, refresh
        self.stable_numerics = stable_numerics
        shape = (batch, len(tree.root_nodes), tree.h) if hasattr(tree, 'root_nodes') else (batch, tree.h)
        self.x = tree.d.new_zeros(shape); self.y = torch.zeros_like(self.x)
        self.ones = torch.ones_like(self.x)
        self.p = tree.uniform.expand(batch, -1, -1).clone()
        self.reg = torch.zeros_like(self.p)
        self.sums = [torch.zeros_like(self.p) for _ in (0, 1)]
        self.previous = [tree.d.new_zeros((batch, len(tree.boundary), tree.h)) for _ in (0, 1)]
        self.counter = tree.d.new_zeros(())
        self.masks = [(tree.actors[tree.parent] == s).nonzero().flatten() for s in (0, 1)]
        self.actor_mask = (tree.actors[tree.parent] == 0)[None, :, None]
        lasts = tree.lasts[tree.boundary].expand(batch, -1).reshape(-1)
        self.leaf = PersistentLeaf(net, lasts, getattr(tree,'leaf_actor',(tree.actor + tree.depth) % 2), chunk=chunk)
        self.phase = 0; self.correcting = True; self.fresh = True
        self.sample_p = None; self.sample_b = None; self.observer = None
        self.graphs = {}; self.graph_requested = graph
        self.capture = None; self.capture_times = set()

    def reset(self, x, y):
        self.x.copy_(x); self.y.copy_(y); self.p.copy_(self.tree.uniform)
        self.reg.zero_(); self.counter.zero_()
        for z in self.sums + self.previous: z.zero_()

    def counterfactual(self, last, x, y, actor):
        # Tree.leaves receives average-policy raw factors. These include the
        # original root factors, so CF masses and finite differences agree.
        values = self.leaf(x, y, self.phase, self.fresh)
        if not self.correcting: return values
        t = self.counter + 1
        value = values[self.phase].reshape_as(self.previous[self.phase])
        old = self.previous[self.phase]
        effective = (linear_cfr_avg_difference(value,old,self.counter,roundoff_zero=True) if self.stable_numerics
                     else ((t + 1) / 2) * value - ((t - 1) / 2) * old)
        old.copy_(value)
        result = list(values); result[self.phase] = effective.reshape_as(values[self.phase])
        return tuple(result)

    def _queries(self, reaches):
        capture = self.capture; tree = self.tree
        if capture is None or not len(tree.boundary): return
        shots = getattr(self,'opening_query_shots',32) if tree.last < 0 else min(64, len(tree.root_nodes)) if hasattr(tree, 'root_nodes') else 1
        rx, ry = (z[:, tree.boundary] for z in reaches)
        mass = ((rx @ tree.d) * ry).sum(-1)
        active = mass.sum(1) > 0
        safe = torch.where(active[:, None], mass, torch.ones_like(mass))
        uniform = torch.randint(len(tree.boundary), (self.batch, shots), device=tree.device, generator=capture.generator)
        reached = torch.multinomial(safe, shots, replacement=True, generator=capture.generator)
        rows = torch.arange(self.batch, device=tree.device)[:, None].expand(-1, shots)
        rr = torch.cat((rows.flatten(), rows[active].flatten()))
        pick = torch.cat((uniform.flatten(), reached[active].flatten()))
        x = valid_range(rx[rr, pick]); y = valid_range(ry[rr, pick])
        valid = (x * (y @ tree.d.T)).sum(1) > 0
        q = dict(last=tree.lasts[tree.boundary[pick]],
                 actor=torch.full((len(x),), getattr(tree,'leaf_actor',(tree.actor + tree.depth) % 2), device=tree.device, dtype=torch.long),
                 x=x, y=y, query_kind=torch.cat((torch.zeros(uniform.numel(),device=tree.device,dtype=torch.long),
                     torch.ones(reached[active].numel(),device=tree.device,dtype=torch.long))),
                 query_phase=torch.full((len(x),), self.phase, device=tree.device, dtype=torch.long))
        if hasattr(tree, 'full_masks'):
            histories = [tree.full_masks[int(i)] for i in tree.boundary[pick].cpu().tolist()]
            q['history_lo'] = torch.tensor([v & ((1<<62)-1) for v in histories], device=tree.device)
            q['history_hi'] = torch.tensor([v >> 62 for v in histories], device=tree.device)
        elif tree.last < 0:
            histories = [tree.masks[int(i)] for i in tree.boundary[pick].cpu().tolist()]
            q['history_lo'] = torch.tensor([v & ((1<<62)-1) for v in histories], device=tree.device)
            q['history_hi'] = torch.tensor([v >> 62 for v in histories], device=tree.device)
        if hasattr(capture, 'enrich'):
            q = capture.enrich(q, self, rr, pick)
        capture.record({k: v[valid].cpu() for k, v in q.items()})

    def step(self, observer=None, query=False):
        tree = self.tree; t = self.counter + 1
        for seat in (0, 1):
            self.phase = seat
            # Exclude fixed root factors from averaging. They cancel when
            # positive; excluding them also defines counterfactual zero-own-
            # support rows rather than replacing those rows by uniform play.
            reach = tree.reaches(self.p, self.ones, self.ones)
            own = torch.where(self.actor_mask, reach[0][:, tree.parent], reach[1][:, tree.parent])
            self.sums[seat].add_(t * own * self.p)
            del own
            reach[0].mul_(self.x[:, tree.node_root] if hasattr(tree, 'node_root') else self.x[:, None])
            reach[1].mul_(self.y[:, tree.node_root] if hasattr(tree, 'node_root') else self.y[:, None])
            average = tree.normalize_strategy(self.sums[seat])
            if seat == 0 and observer is not None: observer(self.p, average)
            average_reach = tree.reaches(average, self.x, self.y)
            del average
            if query: self._queries(average_reach)
            leaves = tree.leaves(average_reach, self) if len(tree.boundary) else None
            del average_reach
            v, q = self.backup_seat(self.p, reach, seat, None if leaves is None else leaves[seat])
            del leaves, reach
            ix = self.masks[seat]
            if self.stable_numerics:
                advantage = tree_advantages(tree,q,self.p)
                self.reg[:,ix] = (self.reg[:,ix]+advantage[:,ix]).clamp_min(0)
                del advantage
            else:
                self.reg[:, ix] = (self.reg[:, ix] + q[:, ix] - v[:, tree.parent[ix]]).clamp_min(0)
            del v, q
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)

    def backup_seat(self, p, reach, seat, leaves):
        tree = self.tree
        v = p.new_zeros((self.batch, tree.n, tree.h)); q = torch.zeros_like(p)
        if leaves is not None: v[:, tree.boundary] = leaves
        for depth in range(len(tree.levels) - 1, -1, -1):
            level = tree.levels[depth]; actor = level['actor']
            for claim, ids in tree.call_groups[depth]:
                parents = tree.parent[ids]
                u = tree.claim_u[claim] * (1 if actor == 1 else -1)
                factor = reach[1-seat][:, parents] * (p[:, ids] if actor != seat else 1)
                q[:, ids] = factor @ u.T if seat == 0 else -(factor @ u)
            raises, edges = level['raises'], level['edges']
            q[:, raises] = v[:, tree.child[raises]]
            v.index_add_(1, tree.parent[edges], q[:, edges] * (p[:, edges] if actor == seat else 1))
        return v, q

    def prepare_graphs(self, x, y):
        if not self.graph_requested or self.graphs or x.device.type != 'cuda': return
        self.reset(x, y)
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.fresh = True; self.step()
                self.fresh = False; self.step()
        torch.cuda.current_stream().wait_stream(stream)
        for fresh in (True, False):
            self.reset(x, y); self.fresh = fresh
            graph = torch.cuda.CUDAGraph()
            pool=next(iter(self.graphs.values())).pool() if getattr(self,'share_graph_pool',False) and self.graphs else None
            with torch.cuda.graph(graph,pool=pool): self.step()
            self.graphs[fresh] = graph
        self.reset(x, y)

    @torch.no_grad()
    def run(self, x, y, updates, draws=None, values=True, observer=None, trace=False, log=None, capture=None):
        assert len(x) == self.batch and updates >= 1
        self.capture = capture
        self.prepare_graphs(x, y); self.reset(x, y)
        if draws is None: draws = torch.full((len(x),), updates, device=x.device, dtype=torch.long)
        assert bool(((draws >= 1) & (draws <= updates)).all())
        limit = updates if values or observer is not None or trace else int(draws.max())
        chosen = None if observer is not None else torch.zeros_like(self.p)
        belief = None if observer is not None else torch.zeros_like(self.p)
        policies = []; beliefs = []; started = time.perf_counter()
        query_times = capture.schedule(updates, self.refresh) if capture and capture.enabled and values else set()
        wanted = set(draws.cpu().reshape(-1).tolist())
        for it in range(1, limit + 1):
            self.capture_iteration = it
            self.fresh = (it - 1) % self.refresh == 0
            def observe(p, b):
                if observer is not None: observer(it, p, b)
                else:
                    select = (draws[:, self.tree.edge_root] == it)[:, :, None] if hasattr(self.tree, 'edge_root') else (draws == it)[:, None, None]
                    chosen.copy_(torch.where(select, p, chosen)); belief.copy_(torch.where(select, b, belief))
                if trace: policies.append(p.clone()); beliefs.append(b.clone())
            observe_now = observer is not None or trace or it in wanted
            # Captured steps cannot invoke arbitrary host callbacks. Only sampled
            # iterations/query captures use eager execution; most updates replay.
            if self.graphs and not observe_now and it not in query_times:
                self.graphs[self.fresh].replay()
            else: self.step(observe if observe_now else None, it in query_times)
            if log and (it == 1 or it % getattr(self,'log_every',64) == 0):
                log(kind='broad_search', last=self.tree.last, depth=self.tree.depth, update=it, updates=limit,
                    seconds=time.perf_counter()-started)
        result = dict(sampled_policy=chosen, belief_policy=belief,
                      trace=torch.stack(policies) if trace else None,
                      belief_trace=torch.stack(beliefs) if trace else None)
        if values:
            self.correcting = False; self.fresh = True; self.phase = 0
            average = self.tree.normalize_strategy(self.sums[0])
            reach = self.tree.reaches(average, self.x, self.y)
            leaves = self.tree.leaves(reach, self) if len(self.tree.boundary) else None
            roots = []
            for seat in (0, 1):
                v, q = self.backup_seat(average, reach, seat, None if leaves is None else leaves[seat])
                mass = y @ self.tree.d.T if seat == 0 else x @ self.tree.d
                roots.append((v[:, self.tree.root_nodes] if hasattr(self.tree, 'root_nodes') else v[:, 0]) / mass.clamp_min(1e-30)); del v, q
            result['values'] = tuple(roots); self.correcting = True
        else: result['values'] = (torch.zeros_like(x), torch.zeros_like(y))
        return result


class BroadSearch(RepresentationSearch):
    def __init__(self, *args, deep_updates=512, opening_updates=512, deep_batches=None,
                 deep_graph=True, chunk=8192, **kwargs):
        super().__init__(*args, **kwargs)
        self.deep_updates, self.opening_updates = deep_updates, opening_updates
        self.deep_batches = deep_batches or {3: 256, 4: 512}
        self.deep_graph, self.chunk = deep_graph, chunk
        self.deep_engine = None; self.deep_key = None

    def depth(self, last):
        remaining = self.t.shape[-1] - last - 1
        return 4 if last < 0 else 2 if remaining > 20 else 3 if remaining > 8 else min(4, remaining)

    def tree(self, last, actor):
        key = last, actor
        if key not in self.trees:
            self.trees[key] = SharedMassTree(self.d, self.t, last, actor, depth=self.depth(last), shared_calls=True)
        return self.trees[key]

    def batch(self, last, actor):
        return (1 if last < 0 else self.deep_batches[self.depth(last)]) if self.depth(last) > 2 else super().batch(last, actor)

    def budget(self, last, updates):
        return min(updates, self.opening_updates if last < 0 else self.deep_updates) if self.depth(last) > 2 else updates

    def clear(self):
        self.deep_engine = None; self.deep_key = None
        super().clear()

    def _engine(self, last, actor, n):
        key = last, actor, n
        if key != self.deep_key:
            self.clear()
            self.deep_engine = BroadAvgEngine(self.tree(last, actor), self.net, n, self.refresh_interval,
                                             self.deep_graph and last >= 0, self.chunk,stable_numerics=self.stable_numerics)
            self.deep_key = key
        return self.deep_engine

    @torch.no_grad()
    def solve(self, last, actor, x, y, updates, draws=None, values=True, trace=False, **kw):
        if self.depth(last) <= 2:
            if self.deep_engine is not None: self.clear()
            return super().solve(last, actor, x, y, updates, draws, values, trace, **kw)
        rows = []; count = self.budget(last, updates); cap = self.batch(last, actor)
        for begin in range(0, len(x), cap):
            xx, yy = x[begin:begin+cap], y[begin:begin+cap]
            rows.append(self._engine(last, actor, len(xx)).run(xx, yy, count,
                None if draws is None else draws[begin:begin+cap], values, trace=trace, capture=self.capture))
        return {k: tuple(torch.cat([z[k][s] for z in rows]) for s in (0, 1)) if k == 'values'
                else torch.cat([z[k] for z in rows], dim=1 if k.endswith('trace') else 0) if rows[0][k] is not None else None
                for k in rows[0]}

    @torch.no_grad()
    def stream_opening(self, draws, updates, callback, values=False, log=None):
        root = self.d.new_full((1, len(self.d)), 1/len(self.d))
        groups = {int(i): torch.where(draws == i)[0] for i in torch.unique(draws).tolist()}
        def observer(it, p, b):
            if it in groups: callback(groups[it], p, b)
        result = self._engine(-1, 0, 1).run(root, root, self.budget(-1, updates), values=values,
                                         observer=observer, log=log, capture=self.capture)
        self.clear(); gc.collect()
        if self.d.is_cuda: torch.cuda.empty_cache()
        return result
