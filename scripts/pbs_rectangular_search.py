"""Rectangular HALF0 CFR+ with even-depth recursive public blocks.

Independent implementation; does not alter existing experiment policies.
All public actions are retained. Hand compression changes root chance support,
not the full belief state kept by the caller. Leaves use CURRENT beliefs.
"""
from functools import lru_cache
from itertools import combinations
import time
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_compact_hands import keep_mass


@lru_cache(maxsize=32)
def topology_spec(k, last, actor, base_depth, extensions):
    if base_depth < 2 or base_depth % 2:
        raise ValueError('Block depths must be positive and even')
    remaining = k-last-1
    masks = {sum(1 << i for i in cs) for depth in range(min(base_depth, remaining)+1)
             for cs in combinations(range(remaining), depth)}
    extended = set(extensions)
    for mask in sorted(extended, key=lambda m: (m.bit_count(), m)):
        if mask not in masks or mask.bit_count() < base_depth or mask.bit_count() % 2:
            raise ValueError('Expansion must extend a reachable even frontier')
        for n in (1, 2):
            masks.update(mask | sum(1 << i for i in cs)
                         for cs in combinations(range(mask.bit_length(), remaining), n))
    masks = sorted(masks, key=lambda m: (m.bit_count(), m))
    index = {m: i for i, m in enumerate(masks)}
    lasts = [last if not m else last+m.bit_length() for m in masks]
    actors = [(actor+m.bit_count()) % 2 for m in masks]
    parent, child, column, boundary, degrees = [], [], [], [], []
    for node, mask in enumerate(masks):
        depth = mask.bit_count()
        expanded = depth < base_depth or mask in extended or depth % 2 == 1
        if not expanded and lasts[node] < k-1:
            boundary.append(node); degrees.append(0); continue
        start = len(parent)
        if lasts[node] >= 0:
            parent.append(node); child.append(-1); column.append(0)
        for claim in range(lasts[node]+1, k):
            parent.append(node); child.append(index[mask | (1 << (claim-last-1))]); column.append(claim+1)
        degrees.append(len(parent)-start)
    return tuple(masks), tuple(lasts), tuple(actors), tuple(parent), tuple(child), tuple(column), tuple(boundary), tuple(degrees)


class PublicTree:
    def __init__(self, k, last, actor, device, base_depth=2, extensions=()):
        self.k, self.last, self.actor = k, last, actor
        self.base_depth, self.extensions = base_depth, tuple(sorted(set(extensions)))
        raw = topology_spec(k, last, actor, base_depth, self.extensions)
        self.masks = raw[0]; self.n = len(self.masks); self.depth = max(m.bit_count() for m in self.masks)
        self.device = torch.device(device)
        ids = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        self.lasts, self.actors, self.parent, self.child, self.column, self.boundary, self.degrees = map(ids, raw[1:])
        self.e = len(self.parent)
        offsets = []; offset = 0
        for n in raw[-1]: offsets.append(offset); offset += n
        self.offsets = ids(offsets)
        edge_actor = [raw[2][p] for p in raw[3]]
        self.seat_edges = [ids([i for i, a in enumerate(edge_actor) if a == s]) for s in (0, 1)]
        global_to_local = [0]*self.e
        for s in (0, 1):
            for j, i in enumerate(self.seat_edges[s].cpu().tolist()): global_to_local[i] = j
        self.local = ids(global_to_local)
        self.parents = [self.parent[e] for e in self.seat_edges]
        self.anchor = [self.local[self.offsets[p]] for p in self.parents]
        self.levels = []
        for level in range(self.depth+1):
            edges = [i for i, p in enumerate(raw[3]) if self.masks[p].bit_count() == level]
            calls = [e for e in edges if raw[5][e] == 0]
            raises = [e for e in edges if raw[5][e] != 0]
            groups = [(c, ids([e for e in calls if raw[1][raw[3][e]] == c]))
                      for c in sorted({raw[1][raw[3][e]] for e in calls})]
            ee, rr = ids(edges), ids(raises)
            self.levels.append(dict(actor=(actor+level) % 2, edges=ee, raises=rr,
                nodes=ids([i for i, m in enumerate(self.masks) if m.bit_count() == level]),
                calls=groups, local=self.local[ee], raise_local=self.local[rr],
                active_nodes=ids(sorted({raw[3][e] for e in edges}))))
        assert all(self.masks[n].bit_count() % 2 == 0 for n in raw[6])

    def normalize(self, z, seat):
        parents = self.parents[seat]
        mass = z.new_zeros((len(z), self.n, z.shape[-1]))
        mass.index_add_(1, parents, z)
        total = mass[:, parents]
        return torch.where(total > 0, z / total.clamp_min(torch.finfo(z.dtype).tiny),
                           (1/self.degrees[parents].to(z.dtype))[None, :, None])

    def reaches(self, p, x, y):
        reaches = [x.new_zeros((len(x), self.n, x.shape[-1])), y.new_zeros((len(y), self.n, y.shape[-1]))]
        reaches[0][:, 0] = x; reaches[1][:, 0] = y
        for level in self.levels:
            rr = level['raises']; actor = level['actor']
            for seat in (0, 1):
                values = reaches[seat][:, self.parent[rr]]
                if seat == actor: values = values*p[seat][:, level['raise_local']]
                reaches[seat][:, self.child[rr]] = values
        return reaches


@torch.no_grad()
def compact_root(d, truth, x, y, budget=1e-4):
    """One support shared by all roots in the batch; each root meets the budget."""
    if not 0 <= budget < 1: raise ValueError('Invalid chance-mass budget')
    joint = x.double()[:, :, None]*d.double()[None]*y.double()[:, None, :]
    total = joint.sum((1, 2), keepdim=True)
    if not bool((total > 0).all()): raise ValueError('No compatible root chance mass')
    joint /= total
    supports = []
    for axis in (2, 1):
        marginal = joint.sum(axis)
        # Union makes the support valid for every batched PBS, not merely its mean.
        supports.append(torch.unique(torch.cat([keep_mass(row, budget/2) for row in marginal]), sorted=True))
    a, b = supports
    retained = joint[:, a][:, :, b].sum((1, 2))
    xx, yy = valid_range(x[:, a]), valid_range(y[:, b])
    return d[a][:, b].contiguous(), truth[a][:, b].contiguous(), xx, yy, dict(
        p1=a, p2=b, discarded_mass=(1-retained).clamp_min(0), full_sizes=tuple(d.shape))


class RectHalfLeaf:
    """Rectangular current-belief HALF0, computing only the requested head."""
    def __init__(self, d, truth, last, actor, chunk=1024, band=1):
        self.d, self.actor = d, actor
        call = (1-2*truth.permute(2, 0, 1))*d[None]
        self.parts = []
        self.packed = band > 1
        for group in (last//band).unique().cpu().tolist():
            ids = torch.where(last//band == group)[0]; start = int(last[ids].min())
            u = call[start:] if actor == 0 else call[start:].transpose(1, 2)
            u = u.contiguous()
            if not self.packed:
                u = u.clone(); u[1:] *= -1
                for indices in ids.split(chunk): self.parts.append((indices, u, u.flatten(0, 1)))
            else:
                for indices in ids.split(chunk):
                    at = last[indices]-start
                    claims = torch.arange(len(u), device=d.device)[None, :, None]
                    self.parts.append((indices, u, u.flatten(0, 1), at,
                        claims >= at[:, None, None], torch.where(claims == at[:, None, None], 1., -1.)))

    def value(self, rx, ry, seat):
        own, opp = (rx, ry) if self.actor == 0 else (ry, rx)
        out = (rx if seat == 0 else ry).new_zeros((len(rx), (rx if seat == 0 else ry).shape[-1]))
        for part in self.parts:
            ids, u, flat = part[:3]
            # Positive per-own-hand denominators cancel in argmax. Keep raw
            # opponent mass: this is already a counterfactual value.
            factors = opp[ids]
            if seat != self.actor:
                # The other head still evaluates counterfactual zero-own-reach
                # hands. Match the existing uniform belief convention when
                # the leaf actor's opponent factor is identically zero.
                factors = torch.where(factors.sum(-1, keepdim=True) > 0, factors,
                                      torch.ones_like(factors)/factors.shape[-1])
            q = (factors[None] @ u.transpose(1, 2)).transpose(0, 1)
            if self.packed:
                at, legal, sign = part[3:]
                q = (q*sign).masked_fill(~legal, -torch.inf)
            choice = q.argmax(1)
            if seat == self.actor:
                immediate = q.gather(1, at[:, None, None].expand(-1, 1, q.shape[-1])).squeeze(1) if self.packed else q[:, 0]
                out[ids] = .5*(immediate+q.gather(1, choice[:, None]).squeeze(1))
            else:
                weights = torch.zeros_like(q).scatter_(1, choice[:, None], own[ids][:, None])
                if self.packed:
                    weights.mul_(sign)
                    weights.scatter_add_(1, at[:, None, None].expand(-1, 1, weights.shape[-1]), own[ids][:, None])
                    out[ids] = -.5*(weights.flatten(1)@flat)
                else: out[ids] = -.5*(own[ids] @ u[0] + weights.flatten(1) @ flat)
        return out


class RectEngine:
    def __init__(self, tree, d, truth, batch=1, graph=True, leaf_chunk=1024, leaf_band=1):
        self.tree, self.d, self.truth, self.batch = tree, d, truth, batch
        self.hands = tuple(d.shape)
        self.x = d.new_zeros(batch, d.shape[0]); self.y = d.new_zeros(batch, d.shape[1])
        self.ones = (torch.ones_like(self.x), torch.ones_like(self.y))
        self.p = [d.new_empty(batch, len(tree.seat_edges[s]), self.hands[s]) for s in (0, 1)]
        self.reg = [torch.zeros_like(p) for p in self.p]
        # Only phase-zero averages are needed by the current-belief algorithm.
        self.sums = [torch.zeros_like(p) for p in self.p]
        self.counter = d.new_zeros(())
        self.u = (2*truth.permute(2, 0, 1)-1)*d[None]
        last = tree.lasts[tree.boundary].expand(batch, -1).reshape(-1)
        self.leaf = RectHalfLeaf(d, truth, last, tree.actor, leaf_chunk, leaf_band)
        self.graph_requested, self.graph = graph, None
        self.graph_seconds = 0.

    def reset(self, x, y):
        self.x.copy_(x); self.y.copy_(y); self.counter.zero_()
        for s in (0, 1):
            self.reg[s].zero_(); self.sums[s].zero_()
            self.p[s].copy_(self.tree.normalize(self.reg[s], s))

    def leaves(self, reaches, seat):
        ii = self.tree.boundary
        return self.leaf.value(reaches[0][:, ii].reshape(-1, self.hands[0]),
            reaches[1][:, ii].reshape(-1, self.hands[1]), seat).reshape(self.batch, len(ii), self.hands[seat])

    def backup(self, p, reaches, seat, leaves, best_response=False):
        tr = self.tree; h = self.hands[seat]
        v = self.d.new_zeros(self.batch, tr.n, h); own_q = torch.zeros_like(p[seat])
        if len(tr.boundary): v[:, tr.boundary] = leaves
        for level in reversed(tr.levels):
            actor, edges, rr = level['actor'], level['edges'], level['raises']
            if not len(edges): continue
            q = self.d.new_zeros(self.batch, len(edges), h)
            # Global edges at one level are consecutive.
            start = edges[0]
            for claim, ids in level['calls']:
                factor = reaches[1-seat][:, tr.parent[ids]]
                if actor != seat: factor = factor*p[actor][:, tr.local[ids]]
                payoff = self.u[claim]*(1 if actor == 1 else -1)
                q[:, ids-start] = factor @ payoff.T if seat == 0 else -(factor @ payoff)
            q[:, rr-start] = v[:, tr.child[rr]]
            if actor == seat:
                own_q[:, level['local']] = q
                if best_response:
                    # Values may be negative; do not include initial zero.
                    maxima = self.d.new_full((self.batch, tr.n, h), -torch.inf)
                    maxima.scatter_reduce_(1, tr.parent[edges][None, :, None].expand_as(q), q,
                                            reduce='amax', include_self=True)
                    # Some nodes at this depth are unexpanded leaves. Do not
                    # overwrite their supplied values with an empty maximum.
                    parents = level['active_nodes']
                    v[:, parents] = maxima[:, parents]
                else:
                    v.index_add_(1, tr.parent[edges], q*p[actor][:, level['local']])
            else: v.index_add_(1, tr.parent[edges], q)
        return v, own_q

    def step(self, observer=None):
        tr = self.tree; t = self.counter+1
        for seat in (0, 1):
            reach = tr.reaches(self.p, *self.ones)
            if seat == 0:
                for s in (0, 1): self.sums[s].add_(t*reach[s][:, tr.parents[s]]*self.p[s])
                if observer is not None: observer(self.p, self.average())
            reach[0].mul_(self.x[:, None]); reach[1].mul_(self.y[:, None])
            leaves = self.leaves(reach, seat) if len(tr.boundary) else None
            _, q = self.backup(self.p, reach, seat, leaves)
            delta = q-q[:, tr.anchor[seat]]
            mass = q.new_zeros(self.batch, tr.n, self.hands[seat]); weighted = torch.zeros_like(mass)
            mass.index_add_(1, tr.parents[seat], self.p[seat]); weighted.index_add_(1, tr.parents[seat], delta*self.p[seat])
            advantage = delta-(weighted/mass.clamp_min(torch.finfo(q.dtype).tiny))[:, tr.parents[seat]]
            scale = torch.zeros_like(mass)
            scale.scatter_reduce_(1, tr.parents[seat][None, :, None].expand_as(q), q.abs(), reduce='amax', include_self=True)
            advantage = torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:, tr.parents[seat]], advantage, 0.)
            self.reg[seat].add_(advantage).clamp_min_(0)
            self.p[seat].copy_(tr.normalize(self.reg[seat], seat))
        self.counter.add_(1)

    def average(self): return tuple(self.tree.normalize(z, s) for s, z in enumerate(self.sums))

    def prepare_graph(self, x, y):
        if self.graph is not None or not self.graph_requested or not self.d.is_cuda: return
        start = time.perf_counter(); self.reset(x, y)
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2): self.step()
        torch.cuda.current_stream().wait_stream(stream); self.reset(x, y)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): self.step()
        self.graph = graph; self.reset(x, y)
        self.graph_seconds = time.perf_counter()-start

    @torch.no_grad()
    def run(self, x, y, updates, draws=None, trace=False, log=None):
        if updates < 1: raise ValueError('Need positive update budget')
        self.prepare_graph(x, y); self.reset(x, y)
        if draws is None: draws = torch.full((self.batch,), updates, device=self.d.device, dtype=torch.long)
        if not bool(((draws >= 1)&(draws <= updates)).all()): raise ValueError('Draw outside update range')
        chosen = [torch.zeros_like(p) for p in self.p]; belief = [torch.zeros_like(p) for p in self.p]
        wanted = set(draws.cpu().tolist()); traces, beliefs = [], []
        for it in range(1, updates+1):
            def observe(p, b):
                mask = (draws == it)[:, None, None]
                for s in (0, 1):
                    chosen[s].copy_(torch.where(mask, p[s], chosen[s])); belief[s].copy_(torch.where(mask, b[s], belief[s]))
                if trace: traces.append(tuple(z.clone() for z in p)); beliefs.append(tuple(z.clone() for z in b))
            if self.graph is not None and it not in wanted and not trace: self.graph.replay()
            else: self.step(observe if it in wanted or trace else None)
            if log and (it == 1 or it % 64 == 0): log(update=it, updates=updates)
        return dict(sampled_policy=tuple(chosen), belief_policy=tuple(belief), average=self.average(),
                    trace=traces, belief_trace=beliefs)

    def values(self, policy=None, br=False):
        p = self.average() if policy is None else policy; reach = self.tree.reaches(p, self.x, self.y)
        values = []
        for s, mass in enumerate((self.y@self.d.T, self.x@self.d)):
            leaves = self.leaves(reach, s) if len(self.tree.boundary) else None
            v, _ = self.backup(p, reach, s, leaves, best_response=br)
            values.append(v[:, 0]/mass.clamp_min(1e-30))
        return tuple(values)

    def frontier_scores(self, deviation=False):
        """Approximate reply reach with frozen current HALF0 leaf estimates."""
        tr = self.tree; p = self.average(); reach = tr.reaches(p, self.x, self.y)
        ii = tr.boundary; root = (self.x*(self.y@self.d.T)).sum(1, keepdim=True)
        def mass(r): return ((r[0][:, ii]@self.d)*r[1][:, ii]).sum(-1)/root.clamp_min(1e-30)
        score = mass(reach); dev = torch.zeros_like(score)
        if deviation:
            for seat in (0, 1):
                leaves = self.leaves(reach, seat)
                _, q = self.backup(p, reach, seat, leaves, best_response=True)
                maxima = q.new_full((self.batch, tr.n, self.hands[seat]), -torch.inf)
                maxima.scatter_reduce_(1, tr.parents[seat][None, :, None].expand_as(q), q, reduce='amax', include_self=True)
                # Tie splitting is an allocation heuristic, not a new attacker.
                greedy = tr.normalize((q == maxima[:, tr.parents[seat]]).to(q.dtype), seat)
                profile = list(p); profile[seat] = greedy
                dev = torch.maximum(dev, mass(tr.reaches(profile, self.x, self.y)))
        return score, dev
