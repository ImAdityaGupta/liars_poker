"""Isolated compact PBS runtime: shared masses and single-seat backups.

Same CFR update and hidden-iterate sampling rules. Reconstructing raw mass
from normalised mass changes floating-point rounding, not the real arithmetic.
"""
import torch
from scripts.pbs18_core import Tree, normalize
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_value_speed import CompactValue
from scripts.pbs55_runtime import TargetEngine, TrainingSearch
from scripts.pbs69_fast_eval import DispatchSearch


class SharedCompactValue(CompactValue):
    def counterfactual(self, last, raw_x, raw_y, actor):
        """Nonterminal predictions times raw opponent-compatible mass."""
        x, y = valid_range(raw_x), valid_range(raw_y)
        sx, sy = raw_x.sum(-1, keepdim=True), raw_y.sum(-1, keepdim=True)
        if actor == 1:
            x, y, sx, sy = y, x, sy, sx
        mass0, mass1 = y @ self.deal.T, x @ self.deal
        m0, m1 = normalize(x * mass0), normalize(y * mass1)
        f = torch.cat((torch.nn.functional.one_hot(last + 1, self.k + 1).to(x.dtype),
                       x, y, m0 @ self.hand_summary, m1 @ self.hand_summary), 1)
        raw = self.trunk(f)
        v0, v1 = raw[:, :self.h], raw[:, self.h:]
        shift = ((v0*m0).sum(1)+(v1*m1).sum(1))[:, None]/2
        # A zero raw factor has zero counterfactual mass even though the network
        # uses a uniform fallback for its otherwise undefined input range.
        values = ((v0-shift)*(mass0*sy), (v1-shift)*(mass1*sx))
        return values if actor == 0 else values[::-1]


class SharedMassTree(Tree):
    def leaves(self, r, model):
        if not len(self.boundary):
            return None
        ids = self.boundary
        b = len(r[0])
        last = self.lasts[ids].expand(b, -1).reshape(-1)
        values = model.counterfactual(last, r[0][:, ids].reshape(-1, self.h),
            r[1][:, ids].reshape(-1, self.h), (self.actor+self.depth) % 2)
        return tuple(v.reshape(b, -1, self.h) for v in values)

    def backup(self, p, r, model=None, br=None, leaf_values=None):
        if model is not None and leaf_values is None:
            leaf_values = self.leaves(r, model)
            model = None
        return super().backup(p, r, model=model, br=br, leaf_values=leaf_values)

    def backup_seat(self, p, r, seat, model=None):
        """Same arithmetic order as Tree.backup for the requested seat."""
        b = len(p)
        v = p.new_zeros((b, self.n, self.h))
        q = p.new_zeros((b, self.e, self.h))
        if len(self.boundary):
            v[:, self.boundary] = self.leaves(r, model)[seat]
        for depth in range(len(self.levels)-1, -1, -1):
            level = self.levels[depth]
            calls, raises, edges, actor = (level[k] for k in ('calls', 'raises', 'edges', 'actor'))
            if self.shared_calls:
                for claim, ids in self.call_groups[depth]:
                    parents = self.parent[ids]
                    u = self.claim_u[claim]*(1 if actor == 1 else -1)
                    factor = r[1-seat][:, parents]*(p[:, ids] if actor != seat else 1)
                    q[:, ids] = factor @ u.T if seat == 0 else -(factor @ u)
            else:
                par = self.parent[calls]
                factor = r[1-seat][:, par]*(p[:, calls] if actor != seat else 1)
                q[:, calls] = (torch.einsum('cij,bcj->bci', self.call_u[depth], factor)
                    if seat == 0 else -torch.einsum('cij,bci->bcj', self.call_u[depth], factor))
            q[:, raises] = v[:, self.child[raises]]
            v.index_add_(1, self.parent[edges], q[:, edges]*(p[:, edges] if actor == seat else 1))
        return v, q


class SharedCompactEngine(TargetEngine):
    def __init__(self, tree, net, batch, values=True, graph=True):
        super().__init__(tree, net, batch, values, graph=False)
        self.root_mass = [torch.empty_like(self.x), torch.empty_like(self.y)]
        self.reset()
        if graph and tree.device.type == 'cuda':
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.reset()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.step()
            self.reset()

    def reset(self):
        super().reset()
        self.root_mass[0].copy_((self.y @ self.tree.d.T).clamp_min(1e-30))
        self.root_mass[1].copy_((self.x @ self.tree.d).clamp_min(1e-30))

    def step(self):
        tree = self.tree
        model = self.net if len(tree.boundary) else None
        for seat in (0, 1):
            reach = tree.reaches(self.p, self.x, self.y)
            if seat == 0 and self.values:
                both_v, both_q = tree.backup(self.p, reach, model=model)
                for s in (0, 1):
                    self.targets[s].add_(self.counter*both_v[s][:, 0]/self.root_mass[s])
                v, q = both_v[seat], both_q[seat]
            else:
                v, q = tree.backup_seat(self.p, reach, seat, model=model)
            ix = self.masks[seat]
            self.reg[:, ix] = (self.reg[:, ix]+q[:, ix]-v[:, tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)
        self.chosen.copy_(torch.where((self.counter == self.draws)[:, None, None], self.p, self.chosen))


class SharedTreeMixin:
    def tree(self, last, actor):
        key = (last, actor)
        if key not in self.trees:
            self.trees[key] = SharedMassTree(self.d, self.t, last, actor, depth=2)
        return self.trees[key]


class SharedCompactSearch(SharedTreeMixin, TrainingSearch):
    engine_class = SharedCompactEngine


class SharedCompactDispatch(SharedTreeMixin, DispatchSearch):
    engine_class = SharedCompactEngine
