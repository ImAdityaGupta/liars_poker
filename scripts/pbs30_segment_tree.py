"""Optional deterministic segmented reductions for the packed local tree.

Public-node outgoing edges are contiguous. Their sums need no atomic scatter.
This backend must be used for BOTH attacker queries and deployed search.
"""
import torch
from scripts.pbs18_core import Tree


class SegmentTree(Tree):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lengths = self.degrees.long()[None]
        self.level_lengths = [self.degrees[level['nodes']].long()[None] for level in self.levels]
        assert int(self.lengths.sum()) == self.e
        assert all(int(n.sum()) == len(level['edges']) for n, level in zip(self.level_lengths, self.levels))

    def normalize_strategy(self, q):
        sums = torch.segment_reduce(q, 'sum', lengths=self.lengths.expand(len(q), -1), axis=1, unsafe=True)
        scale = torch.where((sums > 0) & (sums < 1e-20), 1e20, 1.)
        denominator = torch.where(sums > 0, sums*scale, torch.ones_like(sums))
        return torch.where(sums[:, self.parent] > 0,
                           q*scale[:, self.parent]/denominator[:, self.parent], self.uniform)

    def backup(self, p, r, model=None, br=None, leaf_values=None):
        if br is not None:
            return super().backup(p, r, model, br, leaf_values)
        b = len(p)
        v = [p.new_zeros((b, self.n, self.h)) for _ in range(2)]
        q = [p.new_zeros((b, self.e, self.h)) for _ in range(2)]
        if len(self.boundary):
            assert model is not None or leaf_values is not None
            ids = self.boundary
            if leaf_values is not None:
                for seat in (0, 1):
                    v[seat][:, ids] = leaf_values[seat]
            else:
                last = self.lasts[ids].expand(b, -1).reshape(-1)
                values = model(last, r[0][:, ids].reshape(-1, self.h),
                               r[1][:, ids].reshape(-1, self.h), (self.actor+self.depth) % 2)
                for seat in (0, 1):
                    mass = r[1-seat][:, ids]@(self.d.T if seat == 0 else self.d)
                    v[seat][:, ids] = values[seat].reshape(b, -1, self.h)*mass
        for depth in range(len(self.levels)-1, -1, -1):
            level = self.levels[depth]
            call, raises, edges, actor = level['calls'], level['raises'], level['edges'], level['actor']
            par = self.parent[call]
            q[0][:, call] = torch.einsum('cij,bcj->bci', self.call_u[depth], r[1][:, par]*(p[:, call] if actor == 1 else 1))
            q[1][:, call] = -torch.einsum('cij,bci->bcj', self.call_u[depth], r[0][:, par]*(p[:, call] if actor == 0 else 1))
            for seat in (0, 1):
                q[seat][:, raises] = v[seat][:, self.child[raises]]
                values = q[seat][:, edges]*(p[:, edges] if actor == seat else 1)
                total = torch.segment_reduce(values, 'sum', lengths=self.level_lengths[depth].expand(b, -1), axis=1, unsafe=True)
                v[seat][:, level['nodes']] += total
        return v, q
