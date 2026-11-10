"""Isolated critic-bound, full-support and search-query-data experiments."""
import torch
from scripts.pbs18_core import Tree
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_block_learning import row, draw_iterations, split_mask
from scripts.pbs30_runtime import FastValue, Engine
from scripts.pbs30_batched_eval import EvaluationSearch


class RecipeValue(FastValue):
    def __init__(self, *args, bounded=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.bounded = bounded

    def from_features(self, f, x, y, swap):
        if not self.bounded:
            return super().from_features(f, x, y, swap)
        # Center first, then contract both heads together. This preserves the
        # weighted zero-sum identity AND bounds every defined conditional value.
        a, b = super().from_features(f, x, y, torch.zeros_like(swap))
        a = torch.where(y@self.deal.T > 0, a, 0.)
        b = torch.where(x@self.deal > 0, b, 0.)
        scale = torch.maximum(a.abs().amax(1), b.abs().amax(1)).clamp_min(1)[:, None]
        a, b = a/scale, b/scale
        return torch.where(swap, b, a), torch.where(swap, a, b)


class SupportTree(Tree):
    """Regret matching over intended actions, followed by an epsilon tremble.

    A pure intended action actually plays (1-eps)*action + eps*uniform.
    Regret updates therefore use the corresponding transformed action values.
    """
    def __init__(self, *args, epsilon=0., **kwargs):
        super().__init__(*args, **kwargs)
        assert 0 <= epsilon < 1
        self.epsilon = epsilon

    def normalize_strategy(self, q):
        p = super().normalize_strategy(q)
        if not self.epsilon:
            return p
        return (1-self.epsilon)*p+self.epsilon*self.uniform

    def regret_q(self, q):
        if not self.epsilon:
            return q
        uniform_value = q.new_zeros((len(q), self.n, self.h))
        uniform_value.index_add_(1, self.parent, q*self.uniform)
        return (1-self.epsilon)*q+self.epsilon*uniform_value[:, self.parent]

    def normalize_average(self, q):
        # The accumulated strategies already contain the tremble.
        return super().normalize_strategy(q)


class RecipeSearch(EvaluationSearch):
    def __init__(self, *args, epsilon=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.epsilon = epsilon
        self.recipe = dict(bounded=self.net.bounded, epsilon=epsilon, bound='joint_radial_v1')

    def tree(self, last, actor):
        key = (last, actor)
        if key not in self.trees:
            self.trees[key] = SupportTree(self.d, self.t, last, actor, depth=2, epsilon=self.epsilon)
        return self.trees[key]


class QueryReservoir:
    """Uniform reservoir of candidate boundary beliefs from sampled iterates.

    Leaves are sampled uniformly, independently of the action actually played.
    This records queries, not labels. Independent subsolves provide the labels.
    """
    def __init__(self, capacity=16384, seed=171701):
        self.capacity = capacity
        self.data = None
        self.keys = torch.empty(0)
        self.seen = 0
        self.impossible = 0
        self.seed = seed
        self.generators = {}

    def generator(self, device):
        key = str(device)
        if key not in self.generators:
            self.generators[key] = torch.Generator(device=device).manual_seed(self.seed)
        return self.generators[key]

    @torch.no_grad()
    def __call__(self, tree, policy, x, y):
        if not len(tree.boundary):
            return
        reaches = tree.reaches(policy, x, y)
        rows = torch.arange(len(x), device=x.device)
        nodes = tree.boundary[torch.randint(len(tree.boundary), (len(x),), device=x.device, generator=self.generator(x.device))]
        xx = valid_range(reaches[0][rows, nodes])
        yy = valid_range(reaches[1][rows, nodes])
        live = (xx.double()*(yy.double()@tree.d.double().T)).sum(1) > 0
        self.impossible += int((~live).sum())
        incoming = dict(last=tree.lasts[nodes][live].cpu(), actor=tree.actors[nodes][live].cpu(),
                        x=xx[live].cpu(), y=yy[live].cpu())
        self.seen += int(live.sum())
        keys = torch.rand(len(incoming['last']), generator=self.generator('cpu'))
        if self.data is None:
            self.data, self.keys = incoming, keys
        else:
            self.data = {k: torch.cat((self.data[k], incoming[k])) for k in incoming}
            self.keys = torch.cat((self.keys, keys))
        if len(self.keys) > self.capacity:
            ids = self.keys.topk(self.capacity, largest=False).indices
            self.keys = self.keys[ids]
            self.data = {k: v[ids] for k, v in self.data.items()}

    def take(self, n):
        ids = self.keys.topk(min(n, len(self.keys)), largest=False).indices
        return {k: v[ids] for k, v in self.data.items()}


@torch.no_grad()
def label_queries(search, requests, updates=512, log=lambda **kw: None):
    records = []
    device = search.d.device
    for last, actor in sorted(set(zip(requests['last'].tolist(), requests['actor'].tolist()))):
        ids = ((requests['last'] == last)&(requests['actor'] == actor)).nonzero().flatten()
        for ix in ids.split(search.batch(last, actor)):
            x, y = requests['x'][ix].to(device), requests['y'][ix].to(device)
            result = search.solve(last, actor, x, y, updates, values=True)
            records.append(row(search.tree(last, actor), x, y, result['values']))
        log(kind='query_teacher_group', last=last, actor=actor, roots=len(ids))
    if not records:
        raise ValueError('No compatible query roots available')
    return {k: torch.cat([r[k] for r in records]) for k in records[0]}


def mix_data(trajectory, query):
    """Half of non-opening fit mass from each source before replay balancing."""
    query = {k: v.clone() for k, v in query.items()}
    query['count'].fill_(float(trajectory['count'][trajectory['last'] >= 0].sum())/len(query['count']))
    return {k: torch.cat((trajectory[k], query[k])) for k in trajectory}


@torch.no_grad()
def audit(net, data, heldout=True):
    ids = split_mask(data).nonzero().flatten() if heldout else torch.arange(len(data['last']))
    sums, counts, violations, total, max_abs = {}, {}, 0, 0, 0.
    device = net.deal.device
    for ix in ids.split(512):
        last, actor = data['last'][ix].to(device), data['actor'][ix].to(device)
        x, y = data['x'][ix].to(device), data['y'][ix].to(device)
        pred = net(last, x, y, actor)
        for s, own in enumerate((x, y)):
            compatible = (y@net.deal.T if s == 0 else x@net.deal) > 0
            err = (pred[s]-data[f'v{s}'][ix].to(device)).square()
            for label, mask in (
                ('all', compatible), ('positive_own', compatible&(own > 0)),
                ('zero_own', compatible&(own == 0)), ('early', compatible&(last[:, None] < 10)),
                ('middle', compatible&(last[:, None] >= 10)&(last[:, None] < 20)),
                ('late', compatible&(last[:, None] >= 20))):
                sums[label] = sums.get(label, 0.)+float(err[mask].sum())
                counts[label] = counts.get(label, 0)+int(mask.sum())
            violations += int(((pred[s].abs() > 1.001)&compatible).sum())
            total += int(compatible.sum())
            max_abs = max(max_abs, float(torch.where(compatible, pred[s].abs(), 0).max()))
    return dict(rmse={k: (sums[k]/counts[k])**.5 if counts[k] else None for k in sums},
                counts=counts, rows=len(ids), out_of_bounds=violations/max(1, total), max_abs=max_abs)
