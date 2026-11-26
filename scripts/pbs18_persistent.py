"""Persistent CALL/M tree with exact historical completion on newly added rows.

Diagnostic scope: symmetric games, unprotected opening, uniform legal suffix.
Uses the production MemoryChoiceEngine. M can equal that suffix's exact payoff
or a specified perturbation; played continuation always remains the suffix.
"""
from pathlib import Path
import numpy as np
import torch

from scripts.pbs18_core import Tree
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_committed import MemoryChoiceEngine
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue


@torch.no_grad()
def uniform_suffix_model(d, truth, mix=1.):
    net = ChoiceMatrixValue(d, truth)
    matrix = torch.empty_like(net.call_utility)
    future = torch.zeros_like(matrix[0])
    for claim in range(len(matrix)-1, -1, -1):
        matrix[claim] = (net.call_utility[claim]-future.T)/(len(matrix)-claim)
        future += matrix[claim]
    net.correction.copy_(mix*(matrix-net.call_utility))
    net.prepare()
    return net.requires_grad_(False), matrix


class PersistentEngine(MemoryChoiceEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.protected is None and self.tree.last == -1 and self.tree.actor == 0
        self.frontier_sum = [self.d.new_zeros(self.batch, len(self.tree.boundary), self.hands[s]) for s in (0, 1)]

    def reset(self, x, y):
        super().reset(x, y)
        for value in getattr(self, 'frontier_sum', []): value.zero_()

    def leaves(self, reaches, seat):
        if self.updating and seat == 0:
            for s in (0, 1):
                self.frontier_sum[s].add_((self.counter+1)*reaches[s][:, self.tree.boundary]/self.base[s][:, None].clamp_min(1e-30))
        return super().leaves(reaches, seat)


def edge_keys(tree, seat):
    ids = tree.seat_edges[seat].cpu().tolist()
    parents, columns = tree.parent.cpu().tolist(), tree.column.cpu().tolist()
    return [(tree.masks[parents[e]], columns[e]) for e in ids]


@torch.no_grad()
def grow(old, tree, mode='persistent', graph=False):
    """Retain regrets; optionally retain the exact completed-policy average.

    persistent: all previous iterates are completed by uniform legal suffixes.
    reset_average: same regret transfer, but discard averaging history.
    legacy_reset: production transfer, including loss of frontier regrets.
    """
    assert mode in ('persistent', 'reset_average', 'legacy_reset')
    assert old.batch == 1, 'This first testbed transfers one opening at a time'
    assert torch.all(old.base[0] > 0) and torch.all(old.base[1] > 0)
    old.close()
    new = PersistentEngine(tree, old.d, old.truth, net=old.choice_leaf_net, graph=graph)
    new.choice_leaf_net = old.choice_leaf_net
    new.compile(*old.base)
    for seat in (0, 1):
        lookup = {key: i for i, key in enumerate(edge_keys(old.tree, seat))}
        pairs = [(lookup[key], j) for j, key in enumerate(edge_keys(tree, seat)) if key in lookup]
        if pairs:
            aa, bb = zip(*pairs)
            new.reg[seat][:, list(bb)] = old.reg[seat][:, list(aa)]
            if mode == 'persistent': new.sums[seat][:, list(bb)] = old.sums[seat][:, list(aa)]
        new.p[seat].copy_(new.normalize(new.reg[seat], seat))
    ob = {old.tree.masks[n]: i for i, n in enumerate(old.tree.boundary.cpu().tolist())}
    nb = {tree.masks[n]: i for i, n in enumerate(tree.boundary.cpu().tolist())}
    shared = [(ob[h], nb[h]) for h in ob.keys() & nb.keys()]
    if shared and mode != 'legacy_reset':
        aa, bb = zip(*shared)
        new.choice_reg[list(bb)] = old.choice_reg[list(aa)]
    new.update_choice_policy()
    if mode != 'persistent': return new
    new.counter.copy_(old.counter)
    for dst, src in zip(new.value_sum, old.value_sum): dst.copy_(src)
    if shared:
        aa, bb = zip(*shared)
        new.choice_sum[list(bb)] = old.choice_sum[list(aa)]
        for s in (0, 1): new.frontier_sum[s][:, list(bb)] = old.frontier_sum[s][:, list(aa)]
    # Historical own reach at each new node. Opponent actions never multiply
    # this quantity. At an old frontier the actor's continuation gate does.
    old_internal = {h for h, degree in zip(old.tree.masks, old.tree.degrees.cpu().tolist()) if degree > 0}
    shared_histories = ob.keys() & nb.keys()
    missing = [n for n, h in enumerate(tree.masks) if h not in old_internal and h not in shared_histories]
    ancestors, factors, is_root = [], [], []
    for n in missing:
        h = tree.masks[n]; ancestor = h
        while ancestor not in ob:
            assert ancestor, 'New node is not below an old frontier'
            ancestor ^= 1 << (ancestor.bit_length()-1)
        weight = [1., 1.]; prefix = ancestor
        for claim in range(ancestor.bit_length(), h.bit_length()):
            if h & (1 << claim):
                weight[prefix.bit_count() % 2] /= tree.k-prefix.bit_length()+1
                prefix |= 1 << claim
        ancestors.append(ob[ancestor]); factors.append(weight); is_root.append(h == ancestor)
    if missing:
        a = torch.tensor(ancestors, device=old.d.device)
        f = old.d.new_tensor(factors)
        at_root = torch.tensor(is_root, device=old.d.device)
        cont = old.choice_sum[a, 1][None]/old.base[0][:, None]
        hist = [torch.where(at_root[None, :, None], old.frontier_sum[0][:, a], cont)*f[None, :, 0, None],
                old.frontier_sum[1][:, a]*f[None, :, 1, None]]
        positions = {n: j for j, n in enumerate(missing)}
        for seat in (0, 1):
            keys = edge_keys(tree, seat)
            ids = [j for j, (h, _) in enumerate(keys) if h not in old_internal]
            if ids:
                parents = tree.parents[seat][ids].cpu().tolist()
                pos = torch.tensor([positions[n] for n in parents], device=old.d.device)
                q = 1/tree.degrees[tree.parents[seat][ids]].to(old.d)
                value = hist[seat][:, pos]*q[None, :, None]
                if seat == 0:
                    root_edge = at_root[pos]
                    old_ids = a[pos]
                    special = old.choice_sum[old_ids, 1][None]/old.base[0][:, None]*q[None, :, None]
                    call = tree.column[tree.seat_edges[seat][ids]] == 0
                    special += call[None, :, None]*old.choice_sum[old_ids, 0][None]/old.base[0][:, None]
                    value = torch.where(root_edge[None, :, None], special, value)
                new.sums[seat][:, ids] = value
        new_front = [(nb[tree.masks[n]], j) for j, n in enumerate(missing) if tree.masks[n] in nb]
        if new_front:
            dst, src = zip(*new_front)
            for s in (0, 1): new.frontier_sum[s][:, list(dst)] = hist[s][:, list(src)]
            new.choice_sum[list(dst), 1] = hist[0][0, list(src)]*new.base[0]
    return new


def engine(d, truth, net, extensions=(), *, depth=2, graph=False, engine_type=PersistentEngine):
    e = engine_type(GSGTree(truth.shape[-1], -1, 0, d.device, depth, extensions), d, truth, net=net, graph=graph)
    e.choice_leaf_net = net
    x = d.new_full((1, len(d)), 1/len(d))
    e.compile(x, x)
    return e


def save_checkpoint(path, e, extensions):
    state = dict(extensions=list(extensions), depth=e.tree.base_depth, counter=e.counter.cpu(),
                 model=e.choice_leaf_net.state_dict(), deal=e.d.cpu(), truth=e.truth.cpu())
    for key in ('reg', 'sums', 'frontier_sum', 'value_sum'):
        state[key] = [x.cpu() for x in getattr(e, key)]
    for key in ('choice_reg', 'choice_sum', 'gadget_reg', 'gadget_sum', 'gadget_p'):
        state[key] = getattr(e, key).cpu()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp'); torch.save(state, temp); temp.replace(path)


def load_checkpoint(path, device='cpu', graph=False, engine_type=PersistentEngine):
    s = torch.load(path, map_location=device, weights_only=False)
    net = ChoiceMatrixValue(s['deal'], s['truth']); net.load_state_dict(s['model']); net.prepare()
    e = engine(s['deal'], s['truth'], net, s['extensions'], depth=s['depth'], graph=graph, engine_type=engine_type)
    for key in ('reg', 'sums', 'frontier_sum', 'value_sum'):
        for a, b in zip(getattr(e, key), s[key]): a.copy_(b)
    for key in ('choice_reg', 'choice_sum', 'gadget_reg', 'gadget_sum', 'gadget_p', 'counter'):
        getattr(e, key).copy_(s[key])
    for seat in (0, 1): e.p[seat].copy_(e.normalize(e.reg[seat], seat))
    e.update_choice_policy()
    return e, s['extensions']


class ExactCompletion:
    """Independent complete-game evaluator; never scores approximate M payoffs."""
    def __init__(self, d, truth):
        self.tree = Tree(d, truth, -1, 0, shared_calls=True)
        tr = self.tree
        masks = np.array(tr.masks, dtype=np.int64)
        self.edge_lookup = np.full((1 << tr.k)*(tr.k+1), -1, dtype=np.int64)
        keys = masks[tr.parent.cpu().numpy()]*(tr.k+1)+tr.column.cpu().numpy()
        self.edge_lookup[keys] = np.arange(tr.e)
        self.node_lookup = {m: i for i, m in enumerate(tr.masks)}
        self.cache = {}

    def mapping(self, e):
        tr = e.tree; key = (tr.base_depth, tr.extensions)
        if key not in self.cache:
            take = []
            for seat in (0, 1):
                keys = np.array([h*(tr.k+1)+a for h, a in edge_keys(tr, seat)])
                take.append(torch.as_tensor(self.edge_lookup[keys], device=e.d.device))
            ff, bb, cc = [], [], []
            for j, n in enumerate(tr.boundary.cpu().tolist()):
                h = tr.masks[n]
                for col in [0]+list(range(h.bit_length()+1, tr.k+1)):
                    ff.append(self.edge_lookup[h*(tr.k+1)+col]); bb.append(j); cc.append(col == 0)
            self.cache[key] = (take, torch.tensor(ff, device=e.d.device, dtype=torch.long),
                               torch.tensor(bb, device=e.d.device, dtype=torch.long),
                               torch.tensor(cc, device=e.d.device, dtype=torch.bool))
        return self.cache[key]

    @torch.no_grad()
    def policy(self, e, average=True):
        p = self.tree.uniform.clone()
        strategy = e.average() if average else e.p
        choice = e.choice_average() if average else e.choice_p
        take, ff, bb, cc = self.mapping(e)
        for seat in (0, 1): p[:, take[seat]] = strategy[seat]
        if len(ff):
            p[:, ff] *= choice[bb, 1][None]
            p[:, ff] += cc[None, :, None]*choice[bb, 0][None]
        return p

    @torch.no_grad()
    def score(self, e):
        p = self.policy(e)
        result = self.tree.evaluate(p, *e.base)
        return dict(gap_percent=float(result['gap_percent'][0]),
                    p1_win_percent=float(result['p1_win'][0]),
                    p2_win_percent=float(result['p2_win'][0]), ev=float(result['ev'][0]))
