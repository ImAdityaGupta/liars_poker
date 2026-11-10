"""Isolated PBS value/search optimizations. No changes to the production recipe.

FactoredLeafCache is an algebraic rearrangement of the existing rich model.
CompactValue is a different model and must be fitted and evaluated separately.
"""
import torch
from torch import nn
from scripts.pbs18_value_v2 import FeatureValueNet, valid_range
from scripts.pbs55_runtime import TargetEngine


class CompactValue(FeatureValueNet):
    """Full range factors + blocker-corrected count/event marginals (616 for 5v5)."""
    def __init__(self, deal, truth, counts, width=512):
        super().__init__(deal, truth, counts, width=width, rich=False)
        indicators = [(counts == n).float() for n in range(1, 5)]
        pairs = (counts >= 2).sum(1)
        indicators += [(pairs >= 1).float()[:, None], (pairs >= 2).float()[:, None],
                       (counts >= 3).any(1).float()[:, None]]
        self.register_buffer('hand_summary', torch.cat(indicators, 1))
        self.input_size = self.k + 1 + 2*self.h + 2*self.hand_summary.shape[1]
        self.trunk[0] = nn.Linear(self.input_size, width, device=deal.device, dtype=deal.dtype)

    def features(self, last, x, y, actor):
        x, y = valid_range(x), valid_range(y)
        a = actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),), actor)
        swap = (a == 1)[:, None]
        x, y = torch.where(swap, y, x), torch.where(swap, x, y)
        m0, m1 = self.marginals(x, y)
        f = torch.cat((nn.functional.one_hot(last+1, self.k+1).to(x.dtype), x, y,
                       m0@self.hand_summary, m1@self.hand_summary), 1)
        return f, x, y, swap

    def nonterminal(self, last, x, y, actor):
        """Tree-boundary path: reuse marginals and omit impossible terminal work.

        Caller must use this only for Tree.boundary, which excludes final CALLs.
        The public forward() retains the exact terminal override.
        """
        x, y = valid_range(x), valid_range(y)
        a = actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),), actor)
        swap = (a == 1)[:, None]
        x, y = torch.where(swap, y, x), torch.where(swap, x, y)
        m0, m1 = self.marginals(x, y)
        f = torch.cat((nn.functional.one_hot(last+1, self.k+1).to(x.dtype), x, y,
                       m0@self.hand_summary, m1@self.hand_summary), 1)
        raw = self.trunk(f)
        v0, v1 = raw[:, :self.h], raw[:, self.h:]
        shift = ((v0*m0).sum(1)+(v1*m1).sum(1))[:, None]/2
        v0, v1 = v0-shift, v1-shift
        return torch.where(swap, v1, v0), torch.where(swap, v0, v1)


class CompactTargetEngine(TargetEngine):
    def __init__(self, tree, net, batch, values=True, graph=True):
        assert not len(tree.boundary) or bool((tree.lasts[tree.boundary] < tree.k-1).all())
        super().__init__(tree, net.nonterminal, batch, values, graph)


class FactoredLeafCache:
    """Cache first-layer contributions by own action sequence, never by posterior.

Tree reach factors share a value whenever that player's own action sequence is
identical. Opponent actions can still change the joint posterior and outputs.
One alternating CFR update changes only that player's range contributions.
"""
    def __init__(self, tree, net, batch):
        self.tree, self.net, self.batch = tree, net, batch
        self.actor = (tree.actor + tree.depth) % 2
        h, k = net.h, net.k
        w = net.trunk[0].weight.detach()
        start = k+1
        # Feature order: last, x,y,sqrt(x),sqrt(y),log(x),log(y),odds(y),odds(x).
        self.weights = []
        for role in (0, 1):
            slices = [w[:, start+(role+2*j)*h:start+(role+2*j+1)*h] for j in range(3)]
            odds_start = start+6*h+(1-role)*h*k
            self.weights.append((torch.cat(slices, 1).T.contiguous(),
                                 w[:, odds_start:odds_start+h*k].T.contiguous()))
        self.last_embedding = (w[:, tree.lasts[tree.boundary]+1].T + net.trunk[0].bias).detach()
        self.representatives, self.inverse = [], []
        boundary = tree.boundary.cpu().tolist()
        for seat in (0, 1):
            lookup, representatives, inverse = {}, [], []
            for node in boundary:
                claims = [i for i in range(tree.remaining) if tree.masks[node] >> i & 1]
                # An action includes the infoset where it was chosen: the same
                # raise after two different opposing raises is NOT shared.
                key = tuple(tuple(claims[:i+1]) for i in range(len(claims))
                            if (tree.actor+i) % 2 == seat)
                if key not in lookup:
                    lookup[key] = len(representatives)
                    representatives.append(node)
                inverse.append(lookup[key])
            self.representatives.append(torch.tensor(representatives, device=tree.device, dtype=torch.long))
            self.inverse.append(torch.tensor(inverse, device=tree.device, dtype=torch.long))
        self.ranges, self.embeddings = [None, None], [None, None]

    def update(self, reaches, seat):
        net = self.net
        raw = reaches[seat][:, self.representatives[seat]]
        factors = valid_range(raw.reshape(-1, net.h))
        role = seat ^ self.actor
        small_w, odds_w = self.weights[role]
        mass = factors @ (net.deal if role == 0 else net.deal.T)
        odds = ((factors @ net.truth_projection).reshape(-1, net.h, net.k)
                / mass.clamp_min(1e-30)[:, :, None]).flatten(1)
        small = torch.cat((factors, factors.sqrt(), torch.log(factors.clamp_min(1e-6))/14), 1)
        embedding = small@small_w + odds@odds_w
        factors = factors.reshape(self.batch, -1, net.h)
        embedding = embedding.reshape(self.batch, -1, net.width)
        if self.ranges[seat] is None:
            self.ranges[seat], self.embeddings[seat] = factors.clone(), embedding.clone()
        else:
            self.ranges[seat].copy_(factors)
            self.embeddings[seat].copy_(embedding)

    def predictions(self):
        net = self.net
        # Canonical actor orientation, as in the original value model.
        a, b = self.actor, 1-self.actor
        x = self.ranges[a][:, self.inverse[a]].reshape(-1, net.h)
        y = self.ranges[b][:, self.inverse[b]].reshape(-1, net.h)
        z = (self.embeddings[a][:, self.inverse[a]] + self.embeddings[b][:, self.inverse[b]]
             + self.last_embedding).reshape(-1, net.width)
        raw = net.trunk[1:](z)
        v0, v1 = raw[:, :net.h], raw[:, net.h:]
        m0, m1 = net.marginals(x, y)
        shift = ((v0*m0).sum(1)+(v1*m1).sum(1))[:, None]/2
        v0, v1 = v0-shift, v1-shift
        values = (v0, v1) if self.actor == 0 else (v1, v0)
        return tuple(v.reshape(self.batch, -1, net.h) for v in values)

    def counterfactual(self, reaches):
        values = self.predictions()
        return tuple(values[s] * (reaches[1-s][:, self.tree.boundary] @
                     (self.tree.d.T if s == 0 else self.tree.d)) for s in (0, 1))


class CachedTargetEngine(TargetEngine):
    def __init__(self, tree, net, batch, values=True, graph=True):
        # Populate stable cache buffers before CUDA capture; reset every new solve.
        self.cache = None
        super().__init__(tree, net, batch, values, graph=False)
        if len(tree.boundary):
            self.cache = FactoredLeafCache(tree, net, batch)
        self.reset()
        if graph and tree.device.type == 'cuda':
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2): self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.reset()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph): self.step()
            self.reset()

    def reset(self):
        super().reset()
        if self.cache is not None:
            r = self.tree.reaches(self.p, self.x, self.y)
            for s in (0, 1): self.cache.update(r, s)

    def step(self):
        tree = self.tree
        for s in (0, 1):
            r = tree.reaches(self.p, self.x, self.y)
            if self.cache is not None:
                # The preceding update changed 1-s. Initial reset fills both.
                self.cache.update(r, 1-s)
                v, q = tree.backup(self.p, r, leaf_values=self.cache.counterfactual(r))
            else:
                v, q = tree.backup(self.p, r)
            if s == 0 and self.values:
                for player, mass in enumerate((self.y@tree.d.T, self.x@tree.d)):
                    self.targets[player].add_(self.counter*v[player][:, 0]/mass.clamp_min(1e-30))
            ix = self.masks[s]
            self.reg[:, ix] = (self.reg[:, ix]+q[s][:, ix]-v[s][:, tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)
        self.chosen.copy_(torch.where((self.counter == self.draws)[:, None, None], self.p, self.chosen))
