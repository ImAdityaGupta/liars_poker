"""Direct two-action CFR+ arrays; generic Tree is used only for I/O layout.

The root player's actions are CALL, raises; the opponent's reply array is
[first raise, CALL or later raise, hand]. Neural inference uses only legal
nonterminal pairs. Exact CALL matrices cover every terminal edge.
"""
import time
from collections import OrderedDict
import torch
from scripts.pbs_compact_runtime import SharedMassTree


class TwoActionEngine:
    def __init__(self, tree, net, batch, values=True, graph=True):
        assert tree.depth == min(2, tree.remaining)
        self.tree, self.net, self.values = tree, net, values
        self.a, self.b = tree.actor, 1-tree.actor
        self.n, self.h = tree.remaining, tree.h
        self.x = tree.d.new_full((batch, self.h), 1/self.h)
        self.y = self.x.clone()
        n, h = self.n, self.h
        self.p0 = tree.d.new_zeros((batch, n+1, h))
        self.p1 = tree.d.new_zeros((batch, n, n, h))
        self.reg0, self.reg1 = torch.zeros_like(self.p0), torch.zeros_like(self.p1)
        self.chosen0, self.chosen1 = torch.zeros_like(self.p0), torch.zeros_like(self.p1)
        self.counter = tree.d.new_zeros(())
        self.draws = torch.ones(batch, dtype=torch.long, device=tree.device)
        self.targets = [torch.zeros_like(self.x), torch.zeros_like(self.y)]
        self.root_mass = [torch.empty_like(self.x), torch.empty_like(self.y)]
        self.d = tree.d if self.a == 0 else tree.d.T
        truth = tree.t if self.a == 0 else tree.t.transpose(0, 1)
        self.u = ((2*truth[:, :, tree.last+1:]-1)*self.d[:, :, None]).permute(2, 0, 1).contiguous()
        self.call = -(2*truth[:, :, max(tree.last, 0)]-1)*self.d
        self.has_call = tree.last >= 0
        self.legal0 = tree.d.new_ones((1, n+1, 1)); self.legal0[:, 0] = float(self.has_call)
        row = torch.arange(n, device=tree.device)[:, None]
        col = torch.arange(n, device=tree.device)[None, :]
        self.legal1 = ((col == 0) | (col > row))[None, :, :, None]
        self.ni, self.nj = torch.where((col > row) & (col < n-1))
        self.leaf_last = (self.nj+tree.last+1).expand(batch, -1).reshape(-1)
        self.root_edges = tree.levels[0]['edges']
        self.root_cols = torch.where(tree.column[self.root_edges] == 0, 0,
                                    tree.column[self.root_edges]-tree.last-1)
        replies = tree.levels[1]['edges'] if len(tree.levels)>1 else self.root_edges[:0]
        self.reply_edges = replies
        self.reply_i = tree.lasts[tree.parent[replies]]-tree.last-1
        self.reply_j = torch.where(tree.column[replies] == 0, 0,
                                  tree.column[replies]-tree.last-2)
        self.uniform0 = torch.zeros_like(self.p0[:1]); self.uniform1 = torch.zeros_like(self.p1[:1])
        self.uniform0[:, self.root_cols] = tree.uniform[:, self.root_edges].to(tree.d.dtype)
        self.uniform1[:, self.reply_i, self.reply_j] = tree.uniform[:, replies].to(tree.d.dtype)
        self.graph = None
        self.reset()
        if graph and tree.device.type == 'cuda':
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2): self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.reset(); self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph): self.step()
            self.reset()

    def reset(self):
        self.p0.copy_(self.uniform0); self.p1.copy_(self.uniform1)
        self.reg0.zero_(); self.reg1.zero_(); self.counter.zero_()
        self.chosen0.zero_(); self.chosen1.zero_()
        for value in self.targets: value.zero_()
        self.root_mass[0].copy_((self.y@self.tree.d.T).clamp_min(1e-30))
        self.root_mass[1].copy_((self.x@self.tree.d).clamp_min(1e-30))

    @staticmethod
    def normalize(reg, legal, uniform, axis):
        reg = reg*legal
        mass = reg.sum(axis, keepdim=True)
        scale = torch.where((mass>0)&(mass<1e-20), 1e20, 1.)
        return torch.where(mass>0, (reg*scale)/torch.where(mass>0, mass*scale, 1.), uniform)

    def unpack(self, p):
        p0, p1 = torch.zeros_like(self.p0[:len(p)]), torch.zeros_like(self.p1[:len(p)])
        p0[:, self.root_cols] = p[:, self.root_edges]
        p1[:, self.reply_i, self.reply_j] = p[:, self.reply_edges]
        return p0, p1

    def pack(self, p0, p1):
        # Deeper forced CALLs are probability one and have no learned regrets.
        p = self.tree.uniform.to(p0.dtype).expand(len(p0), -1, -1).clone()
        p[:, self.root_edges] = p0[:, self.root_cols]
        p[:, self.reply_edges] = p1[:, self.reply_i, self.reply_j]
        return p

    def backup(self, need=None):
        """Return root action CFVs, reply action CFVs, root values (global seats)."""
        x, y = (self.x, self.y) if self.a == 0 else (self.y, self.x)
        first = x[:, None]*self.p0[:, 1:]
        leaves = None
        if len(self.ni):
            xx = first[:, self.ni].reshape(-1, self.h)
            yy = (y[:, None]*self.p1[:, self.ni, self.nj]).reshape(-1, self.h)
            raw = (xx, yy) if self.a == 0 else (yy, xx)
            leaves = self.leaf_values(raw, need)
            leaves = [v.reshape(len(x), -1, self.h) for v in leaves]
        q0 = q1 = va = vb = None
        if need is None or need == self.a:
            reply = torch.zeros_like(self.p1)
            if self.n:
                reply[:, :, 0] = torch.einsum('nij,bnj->bni', self.u, y[:, None]*self.p1[:, :, 0])
            if leaves is not None: reply[:, self.ni, self.nj] = leaves[self.a]
            if self.n>1:
                reply[:, :-1, -1] = (y[:, None]*self.p1[:, :-1, -1])@(-self.u[-1]).T
            q0 = torch.cat(((y@self.call.T)[:, None]*float(self.has_call), reply.sum(2)), 1)
            va = (q0*self.p0).sum(1)
        if need is None or need == self.b:
            q1 = torch.zeros_like(self.p1)
            if self.n: q1[:, :, 0] = -torch.einsum('nij,bni->bnj', self.u, first)
            if leaves is not None: q1[:, self.ni, self.nj] = leaves[self.b]
            if self.n>1: q1[:, :-1, -1] = first[:, :-1]@self.u[-1]
            vb = (q1*self.p1).sum((1, 2))-(x*self.p0[:, 0])@self.call
        values = (va, vb) if self.a == 0 else (vb, va)
        return q0, q1, values

    def leaf_values(self, raw, need):
        return self.net.counterfactual(self.leaf_last, *raw, self.a)

    def advance(self, iteration):
        if self.graph: self.graph.replay()
        else: self.step()

    def seed(self, policy, strength, mode='policy_mass'):
        """Initialise from a full hybrid profile, with counterfactual scaling.

        policy_mass: positive pseudo-regrets proportional to the proposal, so
        regret matching initially reproduces it on nonzero-mass hands.
        deviation: initial positive advantages against the proposed frontier.
        Only subsequent real iterates enter targets and linear deployment draws.
        """
        p0, p1 = self.unpack(policy)
        self.p0[:len(policy)].copy_(p0); self.p1[:len(policy)].copy_(p1)
        self.p0[len(policy):].copy_(p0[-1:]); self.p1[len(policy):].copy_(p1[-1:])
        if strength:
            if mode == 'policy_mass':
                x = self.x if self.a == 0 else self.y
                reply_mass = (x[:, None]*self.p0[:, 1:])@self.d
                self.reg0.copy_(strength*self.root_mass[self.a][:, None]*self.p0)
                self.reg1.copy_(strength*reply_mass[:, :, None]*self.p1)
            elif mode == 'deviation':
                q0, q1, v = self.backup()
                self.reg0.copy_((strength*(q0-v[self.a][:, None])).clamp_min(0)*self.legal0)
                self.reg1.copy_((strength*(q1-(q1*self.p1).sum(2, keepdim=True))).clamp_min(0)*self.legal1)
            else: raise ValueError(mode)
            self.p0.copy_(self.normalize(self.reg0, self.legal0, self.uniform0, 1))
            self.p1.copy_(self.normalize(self.reg1, self.legal1, self.uniform1, 2))

    def step(self):
        for seat in (0, 1):
            q0, q1, v = self.backup(None if seat == 0 and self.values else seat)
            if seat == 0 and self.values:
                for s in (0, 1): self.targets[s].add_(self.counter*v[s]/self.root_mass[s])
            if seat == self.a:
                self.reg0.add_(q0-v[seat][:, None]).clamp_min_(0)
                self.p0.copy_(self.normalize(self.reg0, self.legal0, self.uniform0, 1))
            else:
                self.reg1.add_(q1-(q1*self.p1).sum(2, keepdim=True)).clamp_min_(0)
                self.p1.copy_(self.normalize(self.reg1, self.legal1, self.uniform1, 2))
        self.counter.add_(1)
        select = self.counter == self.draws
        self.chosen0.copy_(torch.where(select[:, None, None], self.p0, self.chosen0))
        self.chosen1.copy_(torch.where(select[:, None, None, None], self.p1, self.chosen1))

    @torch.no_grad()
    def run(self, x, y, updates, draws=None, trace=False, initial_policy=None, strength=15, mode='policy_mass', trace_draws=None):
        n = len(x); self.x[:n].copy_(x); self.y[:n].copy_(y)
        self.x[n:].copy_(x[-1:]); self.y[n:].copy_(y[-1:])
        self.draws.fill_(updates)
        if draws is not None: self.draws[:n].copy_(draws)
        self.reset()
        if initial_policy is not None: self.seed(initial_policy, strength, mode)
        wanted = None if trace_draws is None else set(int(t) for t in trace_draws)
        if wanted is not None:
            assert trace and wanted and min(wanted)>=1 and max(wanted)<=updates
        policies = []; limit = updates if self.values or trace or draws is None else int(draws.max())
        for iteration in range(1,limit+1):
            self.advance(iteration)
            if trace and (wanted is None or iteration in wanted): policies.append(self.pack(self.p0[:n], self.p1[:n]))
        if self.values:
            _, _, v = self.backup()
            for s in (0, 1): self.targets[s].add_(limit*v[s]/self.root_mass[s])
        return dict(sampled_policy=self.pack(self.chosen0[:n], self.chosen1[:n]),
            values=tuple(z[:n].clone()/(limit*(limit+1)/2) for z in self.targets),
            trace=torch.cat(policies) if trace else None)


@torch.no_grad()
def hybrid_proposal(tree, histories, opponent):
    """A strategy at every local infoset, respecting its full public history."""
    assert all(int(h).bit_length()-1 == tree.last and int(h).bit_count()%2 == tree.actor for h in histories)
    result = tree.uniform.expand(len(histories), -1, -1).clone()
    for level in tree.levels[:2]:
        nodes = level['nodes'].tolist()
        if not nodes: continue
        queries = [int(h)|(int(tree.masks[node]) << (tree.last+1)) for h in histories for node in nodes]
        unique = list(dict.fromkeys(queries)); index = {h:i for i,h in enumerate(unique)}
        inverse = torch.tensor([index[h] for h in queries], device=tree.device)
        prob = opponent.tensor_probabilities(unique, level['actor'])[inverse].reshape(len(histories), len(nodes), tree.h, tree.k+1)
        for j, node in enumerate(nodes):
            edges = level['edges'][tree.parent[level['edges']] == node]
            result[:, edges] = prob[:, j, :, tree.column[edges]].transpose(1, 2)
    return result


class TwoActionSearch:
    """Drop-in finite evaluation search. History is required for hybrid seeding."""
    supports_selected_traces = True
    engine_type = TwoActionEngine
    def __init__(self, d, t, net, canonical_batch=8, opponent=None, strength=15):
        self.d, self.t, self.net = d, t, net
        self.canonical_batch, self.opponent, self.strength = canonical_batch, opponent, strength
        self.trees, self.engines = {}, OrderedDict()
        self.calls = self.rows = self.deduplicated_rows = 0
        self.seconds = 0.; self.histories = None

    def set_histories(self, histories): self.histories = list(histories)
    def batch(self, last, actor): return 1 if last<0 else self.canonical_batch
    def tree(self, last, actor):
        if (last, actor) not in self.trees:
            self.trees[last, actor] = SharedMassTree(self.d, self.t, last, actor, depth=2)
        return self.trees[last, actor]
    def clear(self):
        self.engines.clear()
        if self.d.device.type == 'cuda': torch.cuda.empty_cache()

    @torch.no_grad()
    def solve(self, last, actor, x, y, updates, draws=None, values=True, trace=False, **kw):
        start = time.perf_counter(); tree = self.tree(last, actor); batch = self.batch(last, actor)
        if self.engines and any(k[:2] != (last, actor) for k in self.engines): self.clear()
        order = torch.argsort(draws, stable=True) if draws is not None and len(x)>batch else None
        history = self.histories
        if self.opponent is not None: assert history is not None and len(history)==len(x)
        if order is not None:
            x, y, draws = x[order], y[order], draws[order]
            if history is not None: history = [history[j] for j in order.tolist()]
        proposal = hybrid_proposal(tree, history, self.opponent) if self.opponent is not None else None
        key = (last, actor, batch, values)
        if key not in self.engines: self.engines[key] = self.engine_type(tree, self.net, batch, values)
        results = []
        for begin in range(0, len(x), batch):
            sl = slice(begin, begin+batch)
            results.append(self.engines[key].run(x[sl], y[sl], updates,
                None if draws is None else draws[sl], trace,
                None if proposal is None else proposal[sl], self.strength, trace_draws=kw.get('trace_draws')))
        result = dict(sampled_policy=torch.cat([r['sampled_policy'] for r in results]),
            values=tuple(torch.cat([r['values'][s] for r in results]) for s in (0, 1)),
            trace=results[0]['trace'] if trace else None)
        if order is not None:
            inv = torch.argsort(order); result['sampled_policy'] = result['sampled_policy'][inv]
            result['values'] = tuple(v[inv] for v in result['values'])
        self.calls += 1; self.rows += len(x); self.seconds += time.perf_counter()-start
        return result
