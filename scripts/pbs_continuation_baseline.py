"""Experimental fixed continuation baseline; production learners are untouched."""
import time
import torch
from torch import nn
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_representation import RepresentationValue
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_representation_baseline import ZeroResidual, evaluate_fixed_policy
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize


def backup_policy_row(d, truth, policy, payoff, last):
    """One exact fixed-policy backup. payoff already includes chance weights."""
    p = policy[last + 1]
    call = (1 - 2 * truth[:, :, max(last, 0)]) * d if last >= 0 else torch.zeros_like(d)
    for actor in (0, 1):
        value = p[:, 0, None] * call if actor == 0 else -p[None, :, 0] * call
        if last < truth.shape[-1] - 1:
            later = payoff[1 - actor, last + 2:]
            value = value + (torch.einsum('ia,aij->ij', p[:, last + 2:], later) if actor == 0
                             else torch.einsum('ja,aij->ij', p[:, last + 2:], later))
        payoff[actor, last + 1] = value


@torch.no_grad()
def build_backward_baseline(d, t, c, updates=512, log=None):
    """Solve local depth-2 games using the already fixed deeper suffix.

    The reference PBS at each root has uniform likelihood factors. A single
    seat-symmetric own-hand policy is retained per latest claim. Local second
    moves are used in the solve but discarded on deployment, which uses the
    separately saved policy of that later claim. Thus this is a legal compact
    policy construction, not a global equilibrium or monotonic-improvement claim.
    """
    log = log or (lambda **kw: None)
    started = time.perf_counter()
    net = RepresentationValue(d, t, c, kind='base', baseline='policy').eval()
    net.trunk = ZeroResidual(len(c))
    net.baseline_payoff.zero_()
    k, h = t.shape[-1], len(c)
    policy = d.new_zeros((k + 1, h, k + 1))
    prior = d.new_full((1, h), 1 / h)
    for last in range(k - 1, -2, -1):
        tree = SharedMassTree(d, t, last, 0, depth=2)
        engine = RepresentationEngine(tree, net, 1, values=True, graph=d.is_cuda, refresh=1)
        engine.run(prior, prior, updates)
        p = engine.averages[0][0][0]
        policy[last + 1, :, 0] = p[0]
        policy[last + 1, :, last + 2:] = p[1:].T
        backup_policy_row(d, t, policy, net.baseline_payoff, last)
        if last % 8 == 0 or last == -1:
            log(kind='backward_baseline', last=last, completed=k-last, total=k+1,
                seconds=time.perf_counter()-started)
        del engine, tree
    check = evaluate_fixed_policy(d, t, policy)
    error = float((check - net.baseline_payoff).abs().max())
    assert error < 2e-8, error
    assert float((policy.sum(-1)-1).abs().max()) < 2e-5
    assert float((check.abs()-d).clamp_min(0).max()) < 2e-8
    return dict(policy=policy.cpu(), payoff=check.cpu(), updates=updates,
                seconds=time.perf_counter()-started, backup_error=error,
                description='Fixed last-claim policy from backwards shallow solves with already constructed suffix; exact evaluation of resulting policy pair.')


def posterior_values(payoff, d, last, x, y, actor):
    """Exact conditional values of a frozen policy pair for fresh likelihoods."""
    a = torch.as_tensor(actor, device=x.device).long().expand(len(x))
    u = payoff[a, last + 1]
    return (torch.bmm(u, y[:, :, None]).squeeze(-1)/(y @ d.T).clamp_min(1e-30),
            -torch.bmm(x[:, None], u).squeeze(1)/(x @ d).clamp_min(1e-30))


class BaselineValue(SeatValue):
    """Same CALL inputs/head contract, optionally extra continuation values.

    mode call: original network. mode replace: continuation + residual.
    mode augment: CALL + residual, with continuation values as extra inputs.
    Both experimental modes keep exact CALL inputs; only replace changes offset.
    """
    def __init__(self, d, t, c, mode='call', payoff=None, width=512):
        super().__init__(d, t, c, width=width)
        assert mode in ('call', 'replace', 'augment')
        self.mode = mode
        self.raw_width = 2*self.h
        self.base_inputs = self.input_size
        self.register_buffer('continuation_payoff', d.new_zeros((2, self.k+1, self.h, self.h))
                             if payoff is None else payoff.to(d.device))
        if mode != 'call':
            self.input_size += 2*self.h
            self.trunk[0] = nn.Linear(self.input_size, width, device=d.device, dtype=d.dtype)
        self.trunk.to(d.device)

    def feature_parts(self, last, x, y, actor, m0, m1, c0, c1, continuation=None):
        f = super().feature_parts(last, x, y, actor, m0, m1, c0, c1)
        if self.mode == 'call':
            return f
        if continuation is None:
            continuation = posterior_values(self.continuation_payoff, self.deal, last, x, y, actor)
        return torch.cat((f, *continuation), 1)

    def compose_values(self, residual, call, continuation, m0, m1):
        offset = continuation if self.mode == 'replace' else call
        return self.project(residual + torch.cat(offset, 1), m0, m1)

    def from_features(self, f, x, y, unused):
        call = (f[:, self.base_inputs-2*self.h:self.base_inputs-self.h],
                f[:, self.base_inputs-self.h:self.base_inputs])
        continuation = (f[:, -2*self.h:-self.h], f[:, -self.h:]) if self.mode != 'call' else call
        return self.compose_values(self.trunk(f), call, continuation, *self.marginals(x, y))

    @torch.no_grad()
    def import_trunk(self, state):
        """Initialize new columns to zero, preserving a trained CALL prediction."""
        for name, p in self.trunk.named_parameters():
            old = state['trunk.'+name] if 'trunk.'+name in state else state[name]
            if name == '0.weight':
                p.zero_(); p[:, :old.shape[1]].copy_(old)
            else:
                p.copy_(old)


class BaselineEngine(RepresentationEngine):
    """Grouped contractions; baseline and projection always use current ranges."""
    def __init__(self, tree, net, batch, aux_input_refresh_only=True, **kw):
        # RepresentationEngine's constructor calls the virtual direct_values.
        self.aux_matrices = net.continuation_payoff[tree.actor, tree.last+3:tree.k]
        self.signed_call_matrices = (1-2*tree.actor)*net.call_payoff[tree.last+2:tree.k-1]
        self.aux_input_refresh_only = aux_input_refresh_only
        net.baseline_kind = 'call'
        super().__init__(tree, net, batch, **kw)

    def direct_values(self, ranges, need):
        net = self.net
        rx, ry = ranges
        x, y = valid_range(rx), valid_range(ry)
        mass0, mass1 = y @ net.deal.T, x @ net.deal
        m0, m1 = normalize(x*mass0), normalize(y*mass1)
        px, py = x.new_zeros(self.call_shape), y.new_zeros(self.call_shape)
        px.reshape(-1, self.h)[self.call_positions] = x
        py.reshape(-1, self.h)[self.call_positions] = y
        def contract(u):
            return ((py @ u.transpose(1, 2)).reshape(-1, self.h)[self.call_positions]/mass0.clamp_min(1e-30),
                    -(px @ u).reshape(-1, self.h)[self.call_positions]/mass1.clamp_min(1e-30))
        call = contract(self.signed_call_matrices)
        needs_aux = net.mode == 'replace' or (net.mode == 'augment' and
                    (self.refresh_now or not self.aux_input_refresh_only))
        continuation = contract(self.aux_matrices) if needs_aux else call
        slot = 0 if need is None else need
        if self.refresh_now:
            f = net.feature_parts(self.leaf_last, x, y, self.a, m0, m1, *call, continuation=continuation)
            self.raw_cache[slot].copy_(net.trunk(f))
        v = net.compose_values(self.raw_cache[slot], call, continuation, m0, m1)
        return v[0]*(ry @ net.deal.T), v[1]*(rx @ net.deal)
