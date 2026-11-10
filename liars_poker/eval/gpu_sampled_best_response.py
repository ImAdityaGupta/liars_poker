"""Tensor-batched D1 evaluation with exact marginalization of opponent hands.

Only trajectory sampling is approximate. Search still considers every legal
raise and every opponent reply, with CALL at the planning horizon. Histories,
posteriors, terminal scores and action selection stay on the policy device.
No per-game Python loop or per-node CPU policy query is used.
"""
from __future__ import annotations

import numpy as np
import torch

from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy


def counter_uniforms(seed: int, start: int, count: int, width: int, seat: int):
    """SplitMix64 counter streams; independent seats and batch/shard invariance.

    This is a new evaluation stream identity, not the scalar evaluator's RNG.
    Columns reserve 4096 counter positions per game (ample for supported specs).
    """
    if min(seed, start, count) < 0 or not 0 < width <= 4096 or seat not in (0, 1):
        raise ValueError("Invalid counter stream")
    x = ((np.arange(start, start + count, dtype=np.uint64)[:, None] * np.uint64(8192))
         + np.uint64(seat * 4096) + np.arange(width, dtype=np.uint64)[None, :])
    with np.errstate(over="ignore"):
        x ^= np.uint64(seed)
        x += np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
        x ^= x >> 31
    return (x >> 11).astype(np.float64) * (1.0 / (1 << 53))


class TensorD1Evaluator:
    METHOD = "tensor_d1_call_splitmix64_v1"

    def __init__(self, policy, *, inference_rows=16384, parent_chunk=128):
        if not isinstance(policy, (NeuralPolicy, NeuralRegretMatchingPolicy)):
            raise TypeError("Tensor evaluator requires a neural policy")
        if policy.spec.allow_exact:
            raise ValueError("Tensor D1 currently supports CALL games, not EXACT")
        if inference_rows < 1 or parent_chunk < 1:
            raise ValueError("Batch sizes must be positive")
        self.policy, self.device = policy, policy.device
        reference = LimitedBestResponse(policy)
        self.k, self.rules = reference.k, reference.rules
        if self.k + 2 > 4096:
            raise ValueError("Too many claims for this counter stream")
        self.inference_rows, self.parent_chunk = inference_rows, parent_chunk
        self.indices = torch.arange(self.k, device=self.device)
        self.hands = [torch.as_tensor(policy.encoder.encode_hands(h, ())[:, :policy.spec.ranks],
                                     device=self.device) for h in reference.hands_by_player]
        self.blockers = [torch.as_tensor(x, device=self.device) for x in reference.blockers_by_player]
        self.hand_cdf = [torch.as_tensor(np.cumsum(x / x.sum()), device=self.device)
                         for x in reference.hand_weights_by_player]
        self.truth = [torch.as_tensor(np.stack(x, axis=-1), device=self.device, dtype=torch.float64)
                      for x in reference.truth_by_player]
        self.legal = torch.zeros((self.k + 1, self.k + 1), device=self.device, dtype=torch.bool)
        for last in range(-1, self.k):
            cols = [self.rules.action_column(a) for a in self.rules.legal_actions_from_last(None if last < 0 else last)]
            self.legal[last + 1, cols] = True
        self.network_rows = 0

    def last(self, histories):
        return torch.where(histories.bool(), self.indices, -1).amax(1)

    @torch.inference_mode()
    def probabilities(self, histories, actor):
        """Query all hands, microbatching inference without round trips to CPU."""
        n = len(self.hands[actor])
        per_chunk = max(1, self.inference_rows // n)
        result = []
        for chunk in histories.split(per_chunk):
            x = torch.cat((self.hands[actor][None].expand(len(chunk), -1, -1),
                           chunk[:, None].expand(-1, n, -1)), dim=-1).reshape(len(chunk) * n, -1)
            logits = self.policy._model(actor)(self.policy.encoder.extend_torch(x)).reshape(len(chunk), n, -1)
            mask = self.legal[self.last(chunk) + 1, None]
            if isinstance(self.policy, NeuralRegretMatchingPolicy):
                positive = logits.clamp_min(0).masked_fill(~mask, 0)
                total = positive.sum(-1, keepdim=True)
                probs = torch.where(total > 0, positive / total.clamp_min(1e-30), mask / mask.sum(-1, keepdim=True))
            else:
                probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
            result.append(probs)
            self.network_rows += len(x)
        return torch.cat(result)

    @torch.inference_mode()
    def action_values(self, histories, hands, belief, seat):
        """Conditional BR win values, indexed CALL, claim 0, claim 1, ... ."""
        unique, inverse = torch.unique(histories, dim=0, return_inverse=True)
        values = torch.full((len(histories), self.k + 1), -torch.inf, device=self.device, dtype=torch.float64)
        last = self.last(histories)
        true = self.truth[seat][hands]
        values[:, 0] = (belief * (1 - true.gather(2, last.clamp_min(0)[:, None, None].expand(-1, belief.shape[1], 1)).squeeze(2))).sum(1)
        values[last < 0, 0] = -torch.inf
        for begin in range(0, len(unique), self.parent_chunk):
            parents = unique[begin:begin + self.parent_chunk]
            parent, claim = self.legal[self.last(parents) + 1, 1:].nonzero(as_tuple=True)
            if not len(parent):
                continue
            children = parents[parent].clone()
            children[torch.arange(len(children), device=self.device), claim] = 1
            # Integrate every reply with terminal truth, for every private hand.
            # Keeping this compact payoff tensor avoids repeating inference for
            # games sharing a public history but different hands/posteriors.
            p = self.probabilities(children, 1 - seat).double()
            p /= p.sum(-1, keepdim=True)
            payoff = torch.einsum("cna,hna->chn", p[:, :, 1:], 1 - self.truth[seat])
            payoff += p[:, None, :, 0] * self.truth[seat][:, :, claim].permute(2, 0, 1)
            table = torch.zeros((len(parents), self.k, *self.truth[seat].shape[:2]),
                                device=self.device, dtype=torch.float64)
            table[parent, claim] = payoff
            rows = ((inverse >= begin) & (inverse < begin + len(parents))).nonzero().flatten()
            conditional = table[inverse[rows] - begin, :, hands[rows], :]
            raise_values = (conditional * belief[rows, None]).sum(-1)
            mask = self.legal[last[rows] + 1, 1:]
            values[rows, 1:] = raise_values.masked_fill(~mask, -torch.inf)
        return values.clamp(max=1)

    @torch.inference_mode()
    def choose_actions(self, histories, hands, belief, seat, decision):
        values = self.action_values(histories, hands, belief, seat)
        return (values >= values.amax(1, keepdim=True) - 1e-12).long().argmax(1)

    @torch.inference_mode()
    def play_draws(self, hands, uniforms, seat):
        """Scores for specified draws, also used for scalar-reference checks."""
        hands = torch.as_tensor(hands, device=self.device, dtype=torch.long)
        uniforms = torch.as_tensor(uniforms, device=self.device, dtype=torch.float64)
        count = len(hands)
        histories = torch.zeros((count, self.k), device=self.device)
        belief = self.blockers[seat][hands].clone()
        belief /= belief.sum(1, keepdim=True)
        active = torch.arange(count, device=self.device)
        scores = torch.empty(count, device=self.device, dtype=torch.float64)
        for decision in range(self.k + 1):
            if not len(active):
                break
            actor = decision % 2
            if actor == seat:
                # Earliest action breaks mathematical ties. Float64 reductions
                # and a tiny tie tolerance prevent spurious certain-win raises.
                action = self.choose_actions(histories, hands, belief, seat, decision)
            else:
                unique, inverse = torch.unique(histories, dim=0, return_inverse=True)
                p = self.probabilities(unique, actor)[inverse].double()
                p /= p.sum(-1, keepdim=True)
                masses = (belief[:, :, None] * p).sum(1)
                cumulative = masses.cumsum(1)
                action = (cumulative <= uniforms[active, decision, None] * cumulative[:, -1:]).sum(1).clamp_max(self.k)
                likelihood = p.gather(2, action[:, None, None].expand(-1, p.shape[1], 1)).squeeze(2)
                belief *= likelihood
                belief /= belief.sum(1, keepdim=True)
            terminal = action == 0
            if terminal.any():
                truth = self.truth[seat][hands[terminal]]
                last = self.last(histories[terminal])
                truth = truth.gather(2, last[:, None, None].expand(-1, truth.shape[1], 1)).squeeze(2)
                scores[active[terminal]] = (belief[terminal] * (1 - truth if actor == seat else truth)).sum(1)
            continuing = ~terminal
            histories, hands, belief, active = (x[continuing] for x in (histories, hands, belief, active))
            if len(active):
                histories[torch.arange(len(active), device=self.device), action[continuing] - 1] = 1
        if len(active):
            raise RuntimeError("Finite game horizon exceeded")
        result = scores.cpu().numpy()
        if not np.isfinite(result).all() or np.any(result < -1e-10) or np.any(result > 1 + 1e-10):
            raise FloatingPointError("Invalid tensor evaluation scores")
        return result

    def sample_scores(self, *, games, seed=17, start_game=0, trajectory_batch_size=4096):
        if games < 1 or trajectory_batch_size < 1:
            raise ValueError("Invalid batch/game count")
        result = np.empty((games, 2))
        for seat in (0, 1):
            for offset in range(0, games, trajectory_batch_size):
                count = min(trajectory_batch_size, games - offset)
                draws = counter_uniforms(seed, start_game + offset, count, self.k + 2, seat)
                hand_draw = torch.as_tensor(draws[:, 0].copy(), device=self.device)
                hands = torch.searchsorted(self.hand_cdf[seat], hand_draw).clamp_max(len(self.hand_cdf[seat]) - 1)
                result[offset:offset + count, seat] = self.play_draws(hands, draws[:, 1:], seat)
        return result
