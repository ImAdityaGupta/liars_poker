from __future__ import annotations

import random
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from liars_poker.core import GameSpec, card_rank
from liars_poker.env import rules_for_spec
from liars_poker.infoset import CALL, InfoSet

from .base import Policy


def _encode_spec(spec: GameSpec) -> Dict[str, object]:
    return {
        "ranks": spec.ranks,
        "suits": spec.suits,
        "hand_size": spec.hand_size,
        "claim_kinds": list(spec.claim_kinds),
        "suit_symmetry": spec.suit_symmetry,
    }


def _decode_spec(data: Dict[str, object]) -> GameSpec:
    return GameSpec(
        ranks=int(data["ranks"]),
        suits=int(data["suits"]),
        hand_size=int(data["hand_size"]),
        claim_kinds=tuple(data["claim_kinds"]),
        suit_symmetry=bool(data["suit_symmetry"]),
    )


class InfosetEncoder:
    """Fixed-spec neural encoding: raw hand rank counts plus claim-history bits."""

    def __init__(self, spec: GameSpec, *, claim_probability_features: bool = False) -> None:
        self.spec = spec
        self.rules = rules_for_spec(spec)
        self.k = len(self.rules.claims)
        self.claim_probability_features = bool(claim_probability_features)
        self.base_input_dim = spec.ranks + self.k
        self.input_dim = self.base_input_dim + (self.k + 1 if claim_probability_features else 0)
        self.action_dim = self.k + 1
        if self.claim_probability_features:
            from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
            from liars_poker.core import possible_starting_hands
            hands = possible_starting_hands(spec)
            counts = np.asarray([[sum(card_rank(card, spec) == rank for card in hand)
                                  for rank in range(1, spec.ranks + 1)] for hand in hands], dtype=np.int64)
            self.claim_probability_powers = (spec.hand_size + 1) ** np.arange(spec.ranks, dtype=np.int64)
            table = np.zeros(((spec.hand_size + 1) ** spec.ranks, self.k), dtype=np.float32)
            for i, hand in enumerate(hands):
                weights = np.asarray([adjustment_factor(spec, hand, opp) for opp in hands], dtype=np.float64)
                both = counts[i][None, :] + counts
                for c, (kind, rank) in enumerate(self.rules.claims):
                    if kind == 'TwoPair':
                        a, b = self.rules.two_pair_ranks[rank]
                        truth = (both[:, a - 1] >= 2) & (both[:, b - 1] >= 2)
                    elif kind == 'FullHouse':
                        a, b = self.rules.full_house_ranks[rank]
                        truth = (both[:, a - 1] >= 3) & (both[:, b - 1] >= 2)
                    else:
                        threshold = {'RankHigh': 1, 'Pair': 2, 'Trips': 3, 'Quads': 4}[kind]
                        truth = both[:, rank - 1] >= threshold
                    table[int(counts[i] @ self.claim_probability_powers), c] = float(weights @ truth / weights.sum())
            self.claim_probability_table = table
            self._claim_probability_device_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def extend_numpy(self, base: np.ndarray) -> np.ndarray:
        if not self.claim_probability_features:
            return base
        keys = base[:, :self.spec.ranks].astype(np.int64) @ self.claim_probability_powers
        probabilities = self.claim_probability_table[keys]
        history = base[:, self.spec.ranks:self.base_input_dim]
        last = np.where(history > 0, np.arange(self.k), -1).max(axis=1)
        p_last = np.where(last >= 0, probabilities[np.arange(len(base)), last.clip(0)], 0)
        return np.concatenate((base, probabilities, p_last[:, None]), axis=1).astype(np.float32)

    def extend_torch(self, base: torch.Tensor) -> torch.Tensor:
        if not self.claim_probability_features:
            return base
        cache_key = str(base.device)
        cached = self._claim_probability_device_cache.get(cache_key)
        if cached is None:
            cached = (
                torch.as_tensor(self.claim_probability_powers, device=base.device),
                torch.as_tensor(self.claim_probability_table, device=base.device),
            )
            self._claim_probability_device_cache[cache_key] = cached
        powers, table = cached
        keys = (base[:, :self.spec.ranks].long() * powers).sum(dim=1)
        probabilities = table.index_select(0, keys)
        history = base[:, self.spec.ranks:self.base_input_dim]
        last = torch.arange(self.k, device=base.device)[None, :].expand_as(history)
        last = last.masked_fill(history == 0, -1).max(dim=1).values
        p_last = probabilities.gather(1, last.clamp_min(0)[:, None]) * (last >= 0)[:, None]
        return torch.cat((base, probabilities, p_last), dim=1)

    def encode(self, hand: Tuple[int, ...], history: Tuple[int, ...]) -> np.ndarray:
        out = np.zeros(self.base_input_dim, dtype=np.float32)
        for card in hand:
            out[card_rank(card, self.spec) - 1] += 1.0
        offset = self.spec.ranks
        for action in history:
            if action != CALL:
                out[offset + action] = 1.0
        return self.extend_numpy(out[None, :])[0]

    def encode_hands(self, hands: Sequence[Tuple[int, ...]], history: Tuple[int, ...]) -> np.ndarray:
        out = np.zeros((len(hands), self.base_input_dim), dtype=np.float32)
        for i, hand in enumerate(hands):
            for card in hand:
                out[i, card_rank(card, self.spec) - 1] += 1.0
        offset = self.spec.ranks
        for action in history:
            if action != CALL:
                out[:, offset + action] = 1.0
        return self.extend_numpy(out)


class NeuralMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_sizes: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        sizes = (input_dim, *hidden_sizes, output_dim)
        layers: list[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

        final = self.net[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralPolicy(Policy):
    """Playable fixed-spec policy backed by separate P1 and P2 strategy networks."""

    POLICY_KIND = "NeuralPolicy"
    POLICY_VERSION = 1

    def __init__(
        self,
        spec: GameSpec,
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        device: str | torch.device = "cpu",
        claim_probability_features: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.rules = rules_for_spec(spec)
        self.bind_rules(self.rules)
        self.encoder = InfosetEncoder(spec, claim_probability_features=claim_probability_features)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.device = torch.device(device)

        self.model_p1 = NeuralMLP(
            self.encoder.input_dim,
            self.encoder.action_dim,
            self.hidden_sizes,
        ).to(self.device)
        self.model_p2 = NeuralMLP(
            self.encoder.input_dim,
            self.encoder.action_dim,
            self.hidden_sizes,
        ).to(self.device)
        self.eval()

    def eval(self) -> "NeuralPolicy":
        self.model_p1.eval()
        self.model_p2.eval()
        return self

    def _model(self, pid: int) -> NeuralMLP:
        return self.model_p1 if pid == 0 else self.model_p2

    @staticmethod
    def _cols(legal: Sequence[int]) -> list[int]:
        return [0 if action == CALL else action + 1 for action in legal]

    def _legal_probs(
        self,
        *,
        pid: int,
        hand: Tuple[int, ...],
        history: Tuple[int, ...],
        legal: Sequence[int],
    ) -> np.ndarray:
        features = torch.from_numpy(self.encoder.encode(hand, history)).to(self.device)
        cols = self._cols(legal)
        with torch.no_grad():
            logits = self._model(pid)(features)
            probs = torch.softmax(logits[cols], dim=0)
        return probs.cpu().numpy()

    def action_probs(self, infoset: InfoSet) -> Dict[int, float]:
        legal = self._legal_actions(infoset)
        if not legal:
            return {}
        probs = self._legal_probs(
            pid=infoset.pid,
            hand=infoset.hand,
            history=infoset.history,
            legal=legal,
        )
        return {action: float(prob) for action, prob in zip(legal, probs)}

    def sample_action_fast(
        self,
        *,
        pid: int,
        hand: Tuple[int, ...],
        history: Tuple[int, ...],
        legal: Tuple[int, ...],
        rng: random.Random,
    ) -> int:
        if not legal:
            raise ValueError("Cannot sample from empty policy distribution.")
        probs = self._legal_probs(pid=pid, hand=hand, history=history, legal=legal)
        pick = rng.random()
        cumulative = 0.0
        for action, prob in zip(legal, probs):
            cumulative += float(prob)
            if pick <= cumulative:
                return action
        return legal[-1]

    def __repr__(self) -> str:
        return (
            f"NeuralPolicy(spec={self.spec}, hidden_sizes={self.hidden_sizes}, "
            f"device='{self.device.type}')"
        )

    def to_payload(self) -> Tuple[Dict, Dict[str, object]]:
        payload = {
            "kind": self.POLICY_KIND,
            "version": self.POLICY_VERSION,
            "spec": _encode_spec(self.spec),
            "hidden_sizes": list(self.hidden_sizes),
            "claim_probability_features": self.encoder.claim_probability_features,
        }
        blobs: Dict[str, object] = {}
        for prefix, model in (("p1", self.model_p1), ("p2", self.model_p2)):
            for name, tensor in model.state_dict().items():
                blobs[f"{prefix}::{name}"] = tensor.detach().cpu().numpy()
        return payload, blobs

    @classmethod
    def from_payload(
        cls,
        payload: Dict,
        *,
        blob_prefix: str,
        blobs: Dict[str, object],
        children: Iterable[Policy],
    ) -> "NeuralPolicy":
        _ = (blob_prefix, children)
        policy = cls(
            _decode_spec(payload["spec"]),
            hidden_sizes=tuple(payload.get("hidden_sizes", (128, 128))),
            device="cpu",
            claim_probability_features=bool(payload.get("claim_probability_features", False)),
        )
        for prefix, model in (("p1", policy.model_p1), ("p2", policy.model_p2)):
            state = {
                name: torch.from_numpy(np.asarray(blobs[f"{prefix}::{name}"]))
                for name in model.state_dict()
            }
            model.load_state_dict(state)
        return policy.eval()

    def iter_children(self):
        return ()


def compile_neural_to_dense(
    policy: Policy,
    *,
    batch_size: int = 16_384,
):
    """Compile a neural policy to dense form in batched infoset blocks.

    ``batch_size`` is the approximate maximum number of (history, hand)
    infosets passed through a network at once. Regret networks use clipped
    regret matching; strategy networks use a masked softmax.
    """

    from .tabular_dense import DenseTabularPolicy
    from .neural_regret import NeuralRegretMatchingPolicy

    dense = DenseTabularPolicy(policy.spec)
    hands = dense.hands
    n_hands = len(hands)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    histories_per_batch = max(1, int(batch_size) // n_hands)
    rank_dim = policy.spec.ranks
    input_dim = policy.encoder.input_dim
    action_dim = policy.encoder.action_dim
    claim_bits = np.arange(policy.encoder.k, dtype=np.int64)
    hand_features = policy.encoder.encode_hands(hands, ())

    with torch.inference_mode():
        for pid in (0, 1):
            actor_hids = np.flatnonzero((dense.popcount & 1) == pid)
            model = policy._model(pid)
            for start in range(0, len(actor_hids), histories_per_batch):
                hids = actor_hids[start:start + histories_per_batch]
                history_bits = (
                    (hids[:, None].astype(np.int64) >> claim_bits[None, :]) & 1
                ).astype(np.float32)

                features = np.empty(
                    (len(hids), n_hands, input_dim),
                    dtype=np.float32,
                )
                features[:] = hand_features[None, :, :]
                features[:, :, rank_dim:rank_dim + policy.encoder.k] = history_bits[:, None, :]
                if policy.encoder.claim_probability_features:
                    last = np.where(history_bits > 0, claim_bits[None, :], -1).max(axis=1)
                    probabilities = hand_features[:, policy.encoder.base_input_dim:-1]
                    features[:, :, -1] = np.where(last[:, None] >= 0,
                        probabilities[:, last.clip(0)].T, 0)

                x = torch.from_numpy(features.reshape(-1, input_dim)).to(policy.device)
                logits = model(x).reshape(len(hids), n_hands, action_dim)
                legal_mask = torch.from_numpy(dense.legal_mask[hids]).to(policy.device)
                if isinstance(policy, NeuralRegretMatchingPolicy):
                    positive = logits.clamp_min(0).masked_fill(~legal_mask[:, None, :], 0)
                    totals = positive.sum(dim=2, keepdim=True)
                    uniform = legal_mask.float()
                    uniform /= uniform.sum(dim=1, keepdim=True).clamp_min(1)
                    probs = torch.where(
                        totals > 0,
                        positive / totals.clamp_min(torch.finfo(positive.dtype).tiny),
                        uniform[:, None, :],
                    )
                else:
                    logits = logits.masked_fill(~legal_mask[:, None, :], -torch.inf)
                    probs = torch.softmax(logits, dim=2)
                dense.S[hids] = probs.cpu().numpy()

    dense.recompute_likelihoods()
    return dense
