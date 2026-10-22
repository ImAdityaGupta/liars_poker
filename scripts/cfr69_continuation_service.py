"""Batched, lazy continuation values for local 69-claim resolves.

Each query is a *public* sequence ending in a P1 claim, an ordered private-hand
pair, and a frozen P2 continuation policy. P1 follows B beyond the cut. The
caller must form complete local infosets: this service returns values for
private-hand pairs but never chooses an action using the opponent's hand.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping
import time

import numpy as np
import torch


@dataclass(frozen=True)
class ValueRequest:
    history: tuple[int, ...]
    p1_hand: int
    p2_hand: int
    option: str


@torch.inference_mode()
def suffix_payoff(engine, histories: np.ndarray, p1_hands: np.ndarray,
                  p2_hands: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """P1 payoff; integrate call probabilities, sample continuing claims.

    All histories in one call have the same length and end at a P1 claim. The
    policy engine supplies B for P1 and the selected frozen policy for P2.
    """
    if len(histories) == 0:
        return np.empty(0, dtype=np.float32)
    width = histories.shape[1]
    if width < 1 or width % 2 != 1:
        raise ValueError("Continuation must start just after a P1 claim")
    if draws.shape != (len(histories), engine.n_claims):
        raise ValueError("Expected one random draw per possible claim depth")
    if not np.all(np.diff(histories, axis=1) > 0):
        raise ValueError("Public claims must be strictly increasing")
    device = engine.device
    h0 = torch.as_tensor(p1_hands.astype(np.int64), device=device)
    h1 = torch.as_tensor(p2_hands.astype(np.int64), device=device)
    claims = torch.as_tensor(histories.astype(np.int64), device=device)
    last = claims[:, -1]
    history = torch.zeros((len(claims), engine.n_claims), device=device)
    history.scatter_(1, claims, 1.0)
    uniforms = torch.as_tensor(draws, device=device)
    active = torch.arange(len(claims), device=device)
    mass = torch.ones(len(claims), device=device)
    result = torch.zeros(len(claims), device=device)
    # A P1 raise to the final claim still requires P2's forced call. The
    # starting public history can already contain several claims, so the
    # maximum decision depth is n_claims, inclusive.
    for depth in range(width, engine.n_claims + 1):
        if active.numel() == 0:
            break
        actor = depth & 1
        at_final_claim = last == engine.n_claims - 1
        if bool(at_final_claim.any()):
            final_truth = engine.truth[last[at_final_claim],
                                       h0[at_final_claim], h1[at_final_claim]]
            final_sign = torch.where(final_truth, 1.0, -1.0)
            if actor == 0:
                final_sign = -final_sign
            result[active[at_final_claim]] += mass[at_final_claim] * final_sign
            continuing = ~at_final_claim
            active, h0, h1 = active[continuing], h0[continuing], h1[continuing]
            history, last, mass = (history[continuing], last[continuing],
                                   mass[continuing])
            if active.numel() == 0:
                break
        hand = h1 if actor else h0
        use_responder = (actor == 1 and getattr(engine, "responder", None) is not None
                         and (not getattr(engine, "responder_first_only", False)
                              or depth == width))
        if use_responder:
            # A generated P2 option can choose its first continuation action
            # against the *current composite P1 policy*. Later actions can
            # either replan or return to the frozen B policy.
            choices = engine._response_actions(history, last, hand, depth)
            call = (choices == -1).to(mass.dtype)
        else:
            features = torch.cat((engine.hand_features[hand], history), dim=1)
            logits = engine.model[actor](features)
            logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= last[:, None],
                                       -torch.inf)
            probs = torch.softmax(logits, dim=1)
            if actor == 0 and depth == 2 and getattr(engine, "p1_first_overlay", None) is not None:
                probs = engine.p1_first_overlay.apply(history, h0)
            if actor == 0 and depth == 4 and getattr(engine, "p1_third_overlay", None) is not None:
                probs = engine.p1_third_overlay.apply(history, h0, probs)
            call = probs[:, 0]
        truth = engine.truth[last, h0, h1]
        sign = torch.where(truth, 1.0, -1.0)
        if actor == 0:
            sign = -sign
        result[active] += mass * call * sign
        mass *= 1.0 - call
        keep = (mass >= 1e-12) & (last < engine.n_claims - 1)
        if not bool(keep.any()):
            break
        if use_responder:
            next_claim = choices[keep]
        else:
            continuing = probs[keep, 1:]
            threshold = uniforms[active[keep], depth] * continuing.sum(dim=1)
            next_claim = (torch.cumsum(continuing, dim=1)
                          <= threshold[:, None]).sum(dim=1).clamp_max(engine.n_claims - 1)
        active = active[keep]
        h0, h1 = h0[keep], h1[keep]
        history = history[keep]
        history.scatter_(1, next_claim[:, None], 1.0)
        last, mass = next_claim, mass[keep]
    return result.cpu().numpy()


class ContinuationValueService:
    """Cache only leaves actually queried by a local solve.

    ``Call`` means P2 calls P1's final claim immediately; its value is exact.
    ``B``/``J`` or other fixed options use independent suffix rollouts. A
    separate service with a different seed gives held-out estimates.
    """

    def __init__(self, engines: Mapping[str, object], *, reps: int = 16,
                 batch_size: int = 32768, seed: int = 0,
                 max_cache_entries: int = 500_000):
        if reps < 1 or batch_size < reps or max_cache_entries < 1:
            raise ValueError("Invalid rollout or cache size")
        if not engines:
            raise ValueError("At least one policy engine is required")
        self.engines = dict(engines)
        self.truth = next(iter(self.engines.values())).truth
        self.truth_numpy = self.truth.cpu().numpy()
        self.k = next(iter(self.engines.values())).n_claims
        self.reps = reps
        self.batch_size = batch_size
        self.max_cache_entries = max_cache_entries
        self.rng = np.random.default_rng(seed)
        self.cache: OrderedDict[ValueRequest, tuple[float, float]] = OrderedDict()
        self.unique_rollout_queries = 0
        self.rollout_rows = 0
        self.cache_hits = 0
        self.inference_seconds = 0.0
        self.peak_cache_entries = 0

    def evaluate(self, requests: list[ValueRequest]) -> tuple[np.ndarray, np.ndarray]:
        """Return (sample means, standard errors) in request order."""
        present = {req: self.cache[req] for req in requests if req in self.cache}
        missing = list(dict.fromkeys(req for req in requests if req not in present))
        self.cache_hits += len(requests) - len(missing)
        groups: dict[tuple[str, int], list[ValueRequest]] = {}
        resolved: dict[ValueRequest, tuple[float, float]] = {}
        for req in missing:
            if not req.history or len(req.history) % 2 != 1:
                raise ValueError("Request must end after P1's claim")
            if not all(a < b for a, b in zip(req.history, req.history[1:])):
                raise ValueError("Public claims must be strictly increasing")
            if req.history[-1] >= self.k:
                raise ValueError("Claim outside game")
            # The last possible claim forces P2 to call, for every option.
            if req.option == "Call" or req.history[-1] == self.k - 1:
                true = bool(self.truth_numpy[req.history[-1], req.p1_hand,
                                             req.p2_hand])
                resolved[req] = (1.0 if true else -1.0, 0.0)
                self._put(req, resolved[req])
            elif req.option in self.engines:
                groups.setdefault((req.option, len(req.history)), []).append(req)
            else:
                raise ValueError(f"Unknown continuation option: {req.option}")
        max_keys = max(1, self.batch_size // self.reps)
        for (option, width), group in groups.items():
            engine = self.engines[option]
            for start in range(0, len(group), max_keys):
                chunk = group[start:start + max_keys]
                histories = np.repeat(np.asarray([r.history for r in chunk],
                                                        dtype=np.int64), self.reps, axis=0)
                h0 = np.repeat([r.p1_hand for r in chunk], self.reps).astype(np.int64)
                h1 = np.repeat([r.p2_hand for r in chunk], self.reps).astype(np.int64)
                draws = self.rng.random((len(h0), self.k), dtype=np.float32)
                started = time.perf_counter()
                payoffs = suffix_payoff(engine, histories.reshape(-1, width),
                                        h0, h1, draws).reshape(-1, self.reps)
                self.inference_seconds += time.perf_counter() - started
                means = payoffs.mean(axis=1)
                se = (payoffs.std(axis=1, ddof=1) / np.sqrt(self.reps)
                      if self.reps > 1 else np.full(len(chunk), np.nan))
                for req, mean, error in zip(chunk, means, se):
                    resolved[req] = (float(mean), float(error))
                    self._put(req, resolved[req])
                self.unique_rollout_queries += len(chunk)
                self.rollout_rows += len(h0)
        output = np.asarray([resolved.get(req, present.get(req)) for req in requests],
                            dtype=np.float32)
        return output[:, 0], output[:, 1]

    def evaluate_dense(self, history: tuple[int, ...], p1_hands: np.ndarray,
                       p2_hands: np.ndarray, option: str) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized values for a one-pass local root, without Python key objects.

        The caller is retaining these results in its transient local tensor;
        caching a second copy would add CPU work and memory without reuse.
        """
        h0 = np.asarray(p1_hands, dtype=np.int64)
        h1 = np.asarray(p2_hands, dtype=np.int64)
        if h0.shape != h1.shape or h0.ndim != 1:
            raise ValueError("Expected equally sized flat hand arrays")
        if (len(history) % 2 != 1 or not history or history[-1] >= self.k
                or not all(a < b for a, b in zip(history, history[1:]))):
            raise ValueError("Expected increasing public history after P1's claim")
        if option not in self.engines and option != "Call":
            raise ValueError(f"Unknown continuation option: {option}")
        if option == "Call" or history[-1] == self.k - 1:
            true = self.truth_numpy[history[-1], h0, h1]
            return np.where(true, 1.0, -1.0).astype(np.float32), np.zeros(len(h0), np.float32)
        engine = self.engines[option]
        means = np.empty(len(h0), dtype=np.float32)
        errors = np.empty(len(h0), dtype=np.float32)
        max_keys = max(1, self.batch_size // self.reps)
        for start in range(0, len(h0), max_keys):
            stop = min(start + max_keys, len(h0))
            rows = stop - start
            histories = np.broadcast_to(np.asarray(history, dtype=np.int64),
                                         (rows * self.reps, len(history)))
            draw = self.rng.random((rows * self.reps, self.k), dtype=np.float32)
            began = time.perf_counter()
            payoff = suffix_payoff(engine, histories,
                                   np.repeat(h0[start:stop], self.reps),
                                   np.repeat(h1[start:stop], self.reps), draw)
            self.inference_seconds += time.perf_counter() - began
            payoff = payoff.reshape(rows, self.reps)
            means[start:stop] = payoff.mean(axis=1)
            errors[start:stop] = (payoff.std(axis=1, ddof=1) / np.sqrt(self.reps)
                                  if self.reps > 1 else np.nan)
            self.unique_rollout_queries += rows
            self.rollout_rows += rows * self.reps
        return means, errors

    def _put(self, req: ValueRequest, result: tuple[float, float]) -> None:
        self.cache[req] = result
        self.cache.move_to_end(req)
        self.peak_cache_entries = max(self.peak_cache_entries, len(self.cache))
        while len(self.cache) > self.max_cache_entries:
            self.cache.popitem(last=False)
