"""Depth-limited responder with batched opponent queries.

``LimitedBestResponse`` asks the opponent network for one public history at a
time (one row per opponent hand), so a depth-2 or depth-3 search makes many
thousands of tiny network calls. This subclass, before each responder
decision, walks the planning tree level by level, collects every opponent
history the search will need, and evaluates them in a few large batches. The
recursive search then runs unchanged against a warm cache.

Prefetching only changes where probabilities are computed, not which are used:
any history the prefetch misses is still computed on demand, so results match
the parent class up to float rounding from different batch sizes.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import time

import numpy as np
import torch

from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.infoset import CALL, EXACT, is_terminal_action
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy


class _ProbCache:
    """Bounded LRU cache of opponent probabilities keyed by public history."""

    def __init__(self, compute, maxsize: int) -> None:
        self.compute = compute
        self.maxsize = maxsize
        self.rows: OrderedDict[int, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, hid: int) -> np.ndarray:
        row = self.rows.get(hid)
        if row is not None:
            self.rows.move_to_end(hid)
            self.hits += 1
            return row
        self.misses += 1
        row = self.compute(hid)
        self.put(hid, row)
        return row

    def __contains__(self, hid: int) -> bool:
        return hid in self.rows

    def put(self, hid: int, row: np.ndarray) -> None:
        self.rows[hid] = row
        self.rows.move_to_end(hid)
        while len(self.rows) > self.maxsize:
            self.rows.popitem(last=False)

    def cache_info(self):
        from functools import _CacheInfo
        return _CacheInfo(self.hits, self.misses, self.maxsize, len(self.rows))


class BatchedLimitedBestResponse(LimitedBestResponse):
    def __init__(self, opponent, depth: int = 1, epsilon: float = 0.0, *,
                 cache_size: int = 300_000, max_batch_histories: int = 4096,
                 root_probabilities: np.ndarray | None = None,
                 reach_cache_size: int = 1_000_000):
        if cache_size < 1 or max_batch_histories < 1 or reach_cache_size < 1:
            raise ValueError("Cache and batch sizes must be positive")
        super().__init__(opponent, depth=depth, epsilon=epsilon)
        self.root_probabilities = None
        if root_probabilities is not None:
            if isinstance(opponent, DenseTabularPolicy):
                raise TypeError("Root probability overrides require a neural opponent")
            root_probabilities = np.asarray(root_probabilities, dtype=np.float64)
            if root_probabilities.shape != (self.hand_counts[0], self.k):
                raise ValueError(f"Root probabilities must have shape {(self.hand_counts[0], self.k)}")
            if (not np.all(np.isfinite(root_probabilities)) or
                    np.any(root_probabilities < -1e-8) or
                    not np.allclose(root_probabilities.sum(axis=1), 1.0, atol=1e-6)):
                raise ValueError("Root opening probabilities must be finite distributions")
            self.root_probabilities = root_probabilities.astype(np.float32)
        self.batch_calls = 0
        self.max_batch_histories = max_batch_histories
        # Column a of not_true[hand] is 1 where claim a is false given (hand, opponent hand):
        # the responder's payoff when it calls claim a. Used for depth-1 leaves.
        self._true_by_player = tuple(np.stack(tables, axis=2).astype(np.float64)
                                    for tables in self.truth_by_player)
        self._not_true_by_player = tuple(1.0 - values for values in self._true_by_player)
        if not self.spec.asymmetric_hands:
            self._true = self._true_by_player[0]
            self._not_true = self._not_true_by_player[0]
        self._reach = lru_cache(maxsize=reach_cache_size)(self._reach_uncached)
        if isinstance(opponent, DenseTabularPolicy):
            return
        self._probs = _ProbCache(self._probs_uncached, cache_size)
        self._hand_x_by_player = tuple(opponent.encoder.encode_hands(hands, ())
                                       for hands in self.hands_by_player)
        if not self.spec.asymmetric_hands:
            self._hand_x = self._hand_x_by_player[0]
        self._bits = np.arange(self.k, dtype=np.int64)
        self._ranks = self.spec.ranks

    def _probs_uncached(self, hid: int) -> np.ndarray:
        if hid == 0 and self.root_probabilities is not None:
            row = np.zeros((self.hand_counts[0], self.rules.action_count), dtype=np.float32)
            row[:, 1:self.k + 1] = self.root_probabilities
            return row
        return super()._probs_uncached(hid)

    # ------------------------------------------------------------------
    def _fetch(self, hids: list[int]) -> None:
        """Evaluate the opponent network for many public histories at once."""
        if isinstance(self.opponent, DenseTabularPolicy):
            return
        todo = [h for h in dict.fromkeys(hids) if h not in self._probs]
        if 0 in todo and self.root_probabilities is not None:
            self._probs.put(0, self._probs_uncached(0))
            todo.remove(0)
        if not todo:
            return
        start = time.perf_counter()
        policy = self.opponent
        regret = isinstance(policy, NeuralRegretMatchingPolicy)
        for parity in (0, 1):
            hand_count = self.hand_counts[parity]
            hand_features = self._hand_x_by_player[parity]
            group = [h for h in todo if (h.bit_count() & 1) == parity]
            for at in range(0, len(group), self.max_batch_histories):
                chunk = group[at:at + self.max_batch_histories]
                m = len(chunk)
                x = np.broadcast_to(hand_features, (m, hand_count, hand_features.shape[1])).copy()
                if self.k <= 63:
                    histories = np.asarray(chunk, dtype=np.int64)
                    bits = (histories[:, None] >> self._bits) & 1
                else:
                    width = (self.k + 7) // 8
                    packed = np.frombuffer(
                        b"".join(history.to_bytes(width, "little") for history in chunk),
                        dtype=np.uint8,
                    ).reshape(m, width)
                    bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :self.k]
                x[:, :, self._ranks:self._ranks + self.k] = bits[:, None, :]
                mask = np.zeros((m, self.rules.action_count), dtype=bool)
                for i, h in enumerate(chunk):
                    for action in self._actions(h):
                        mask[i, self.rules.action_column(action)] = True
                with torch.inference_mode():
                    logits = policy._model(parity)(
                        torch.from_numpy(x.reshape(m * hand_count, -1)).to(policy.device)
                    ).reshape(m, hand_count, self.rules.action_count)
                    legal = torch.from_numpy(mask).to(logits.device)[:, None, :]
                    if regret:
                        positive = logits.clamp_min(0) * legal
                        totals = positive.sum(dim=2, keepdim=True)
                        uniform = legal.float() / legal.sum(dim=2, keepdim=True)
                        probs = torch.where(totals > 0, positive / totals.clamp_min(1e-30),
                                            uniform.expand_as(positive))
                    else:
                        probs = torch.softmax(logits.masked_fill(~legal, float("-inf")), dim=2)
                        probs = probs.masked_fill(~legal, 0.0)
                    probs = probs.float().cpu().numpy()
                for i, h in enumerate(chunk):
                    self._probs.put(h, probs[i])
                self.batch_calls += 1
                self.network_queries += 1
                self.network_rows += m * hand_count
        self.network_query_s += time.perf_counter() - start

    def _prefetch(self, hid: int, hand: int, seat: int) -> None:
        """Warm the cache with every opponent history this decision's search can reach."""
        responder = [(hid, self.depth)]
        blockers = self.blockers_by_player[seat][hand]
        while responder:
            opponent = []
            for h, d in responder:
                for action in self._actions(h):
                    if not is_terminal_action(action):
                        opponent.append((h | (1 << action), d))
            self._fetch([h for h, _ in opponent])
            nxt = {}
            for h1, d in opponent:
                if d <= 1:
                    continue
                reach = self._reach(h1, seat)
                S = self._probs(h1)
                baseline = float(np.dot(blockers, reach))
                for action in self._actions(h1):
                    if is_terminal_action(action):
                        continue
                    mass = float(np.dot(blockers, reach * S[:, action + 1]))
                    if mass <= 0 or (baseline > 0 and mass < self.epsilon * baseline):
                        continue
                    nxt[h1 | (1 << action)] = d - 1
            responder = list(nxt.items())

    def depth_one_choices_many(self, histories, hands, seat: int,
                               history_batch_size: int = 32) -> np.ndarray:
        """Choose at many depth-one infosets, batching shared policy queries.

        Multiple responder hands at the same public history share the same
        opponent policy rows and reach vector.  Fetch those rows for a group of
        histories, then evaluate all requested hands for each history at once.
        """
        if self.depth != 1:
            raise ValueError("Only depth-one choices are supported")
        if seat not in (0, 1) or history_batch_size < 1:
            raise ValueError("Invalid seat or history batch size")
        histories = np.asarray(histories, dtype=object)
        hands = np.asarray(hands, dtype=np.int64)
        if histories.shape != hands.shape or histories.ndim != 1:
            raise ValueError("Histories and hands must be one-dimensional and aligned")
        if np.any(hands < 0) or np.any(hands >= self.hand_counts[seat]):
            raise ValueError("Hand index is outside the responder's hand domain")
        if any(int(history) < 0 or int(history) >= 1 << self.k or
               int(history).bit_count() % 2 != seat for history in histories):
            raise ValueError("Histories must be valid responder decision points")
        result = np.empty(len(hands), dtype=np.int16)
        groups = {}
        for index, hid in enumerate(histories):
            groups.setdefault(int(hid), []).append(index)
        unique = list(groups)
        for first in range(0, len(unique), history_batch_size):
            batch = unique[first:first + history_batch_size]
            needed = []
            for hid in batch:
                needed.extend(hid | (1 << action) for action in self._actions(hid)
                              if not is_terminal_action(action))
                ancestor = hid
                while ancestor:
                    action = self._last_claim(ancestor)
                    prev = ancestor ^ (1 << action)
                    if (prev.bit_count() & 1) != seat:
                        needed.append(prev)
                    ancestor = prev
            self._fetch(needed)
            for hid in batch:
                indices = groups[hid]
                requested = hands[indices]
                distinct, inverse = np.unique(requested, return_inverse=True)
                actions = self._depth_one_choices_for_hands(hid, distinct, seat)
                result[indices] = actions[inverse]
        return result

    def _depth_one_choices_for_hands(self, hid: int, hands: np.ndarray,
                                     seat: int) -> np.ndarray:
        actions, values = self._depth_one_values_for_hands(hid, hands, seat)
        return np.asarray(actions, dtype=np.int16)[values.argmax(axis=1)]

    def _depth_one_values_for_hands(self, hid: int, hands: np.ndarray,
                                   seat: int):
        reach = self._reach(hid, seat)
        bw = self.blockers_by_player[seat][hands] * reach[None, :]
        not_true = self._not_true_by_player[seat][hands]
        true = self._true_by_player[seat][hands]
        actions = self._actions(hid)
        values = np.full((len(hands), len(actions)), -1.0, dtype=np.float64)
        if CALL in actions:
            last = self._last_claim(hid)
            values[:, actions.index(CALL)] = np.einsum(
                "hn,hn->h", bw, not_true[:, :, last])
        if EXACT in actions:
            values[:, actions.index(EXACT)] = np.einsum(
                "hn,hn->h", bw, self.exact_truth_by_player[seat][self._last_claim(hid)][hands])
        claim_positions = [i for i, action in enumerate(actions) if not is_terminal_action(action)]
        if claim_positions:
            claims = np.asarray([actions[i] for i in claim_positions], dtype=np.int64)
            S = np.stack([self._probs(hid | (1 << int(action))) for action in claims])
            legal = np.zeros((len(claims), self.rules.action_count), dtype=bool)
            legal[:, 0] = True
            legal[:, 1:self.k + 1] = np.arange(self.k)[None, :] > claims[:, None]
            if self.spec.allow_exact:
                legal[:, self.rules.action_column(EXACT)] = True
            masses = np.einsum("hn,mnc->hmc", bw, S)
            baseline = bw.sum(axis=1)[:, None, None]
            alive = (masses > 0) & legal[None, :, :]
            pruned = alive & (baseline > 0) & (masses < self.epsilon * baseline)
            pruned[:, :, 0] = False
            if self.spec.allow_exact:
                pruned[:, :, self.rules.action_column(EXACT)] = False
            self.search_branches += int(alive.sum())
            self.skipped_search_branches += int(pruned.sum())
            keep = alive & ~pruned
            call_value = np.einsum("hn,mn,hnm->hm", bw, S[:, :, 0], true[:, :, claims])
            leaf = np.einsum("hn,mnc,hnc->hmc", bw, S[:, :, 1:self.k + 1], not_true)
            values[:, claim_positions] = (
                np.where(keep[:, :, 0], call_value, 0.0)
                + (leaf * keep[:, :, 1:self.k + 1]).sum(axis=2))
            if self.spec.allow_exact:
                exact_column = self.rules.action_column(EXACT)
                not_exact = np.stack([~self.exact_truth_by_player[seat][claim][hands]
                                      for claim in claims], axis=1)
                exact_value = np.einsum("hn,mn,hmn->hm", bw, S[:, :, exact_column], not_exact)
                values[:, claim_positions] += np.where(keep[:, :, exact_column], exact_value, 0.0)
        return actions, values

    def _next_opponent(self, hid: int, hand: int, seat: int,
                       depth: int, *, planning: bool) -> float:
        """Vectorised planning step: all opponent replies' masses in one product."""
        if not planning or self.spec.allow_exact:
            return super()._next_opponent(hid, hand, seat, depth, planning=planning)
        reach = self._reach(hid, seat)
        S = self._probs(hid)
        actions = self._actions(hid)
        cols = np.fromiter((0 if a == CALL else a + 1 for a in actions), dtype=np.int64,
                           count=len(actions))
        bw = self.blockers_by_player[seat][hand] * reach
        baseline = float(bw.sum())
        masses = bw @ S[:, cols]
        alive = masses > 0
        is_call = cols == 0
        pruned = alive & ~is_call & (baseline > 0) & (masses < self.epsilon * baseline)
        self.search_branches += int(alive.sum())
        self.skipped_search_branches += int(pruned.sum())
        keep = alive & ~pruned
        total = 0.0
        if is_call.any() and keep[is_call].any():
            # The opponent calls our last claim: we win when it is true.
            last = self._last_claim(hid)
            total += float((bw * S[:, 0]) @ self._true_by_player[seat][hand][:, last])
        claim_idx = np.flatnonzero(keep & ~is_call)
        if not len(claim_idx):
            return total
        if depth > 1:
            for i in claim_idx:
                total += self._plan(hid | (1 << actions[i]), hand, seat, depth - 1)
            return total
        # Depth-1 leaves: we call the opponent's raise immediately.
        claims = cols[claim_idx] - 1
        leaf = (bw[:, None] * S[:, cols[claim_idx]]) * self._not_true_by_player[seat][hand][:, claims]
        return total + float(leaf.sum())

    def _depth_one_action_values(self, hid: int, hand: int, seat: int):
        actions, values = self._depth_one_values_for_hands(hid, np.asarray([hand]), seat)
        return actions, values[0]

    def _plan_uncached(self, hid: int, hand: int, seat: int, depth: int) -> float:
        """Depth-1 responder nodes in one batched computation over all our actions."""
        if depth != 1:
            return super()._plan_uncached(hid, hand, seat, depth)
        self.plan_nodes += 1
        _, values = self._depth_one_action_values(hid, hand, seat)
        return float(values.max())

    def _choice_uncached(self, hid: int, hand: int, seat: int) -> int:
        if not isinstance(self.opponent, DenseTabularPolicy):
            self._prefetch(hid, hand, seat)
        if self.depth != 1:
            return super()._choice_uncached(hid, hand, seat)
        actions, values = self._depth_one_action_values(hid, hand, seat)
        return actions[int(values.argmax())]
