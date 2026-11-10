"""Belief-exact, depth-limited responders with lazy opponent queries.

Depth counts the responder's decisions. Depth one is local BR: claim, then
CALL at the next opportunity. Pruning affects planning only; reported values
always evaluate the resulting receding-horizon policy on full opponent support.
"""
from __future__ import annotations

from functools import lru_cache
import time

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.core import card_rank, possible_starting_hands
from liars_poker.env import rules_for_spec
from liars_poker.algo.terminal_payoffs import claim_truth_matrices, exact_truth_matrices
from liars_poker.infoset import CALL, EXACT, is_terminal_action
from liars_poker.policies.base import Policy
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy


class LimitedBestResponse:
    def __init__(self, opponent: Policy, depth: int = 1, epsilon: float = 0.0):
        if depth < 1 or epsilon < 0:
            raise ValueError("depth must be positive and epsilon nonnegative")
        custom_probs = callable(getattr(opponent, "probabilities_for_hid", None))
        if not (isinstance(opponent, (DenseTabularPolicy, NeuralPolicy,
                                     NeuralRegretMatchingPolicy)) or custom_probs):
            raise TypeError("Expected a dense, neural, or public-history probability policy")
        self.opponent = opponent
        self.spec = opponent.spec
        self.rules = rules_for_spec(self.spec)
        self.depth = depth
        self.epsilon = epsilon
        first_hands = tuple(possible_starting_hands(self.spec, 0))
        second_hands = tuple(possible_starting_hands(self.spec, 1)) if self.spec.asymmetric_hands else first_hands
        self.hands_by_player = (first_hands, second_hands)
        self.hand_counts = tuple(map(len, self.hands_by_player))
        self.k = len(self.rules.claims)
        self.network_queries = 0
        self.network_rows = 0
        self.network_query_s = 0.0
        self.blockers_by_player = []
        self.hand_weights_by_player = []
        ranks = []
        for pid, hands in enumerate(self.hands_by_player):
            if pid == 1 and not self.spec.asymmetric_hands:
                self.blockers_by_player.append(self.blockers_by_player[0])
                self.hand_weights_by_player.append(self.hand_weights_by_player[0])
                ranks.append(ranks[0])
                continue
            self.blockers_by_player.append(np.array([
                [adjustment_factor(self.spec, own, opponent_hand)
                 for opponent_hand in self.hands_by_player[1 - pid]] for own in hands
            ], dtype=np.float64))
            self.hand_weights_by_player.append(np.array([
                adjustment_factor(self.spec, (), hand) for hand in hands
            ], dtype=np.float64))
            ranks.append(np.array([[sum(card_rank(card, self.spec) == rank for card in hand)
                                    for rank in range(self.spec.ranks + 1)] for hand in hands]))
        truth = claim_truth_matrices(self.rules, ranks[0], ranks[1])
        self.truth_by_player = (truth, [matrix.T for matrix in truth])
        exact_truth = exact_truth_matrices(truth) if self.spec.allow_exact else None
        self.exact_truth_by_player = ((exact_truth, [matrix.T for matrix in exact_truth])
                                     if exact_truth is not None else (None, None))
        if not self.spec.asymmetric_hands:
            self.hands = self.hands_by_player[0]
            self.n = self.hand_counts[0]
            self.blockers = self.blockers_by_player[0]
            self.hand_weights = self.hand_weights_by_player[0]
            self.truth = truth
            self.exact_truth = exact_truth
        self.plan_nodes = 0
        self.eval_nodes = 0
        self.skipped_search_branches = 0
        self.search_branches = 0
        # Per-run caches release their policy and search trees when this run ends.
        self._actions = lru_cache(maxsize=100_000)(self._actions_uncached)
        self._probs = lru_cache(maxsize=100_000)(self._probs_uncached)
        self._reach = lru_cache(maxsize=100_000)(self._reach_uncached)
        self._plan = lru_cache(maxsize=250_000)(self._plan_uncached)
        self._choice = lru_cache(maxsize=100_000)(self._choice_uncached)
        self._evaluate = lru_cache(maxsize=100_000)(self._evaluate_uncached)

    @staticmethod
    def _last_claim(hid: int) -> int:
        return hid.bit_length() - 1

    def _actions_uncached(self, hid: int) -> tuple[int, ...]:
        return self.rules.legal_actions_from_last(None if hid == 0 else self._last_claim(hid))

    def _probs_uncached(self, hid: int) -> np.ndarray:
        """One policy query for every opponent hand at this public history."""
        actor = hid.bit_count() & 1
        hands = self.hands_by_player[actor]
        hand_count = self.hand_counts[actor]
        if isinstance(self.opponent, DenseTabularPolicy):
            return self.opponent.S[hid]
        custom_probs = getattr(self.opponent, "probabilities_for_hid", None)
        if callable(custom_probs):
            row = np.asarray(custom_probs(hid), dtype=np.float64)
            if row.shape != (hand_count, self.rules.action_count):
                raise ValueError("Custom policy returned an invalid probability table")
            if np.any(row < -1e-8) or not np.all(np.isfinite(row)):
                raise ValueError("Custom policy returned invalid probabilities")
            return row
        start = time.perf_counter()
        policy = self.opponent
        history = tuple(i for i in range(self.k) if (hid >> i) & 1)
        x = torch.from_numpy(policy.encoder.encode_hands(hands, history)).to(policy.device)
        legal = self._actions(hid)
        cols = [self.rules.action_column(action) for action in legal]
        with torch.inference_mode():
            logits = policy._model(hid.bit_count() & 1)(x)
            selected = logits[:, cols]
            if isinstance(policy, NeuralRegretMatchingPolicy):
                positive = selected.clamp_min(0)
                totals = positive.sum(dim=1, keepdim=True)
                probs = torch.where(totals > 0, positive / totals.clamp_min(1e-30),
                                    torch.full_like(positive, 1.0 / len(cols)))
            else:
                probs = torch.softmax(selected, dim=1)
            row = np.zeros((hand_count, self.rules.action_count), dtype=np.float32)
            row[:, cols] = probs.cpu().numpy()
        self.network_queries += 1
        self.network_rows += hand_count
        self.network_query_s += time.perf_counter() - start
        return row

    def _reach_uncached(self, hid: int, seat: int) -> np.ndarray:
        if isinstance(self.opponent, DenseTabularPolicy):
            return self.opponent.L_pid1[hid] if seat == 0 else self.opponent.L_pid0[hid]
        if hid == 0:
            return np.ones(self.hand_counts[1 - seat], dtype=np.float64)
        action = self._last_claim(hid)
        prev = hid ^ (1 << action)
        reach = self._reach(prev, seat)
        if (prev.bit_count() & 1) != seat:
            return reach * self._probs(prev)[:, action + 1]
        return reach

    def _win(self, hid: int, hand: int, seat: int, caller: int,
             reach: np.ndarray, action: int = CALL) -> float:
        mass = self.blockers_by_player[seat][hand] * reach
        truth = (self.exact_truth_by_player[seat] if action == EXACT else self.truth_by_player[seat])[self._last_claim(hid)][hand]
        return float(np.dot(mass, truth if (caller != seat) == (action == CALL) else ~truth))

    def _next_opponent(self, hid: int, hand: int, seat: int,
                       depth: int, *, planning: bool) -> float:
        """Value after our claim; opponent acts at hid."""
        reach = self._reach(hid, seat)
        S = self._probs(hid)
        baseline_mass = float(np.dot(self.blockers_by_player[seat][hand], reach))
        total = 0.0
        for action in self._actions(hid):
            col = self.rules.action_column(action)
            weighted = reach * S[:, col]
            branch_mass = float(np.dot(self.blockers_by_player[seat][hand], weighted))
            if branch_mass <= 0:
                continue
            if planning:
                self.search_branches += 1
                if not is_terminal_action(action) and baseline_mass > 0 and branch_mass < self.epsilon * baseline_mass:
                    self.skipped_search_branches += 1
                    continue
            if is_terminal_action(action):
                total += self._win(hid, hand, seat, 1 - seat, weighted, action)
            else:
                next_hid = hid | (1 << action)
                if planning:
                    total += (self._plan(next_hid, hand, seat, depth - 1)
                              if depth > 1 else self._win(next_hid, hand, seat, seat,
                                                           self._reach(next_hid, seat)))
                else:
                    total += self._evaluate(next_hid, hand, seat)
        return total

    def _plan_uncached(self, hid: int, hand: int, seat: int, depth: int) -> float:
        self.plan_nodes += 1
        reach = self._reach(hid, seat)
        best = -1.0
        for action in self._actions(hid):
            value = (self._win(hid, hand, seat, seat, reach, action) if is_terminal_action(action) else
                     self._next_opponent(hid | (1 << action), hand, seat, depth,
                                         planning=True))
            if value > best:
                best = value
        return best

    def _choice_uncached(self, hid: int, hand: int, seat: int) -> int:
        reach = self._reach(hid, seat)
        best_action = self._actions(hid)[0]
        best = -1.0
        for action in self._actions(hid):
            value = (self._win(hid, hand, seat, seat, reach, action) if is_terminal_action(action) else
                     self._next_opponent(hid | (1 << action), hand, seat, self.depth,
                                         planning=True))
            if value > best:
                best, best_action = value, action
        return best_action

    def _evaluate_uncached(self, hid: int, hand: int, seat: int) -> float:
        self.eval_nodes += 1
        if (hid.bit_count() & 1) != seat:
            reach = self._reach(hid, seat)
            S = self._probs(hid)
            value = 0.0
            for action in self._actions(hid):
                col = self.rules.action_column(action)
                if is_terminal_action(action):
                    value += self._win(hid, hand, seat, 1 - seat, reach * S[:, col], action)
                elif np.any(S[:, col] * reach):
                    value += self._evaluate(hid | (1 << action), hand, seat)
            return value
        action = self._choice(hid, hand, seat)
        if is_terminal_action(action):
            return self._win(hid, hand, seat, seat, self._reach(hid, seat), action)
        return self._next_opponent(hid | (1 << action), hand, seat, self.depth,
                                   planning=False)

    def evaluate_seat(self, seat: int) -> dict:
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        start = time.perf_counter()
        values = np.array([self._evaluate(0, index, seat) for index in range(self.hand_counts[seat])])
        initial_mass = self.blockers_by_player[seat].sum(axis=1)
        weights = self.hand_weights_by_player[seat]
        p = float(np.dot(weights, values / initial_mass) / weights.sum())
        return {"seat": seat, "p": p, "elapsed_s": time.perf_counter() - start,
                "plan_nodes": self.plan_nodes, "eval_nodes": self.eval_nodes,
                "search_branches": self.search_branches,
                "skipped_search_branches": self.skipped_search_branches,
                "network_queries": self.network_queries,
                "network_rows": self.network_rows,
                "network_query_s": self.network_query_s,
                "policy_cache": self._probs.cache_info()._asdict(),
                "reach_cache": self._reach.cache_info()._asdict()}
