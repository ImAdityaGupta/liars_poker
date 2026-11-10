from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from liars_poker.core import GameSpec, card_rank, generate_deck, possible_starting_hands
from liars_poker.env import rules_for_spec
from liars_poker.infoset import CALL
from liars_poker.algo.terminal_payoffs import exact_truth_matrices
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy


def _hand_multiplicity(spec: GameSpec, own_hand: tuple[int, ...], other_hand: tuple[int, ...]) -> int:
    available = Counter(generate_deck(spec))
    for card in own_hand:
        available[card] -= 1
        if available[card] < 0:
            return 0
    result = 1
    for card, count in Counter(other_hand).items():
        if available[card] < count:
            return 0
        result *= math.comb(available[card], count)
    return result


@dataclass(frozen=True)
class SubtreeResult:
    weighted_wins: np.ndarray
    mass: np.ndarray
    histories: int
    opponent_queries: int


class StreamingExactBestResponse:
    """Exact BR values without materializing a policy or all public histories."""

    def __init__(self, policy: NeuralPolicy | DenseTabularPolicy, *, batch_histories: int = 128):
        if not isinstance(policy, (NeuralPolicy, DenseTabularPolicy)):
            raise TypeError("Expected a neural or dense tabular policy")
        self.policy = policy
        self.spec = policy.spec
        self.spec.require_symmetric_hands("Streaming exact BR; use best_response_exact for small asymmetric games")
        self.rules = rules_for_spec(self.spec)
        self.claim_count = len(self.rules.claims)
        self.hands = tuple(possible_starting_hands(self.spec))
        self.hand_count = len(self.hands)
        self.batch_histories = batch_histories
        self.raise_actions = []
        self.legal_mask = np.zeros((self.claim_count + 1, self.rules.action_count), dtype=bool)
        for last_claim in range(-1, self.claim_count):
            legal = self.rules.legal_actions_from_last(None if last_claim < 0 else last_claim)
            self.raise_actions.append(tuple(action for action in legal if action >= 0))
            self.legal_mask[last_claim + 1, [self.rules.action_column(action) for action in legal]] = True
        self.hand_weights = np.asarray(
            [_hand_multiplicity(self.spec, (), hand) for hand in self.hands], dtype=np.float64
        )
        self.card_removal = np.asarray(
            [[_hand_multiplicity(self.spec, own, other) for other in self.hands] for own in self.hands],
            dtype=np.float64,
        )
        counts = np.asarray(
            [[sum(card_rank(card, self.spec) == rank for card in hand)
              for rank in range(1, self.spec.ranks + 1)] for hand in self.hands],
            dtype=np.int8,
        )
        self.truth_mass = []
        truth_masks = []
        for kind, rank in self.rules.claims:
            if kind == "TwoPair":
                low, high = self.rules.two_pair_ranks[rank]
                true = ((counts[:, None, low - 1] + counts[None, :, low - 1] >= 2)
                        & (counts[:, None, high - 1] + counts[None, :, high - 1] >= 2))
            elif kind == "FullHouse":
                trip, pair = self.rules.full_house_ranks[rank]
                true = ((counts[:, None, trip - 1] + counts[None, :, trip - 1] >= 3)
                        & (counts[:, None, pair - 1] + counts[None, :, pair - 1] >= 2))
            else:
                required = {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}[kind]
                true = counts[:, None, rank - 1] + counts[None, :, rank - 1] >= required
            self.truth_mass.append(self.card_removal * true)
            truth_masks.append(true)
        self.truth_mass = np.asarray(self.truth_mass)
        self.exact_mass = (np.asarray(exact_truth_matrices(truth_masks)) * self.card_removal
                           if self.spec.allow_exact else None)

        if isinstance(policy, NeuralPolicy):
            self.hand_features = np.asarray(
                [[sum(card_rank(card, self.spec) == rank for card in hand)
                  for rank in range(1, self.spec.ranks + 1)] for hand in self.hands],
                dtype=np.float32,
            )

    def _neural_probabilities(self, hids: np.ndarray, seat: int) -> np.ndarray:
        policy = self.policy
        assert isinstance(policy, NeuralPolicy)
        result = np.zeros((len(hids), self.hand_count, self.rules.action_count), dtype=np.float32)
        device = policy.device
        bits = np.arange(self.claim_count, dtype=np.uint64)
        for offset in range(0, len(hids), self.batch_histories):
            chunk = hids[offset:offset + self.batch_histories]
            history = ((chunk[:, None].astype(np.uint64) >> bits[None, :]) & 1).astype(np.float32)
            features = np.empty(
                (len(chunk), self.hand_count, self.spec.ranks + self.claim_count), dtype=np.float32
            )
            features[:, :, :self.spec.ranks] = self.hand_features[None, :, :]
            features[:, :, self.spec.ranks:] = history[:, None, :]
            flat = torch.from_numpy(features.reshape(-1, features.shape[-1])).to(device)
            with torch.inference_mode():
                flat = policy.encoder.extend_torch(flat)
                logits = policy._model(seat)(flat).reshape(len(chunk), self.hand_count, -1)
                last = np.where(history > 0, np.arange(self.claim_count), -1).max(axis=1)
                legal = self.legal_mask[last + 1]
                legal_tensor = torch.from_numpy(legal).to(device)
                probabilities = torch.softmax(logits.masked_fill(~legal_tensor[:, None, :], -torch.inf), dim=2)
                result[offset:offset + len(chunk)] = probabilities.cpu().numpy()
        return result

    def probabilities(self, hids: np.ndarray, seat: int) -> np.ndarray:
        if isinstance(self.policy, NeuralPolicy):
            return self._neural_probabilities(hids, seat)
        return self.policy.S[hids].copy()

    def terminal_branches(self, last_claim, reach, *, own_turn, policy_row=None):
        branches = []
        for action in self.rules.terminal_actions:
            weighted_reach = reach if own_turn else reach * policy_row[:, self.rules.action_column(action)]
            mass = self.card_removal @ weighted_reach
            if action == CALL:
                true_mass = self.truth_mass[last_claim] @ weighted_reach
                wins = mass - true_mass if own_turn else true_mass
            else:
                success = self.exact_mass[last_claim] @ weighted_reach
                wins = success if own_turn else mass - success
            branches.append((wins, mass))
        return branches

    def solve_subtree(
        self,
        prefix: int,
        opponent_reach: np.ndarray,
        responder_seat: int,
        *,
        max_suffix_claims: int = 16,
    ) -> SubtreeResult:
        if prefix < 0 or prefix >= 1 << self.claim_count:
            raise ValueError("Invalid prefix")
        if responder_seat not in (0, 1):
            raise ValueError("Invalid responder seat")
        first_suffix_claim = prefix.bit_length()
        suffix_claims = self.claim_count - first_suffix_claim
        if suffix_claims > max_suffix_claims:
            raise ValueError("Subtree exceeds max_suffix_claims")
        reach_root = np.asarray(opponent_reach, dtype=np.float64)
        if reach_root.shape != (self.hand_count,):
            raise ValueError("Invalid opponent reach shape")

        node_count = 1 << suffix_claims
        indexes = np.arange(node_count, dtype=np.uint64)
        hids = np.asarray(prefix | (indexes << np.uint64(first_suffix_claim)), dtype=np.int64)
        prefix_depth = prefix.bit_count()
        opponent_indexes = np.asarray(
            [index for index in range(node_count)
             if (prefix_depth + index.bit_count()) % 2 != responder_seat], dtype=np.int64
        )
        policy_rows = self.probabilities(hids[opponent_indexes], 1 - responder_seat)
        opponent_positions = np.full(node_count, -1, dtype=np.int64)
        opponent_positions[opponent_indexes] = np.arange(len(opponent_indexes))

        reaches = np.empty((node_count, self.hand_count), dtype=np.float64)
        reaches[0] = reach_root
        for index in range(1, node_count):
            last_local = index.bit_length() - 1
            parent = index ^ (1 << last_local)
            if opponent_positions[parent] >= 0:
                reaches[index] = reaches[parent] * policy_rows[
                    opponent_positions[parent], :, first_suffix_claim + last_local + 1
                ]
            else:
                reaches[index] = reaches[parent]

        wins = np.zeros_like(reaches)
        masses = np.zeros_like(reaches)
        for index in range(node_count - 1, -1, -1):
            hid = int(hids[index])
            last_claim = hid.bit_length() - 1
            own_turn = opponent_positions[index] < 0
            if last_claim >= 0:
                terminal_branches = self.terminal_branches(
                    last_claim, reaches[index], own_turn=own_turn,
                    policy_row=None if own_turn else policy_rows[opponent_positions[index]],
                )
                call_wins, call_mass = terminal_branches[0]
            if own_turn:
                if last_claim >= 0:
                    best_wins = call_wins
                    best_mass = call_mass
                    best_value = np.divide(
                        best_wins, best_mass, out=np.full(self.hand_count, -np.inf), where=best_mass > 0
                    )
                else:
                    best_value = np.full(self.hand_count, -np.inf)
                    best_wins = np.zeros(self.hand_count)
                    best_mass = np.zeros(self.hand_count)
                if last_claim >= 0:
                    for terminal_wins, terminal_mass in terminal_branches[1:]:
                        terminal_value = np.divide(
                            terminal_wins, terminal_mass,
                            out=np.full(self.hand_count, -np.inf), where=terminal_mass > 0,
                        )
                        improved = terminal_value > best_value
                        best_value = np.where(improved, terminal_value, best_value)
                        best_wins = np.where(improved, terminal_wins, best_wins)
                        best_mass = np.where(improved, terminal_mass, best_mass)
                for claim in self.raise_actions[last_claim + 1]:
                    child = index | (1 << (claim - first_suffix_claim))
                    child_value = np.divide(
                        wins[child], masses[child],
                        out=np.full(self.hand_count, -np.inf), where=masses[child] > 0,
                    )
                    improved = child_value > best_value
                    best_value = np.where(improved, child_value, best_value)
                    best_wins = np.where(improved, wins[child], best_wins)
                    best_mass = np.where(improved, masses[child], best_mass)
                wins[index] = best_wins
                masses[index] = best_mass
            else:
                if last_claim >= 0:
                    wins[index] = sum(branch[0] for branch in terminal_branches)
                    masses[index] = sum(branch[1] for branch in terminal_branches)
                for claim in self.raise_actions[last_claim + 1]:
                    child = index | (1 << (claim - first_suffix_claim))
                    wins[index] += wins[child]
                    masses[index] += masses[child]

        if node_count <= 1024:
            for index in range(node_count - 1, -1, -1):
                expected_mass = self.card_removal @ reaches[index]
                if not np.allclose(masses[index], expected_mass, atol=1e-5):
                    raise AssertionError(f"Mass mismatch at {int(hids[index])}: {masses[index]} != {expected_mass}")
        return SubtreeResult(wins[0].copy(), masses[0].copy(), node_count, len(opponent_indexes))

    def seat_value(self, result: SubtreeResult) -> float:
        per_hand = np.divide(
            result.weighted_wins, result.mass,
            out=np.zeros(self.hand_count), where=result.mass > 0,
        )
        return float(self.hand_weights @ per_hand / self.hand_weights.sum())
