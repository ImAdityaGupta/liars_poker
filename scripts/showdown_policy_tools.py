"""Shared tools for reading a Showdown policy heuristically.

Loads a saved policy, enumerates its self-play tree exactly (pruning public histories
whose joint reach falls below a threshold), and labels claims and hands. Used by the
per-allocation analyses behind docs/policy_analysis/ and by the hand-written
pseudo-policies they test.
"""
from __future__ import annotations

import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from liars_poker.core import possible_starting_hands  # noqa: E402
from liars_poker.env import rules_for_spec  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402

FAMILY = {"RankHigh": "H", "Pair": "P", "TwoPair": "2P", "Trips": "T", "FullHouse": "FH", "Quads": "Q"}
NEED = {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}


class Game:
    def __init__(self, policy_dir: str | Path):
        self.policy, self.spec = load_policy(str(policy_dir))
        self.rules = rules_for_spec(self.spec)
        self.R = self.spec.ranks
        self.k = len(self.rules.claims)
        self.A = self.rules.action_count
        self.hands = [tuple(possible_starting_hands(self.spec, pid)) for pid in (0, 1)]
        self.counts = [np.array([[h.count(r) for r in range(self.R + 1)] for h in hs]) for hs in self.hands]
        self.deal = self._deal_matrix()
        self.truth = np.array([[[self.rules.claim_holds(c, self.counts[0][i] + self.counts[1][j])
                                 for j in range(len(self.hands[1]))] for i in range(len(self.hands[0]))]
                               for c in range(self.k)])
        self._cache: dict[int, np.ndarray] = {}

    # ----- labels -----
    def name(self, action: int) -> str:
        if action == CALL:
            return "CALL"
        kind, v = self.rules.claims[action]
        if kind == "TwoPair":
            lo, hi = self.rules.two_pair_ranks[v]
            return f"2P{hi}{lo}"
        if kind == "FullHouse":
            t, p = self.rules.full_house_ranks[v]
            return f"FH{t}{p}"
        return FAMILY[kind] + str(v)

    def family(self, action: int) -> str:
        return "CALL" if action == CALL else FAMILY[self.rules.claims[action][0]]

    def hand_name(self, pid: int, i: int) -> str:
        return "".join(map(str, self.hands[pid][i]))

    def requirements(self, action: int):
        return self.rules.claim_requirements(action)

    def own_support(self, action: int, counts) -> tuple[int, int]:
        """(cards of the claim the actor holds, cards the claim needs)."""
        req = self.requirements(action)
        return sum(min(counts[r], n) for r, n in req), sum(n for _, n in req)

    # ----- deal -----
    def _deal_matrix(self) -> np.ndarray:
        S = self.spec.suits
        total = self.R * S
        n0, n1 = (len(h) for h in self.hands)
        D = np.zeros((n0, n1))
        k0, k1 = self.spec.hand_sizes
        for i, c0 in enumerate(self.counts[0]):
            p0 = np.prod([comb(S, int(c)) for c in c0[1:]]) / comb(total, k0)
            for j, c1 in enumerate(self.counts[1]):
                if np.any(c0[1:] + c1[1:] > S):
                    continue
                p1 = np.prod([comb(S - int(a), int(b)) for a, b in zip(c0[1:], c1[1:])]) / comb(total - k0, k1)
                D[i, j] = p0 * p1
        assert abs(D.sum() - 1) < 1e-9
        return D

    # ----- policy -----
    @staticmethod
    def history(hid: int, k: int) -> tuple[int, ...]:
        return tuple(i for i in range(k) if (hid >> i) & 1)

    def legal(self, hid: int) -> tuple[int, ...]:
        return self.rules.legal_actions_from_last(None if hid == 0 else hid.bit_length() - 1)

    def probs(self, hid: int) -> np.ndarray:
        """(hands of the actor, action columns) for the public history hid."""
        row = self._cache.get(hid)
        if row is None:
            actor = hid.bit_count() & 1
            pol = self.policy
            x = torch.from_numpy(pol.encoder.encode_hands(self.hands[actor], self.history(hid, self.k))).to(pol.device)
            cols = [self.rules.action_column(a) for a in self.legal(hid)]
            with torch.inference_mode():
                p = torch.softmax(pol._model(actor)(x)[:, cols].double(), dim=1).cpu().numpy()
            row = np.zeros((len(self.hands[actor]), self.A))
            row[:, cols] = p
            self._cache[hid] = row
        return row

    # ----- self-play tree -----
    def tree(self, prune: float = 1e-6, probs=None):
        """Enumerate public histories of self-play. Returns (nodes, terminals).

        nodes: list of (hid, reach0, reach1); terminals: list of (hid, action, joint mass matrix).
        `probs` overrides the policy per seat: probs(seat, hid) -> table.
        """
        probs = probs or (lambda seat, hid: self.probs(hid))
        nodes, terms = [], []
        stack = [(0, np.ones(len(self.hands[0])), np.ones(len(self.hands[1])))]
        while stack:
            hid, r0, r1 = stack.pop()
            actor = hid.bit_count() & 1
            nodes.append((hid, r0, r1))
            P = probs(actor, hid)
            for a in self.legal(hid):
                col = self.rules.action_column(a)
                n0 = r0 * P[:, col] if actor == 0 else r0
                n1 = r1 * P[:, col] if actor == 1 else r1
                mass = n0 @ self.deal @ n1
                if mass < prune:
                    continue
                if a == CALL:
                    terms.append((hid, a, self.deal * np.outer(n0, n1)))
                else:
                    stack.append((hid | (1 << a), n0, n1))
        return nodes, terms

    def p1_wins(self, terms) -> float:
        win = 0.0
        for hid, _, M in terms:
            claim = hid.bit_length() - 1
            claimant = (hid.bit_count() - 1) & 1
            true = self.truth[claim]
            win += M[true].sum() if claimant == 0 else M[~true].sum()
        return win

    def posterior_true(self, hid: int, seat: int, reach_opp: np.ndarray) -> np.ndarray:
        """For each own hand of `seat`, P(last claim true) given the opponent's reach."""
        claim = hid.bit_length() - 1
        T = self.truth[claim]
        if seat == 0:
            w = self.deal * reach_opp[None, :]
            return (w * T).sum(1) / np.maximum(w.sum(1), 1e-300)
        w = self.deal * reach_opp[:, None]
        return (w * T).sum(0) / np.maximum(w.sum(0), 1e-300)

    def hand_weight(self, seat: int) -> np.ndarray:
        return self.deal.sum(1) if seat == 0 else self.deal.sum(0)


def fmt_probs(game: Game, row: np.ndarray, top: int = 4, floor: float = 0.02) -> str:
    order = np.argsort(-row)[:top]
    return ", ".join(f"{game.name(game.rules.column_action(c))} {row[c]:.0%}" for c in order if row[c] >= floor)


def summarize(counter: Counter, total: float) -> str:
    return ", ".join(f"{k} {v / total:.1%}" for k, v in counter.most_common())
