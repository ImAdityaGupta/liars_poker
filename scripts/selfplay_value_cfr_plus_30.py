#!/usr/bin/env python3
"""Self-play first-player win probability of a saved 30-claim policy.

Both seats play the policy. Scoring follows the precise BR screen: each sweep
plays one game per first-player hand type, weighted by its exact deal
probability, and the terminal payoff is averaged over the opponent's hand
under the exact posterior given the public actions. The game value v* lies
between 1 - (second-seat BR win rate) and the first-seat BR win rate; the
policy's own self-play value lies in the same interval and is a reference
point inside it.
"""
from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

from evaluate_cfr_plus_30_precise import terminal_expectation  # noqa: E402
from liars_poker.algo.br_limited_dense import LimitedBestResponse  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402


def sample(solver: LimitedBestResponse, hid: int, hand: int, u: float) -> int:
    legal = solver._actions(hid)
    row = solver._probs(hid)[hand]
    probs = np.asarray([row[0 if a == CALL else a + 1] for a in legal], dtype=np.float64)
    probs /= probs.sum()
    return legal[min(int(np.searchsorted(np.cumsum(probs), u, side="right")), len(legal) - 1)]


def first_player_value(solver: LimitedBestResponse, sweeps: int, seed: int) -> np.ndarray:
    """Per-sweep hand-weighted probability that the first player wins."""
    rng = np.random.default_rng(seed)
    own = solver.hand_weights / solver.hand_weights.sum()
    cond = solver.blockers / solver.blockers.sum(axis=1, keepdims=True)
    cdf = np.cumsum(cond, axis=1)
    out = np.empty(sweeps)
    for s in range(sweeps):
        opp_u = rng.random(solver.n)
        act_u = rng.random((solver.n, solver.k + 1))
        total = 0.0
        for hand in range(solver.n):
            opp = min(int(np.searchsorted(cdf[hand], opp_u[hand], side="right")), solver.n - 1)
            hid = 0
            while True:
                turn = hid.bit_count() & 1
                action = sample(solver, hid, hand if turn == 0 else opp, act_u[hand, hid.bit_count()])
                if action == CALL:
                    # Seat 0 is the first player; expectation over its opponent's hand.
                    total += own[hand] * terminal_expectation(solver, hid, hand, 0, turn)
                    break
                hid |= 1 << action
        out[s] = total
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--sweeps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    policy, _ = load_policy(args.policy)
    solver = LimitedBestResponse(policy, depth=1, epsilon=0.0)
    v = first_player_value(solver, args.sweeps, args.seed)
    se = v.std(ddof=1) / math.sqrt(len(v))
    print(f"{args.policy} self_play_first_player={v.mean():.5f} se={se:.5f} games={len(v) * solver.n}", flush=True)


if __name__ == "__main__":
    main()
