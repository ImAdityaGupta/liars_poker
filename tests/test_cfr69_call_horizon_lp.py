import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.solve_cfr69_call_horizon_lp import (
    p2_hand_values, solve_call_horizon, solve_call_horizon_cuts,
)


def test_guarded_call_horizon_lp_solves_full_reply_game():
    # Two private hands per player, four ordered claims, and one P1 decision.
    truth = np.array([
        [[True, False], [False, True]],
        [[True, True], [False, False]],
        [[False, True], [True, False]],
        [[True, False], [True, True]],
    ])
    chance = np.array([[.30, .20], [.10, .40]])
    reference = np.array([[.25, .35, .25, .15],
                          [.25, .20, .35, .20]])
    policy, details = solve_call_horizon(chance, truth, 0, reference,
                                         method="highs-ds", time_limit=20.)
    assert np.allclose(policy.sum(axis=1), 1)
    assert np.min(policy) >= -1e-9
    old = p2_hand_values(reference, chance, truth, 0)
    new = p2_hand_values(policy, chance, truth, 0)
    assert np.all(new >= old - 2e-6)
    assert new.sum() >= old.sum() - 2e-6
    assert details["inequalities"] == 2 * (3 + 2 + 1) + 2
    cut_policy, cut_details = solve_call_horizon_cuts(
        chance, truth, 0, reference, method="highs-ds", time_limit=20.)
    assert np.isclose(p2_hand_values(cut_policy, chance, truth, 0).sum(),
                      new.sum(), atol=1e-6)
    assert cut_details["inequalities"] <= details["inequalities"]


def test_forced_call_at_last_claim():
    truth = np.ones((2, 2, 2), bool)
    chance = np.full((2, 2), .25)
    policy, _ = solve_call_horizon(chance, truth, 1,
                                   np.ones((2, 1)))
    assert np.array_equal(policy, np.ones((2, 1)))


if __name__ == "__main__":
    test_guarded_call_horizon_lp_solves_full_reply_game()
    test_forced_call_at_last_claim()
