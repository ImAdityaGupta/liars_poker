"""Small exact-game checks for the Call-horizon gadget CFR+ solver."""
from pathlib import Path
from itertools import product
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.solve_cfr69_call_horizon_cfr import (
    gadget_bounds, solve_call_horizon_cfr, solve_call_horizon_cfr_batch)
from scripts.solve_cfr69_call_horizon_lp import p2_hand_values


def game():
    truth = np.array([
        [[True, False], [False, True]],
        [[True, True], [False, False]],
        [[False, True], [True, False]],
        [[True, False], [True, True]],
    ])
    chance = np.array([[.30, .20], [.10, .40]])
    reference = np.array([[.25, .35, .25, .15],
                          [.25, .20, .35, .20]])
    return chance, truth, reference


def test_reference_is_exact_gadget_floor():
    chance, truth, reference = game()
    leaf = np.zeros((4, 2, 4))
    leaf[:, :, 0] = 1.
    root = np.zeros((2, 2))
    root[:, 1] = 1.
    audit = gadget_bounds(reference, root, leaf, chance, truth, 0, reference)
    assert abs(audit["duality_gap"]) < 1e-12
    assert abs(audit["weighted_guard_shortfall"]) < 1e-12
    old = p2_hand_values(reference, chance, truth, 0)
    assert np.isclose(audit["reference_value"], old.sum())


def test_cfr_average_approaches_exact_gadget_value():
    chance, truth, reference = game()
    policy, audit = solve_call_horizon_cfr(
        chance, truth, 0, reference, iterations=3000, device="cpu")
    assert np.allclose(policy.sum(axis=1), 1., atol=1e-5)
    assert np.min(policy) >= 0.
    assert audit["p2_best_p1_value"] <= audit["reference_value"] + 1e-6
    assert audit["p1_best_p1_value"] >= audit["reference_value"] - 1e-6
    assert audit["duality_gap"] < 0.03
    assert audit["weighted_guard_shortfall"] < 0.02


def test_duality_bounds_match_explicit_pure_best_responses():
    chance, truth, reference = game()
    n, actions = reference.shape
    policy = np.array([[.1, .2, .3, .4], [.4, .1, .2, .3]])
    root = np.array([[.6, .4], [.2, .8]])
    leaf = np.zeros((actions, n, actions))
    leaf[:, :, 0] = 1.
    leaf[1, :, 0] = 0.2
    leaf[1, :, 2] = 0.3
    leaf[1, :, 3] = 0.5
    leaf[2, :, 0] = 0.7
    leaf[2, :, 3] = 0.3
    audit = gadget_bounds(policy, root, leaf, chance, truth, 0, reference)
    mass = chance.sum(axis=0)
    cond = chance / mass[None]
    sign = 2 * truth.astype(float) - 1

    def payoff(a, b, x, y):
        return -sign[0, x, y] if a == 0 else (
            sign[a, x, y] if b == 0 else -sign[b, x, y])

    old = []
    lower = 0.
    for y in range(n):
        def entered(rows):
            result = sum(cond[x, y] * rows[x, 0] * payoff(0, 0, x, y)
                         for x in range(n))
            for a in range(1, actions):
                result += min(sum(cond[x, y] * rows[x, a] * payoff(a, b, x, y)
                                  for x in range(n))
                              for b in (0, *range(a + 1, actions)))
            return result
        old.append(entered(reference))
        lower += mass[y] * min(old[-1], entered(policy))

    upper = -np.inf
    for pure in product(range(actions), repeat=n):
        value = 0.
        for y in range(n):
            value += mass[y] * root[y, 1] * old[y]
            for x, a in enumerate(pure):
                leaf_value = sum(leaf[a, y, b] * payoff(a, b, x, y)
                                 for b in range(actions))
                value += chance[x, y] * root[y, 0] * leaf_value
        upper = max(upper, value)
    assert np.isclose(audit["p2_best_p1_value"], lower)
    assert np.isclose(audit["p1_best_p1_value"], upper)


def test_batched_roots_match_separate_solves():
    chance, truth, reference = game()
    other_chance = np.array([[.12, .18], [.28, .42]])
    other_reference = reference[:, ::-1].copy()
    chances = np.stack((chance, other_chance))
    references = np.stack((reference, other_reference))
    batched, audits = solve_call_horizon_cfr_batch(
        chances, truth, 0, references, iterations=120, device="cpu")
    for i in range(2):
        single, audit = solve_call_horizon_cfr(
            chances[i], truth, 0, references[i], iterations=120, device="cpu")
        assert np.allclose(batched[i], single, atol=1e-6)
        for key in ("reference_value", "duality_gap", "min_hand_gain",
                    "entered_value", "root_entry_probability"):
            assert np.isclose(audits[i][key], audit[key], atol=1e-6)
    precise, _ = solve_call_horizon_cfr_batch(
        chances, truth, 0, references, iterations=120,
        device="cpu", precision="float64")
    assert np.allclose(precise, batched, atol=1e-6)


if __name__ == "__main__":
    test_reference_is_exact_gadget_floor()
    test_cfr_average_approaches_exact_gadget_value()
    test_duality_bounds_match_explicit_pure_best_responses()
    test_batched_roots_match_separate_solves()
