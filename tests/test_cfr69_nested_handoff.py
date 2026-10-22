"""Reach and action-layout checks for the two repeated-resolve handoffs."""
from itertools import combinations
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.core import GameSpec, possible_starting_hands
from liars_poker.policies.neural import NeuralPolicy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.cfr69_nested_handoff import (
    P1PrefixPolicy, counterfactual_pair_weights, expand_local_response,
    response_index,
)
from scripts.run_cfr69_guarded_first_response import root_outside


@contextmanager
def raises(error_type):
    try:
        yield
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def fixture():
    spec = GameSpec(ranks=3, suits=2, hand_size=1,
                    claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
    hands = tuple(possible_starting_hands(spec))
    k = len(NeuralPolicy(spec, hidden_sizes=(8, 8)).rules.claims)
    assert k >= 6
    n = len(hands)
    opening = np.zeros((n, k), np.float32)
    opening[:, 0] = 1
    pairs, deal = deal_distribution(spec, hands)
    return spec, hands, k, opening, pairs, deal


def first_response_rows(n, k):
    rows = np.zeros((n, k + 1), np.float32)
    rows[:, 0] = .5
    rows[:, 3] = .5  # Raise to claim 2 after the (0,1) public root.
    rows[0, 0] = .2
    rows[0, 3] = .8
    return rows


def test_response_index_and_local_action_layout():
    k = 8
    for index, (c, r) in enumerate(combinations(range(k), 2)):
        assert response_index(c, r, k) == index
    local = np.asarray([[.2, .3, .5]], np.float32)
    expanded = expand_local_response((0, 1, 2, 5), [-1, 6, 7], local, k)
    np.testing.assert_allclose(expanded[0, [0, 7, 8]], local[0])
    assert np.count_nonzero(expanded) == 3


def test_p22_then_first_resolve_handoff_uses_saved_p1_reach_only():
    spec, hands, k, opening, pairs, deal = fixture()
    prefix = P1PrefixPolicy(opening)
    first_chance, first_mass = counterfactual_pair_weights(
        spec, hands, prefix, (0, 1))
    assert np.isclose(first_mass, 1)
    expected = np.zeros_like(first_chance)
    expected[pairs[:, 0], pairs[:, 1]] = deal
    np.testing.assert_allclose(first_chance, expected)
    with raises(KeyError):
        counterfactual_pair_weights(spec, hands, prefix, (0, 1, 2, 3))
    rows = first_response_rows(len(hands), k)
    prefix.install((0, 1), rows)
    chance, mass = counterfactual_pair_weights(spec, hands, prefix, (0, 1, 2, 3))
    expected_weight = deal * rows[pairs[:, 0], 3]
    assert np.isclose(mass, expected_weight.sum())
    np.testing.assert_allclose(chance[pairs[:, 0], pairs[:, 1]],
                               expected_weight / expected_weight.sum())


def test_matched_meta_opening_and_response_then_third_resolve_and_repeat():
    spec, hands, k, opening, pairs, deal = fixture()
    meta_opening = opening.copy()
    meta_opening[0, 0] = .25
    meta_opening[0, 2] = .75
    table = np.zeros((k * (k - 1) // 2, len(hands), k + 1), np.float32)
    table[:, :, 0] = 1
    rows = first_response_rows(len(hands), k)
    table[response_index(0, 1, k)] = rows
    prefix = P1PrefixPolicy(meta_opening, table)
    chance, mass = counterfactual_pair_weights(spec, hands, prefix, (0, 1, 2, 3))
    expected_weight = (deal * meta_opening[pairs[:, 0], 0]
                       * rows[pairs[:, 0], 3])
    assert np.isclose(mass, expected_weight.sum())
    np.testing.assert_allclose(chance[pairs[:, 0], pairs[:, 1]],
                               expected_weight / expected_weight.sum())
    third_rows = np.zeros((len(hands), k + 1), np.float32)
    third_rows[:, 0] = .25
    third_rows[:, 5] = .75  # Raise to claim 4 at the third P1 decision.
    prefix.install((0, 1, 2, 3), third_rows)
    later, later_mass = counterfactual_pair_weights(
        spec, hands, prefix, (0, 1, 2, 3, 4, 5))
    expected_weight *= third_rows[pairs[:, 0], 5]
    assert np.isclose(later_mass, expected_weight.sum())
    np.testing.assert_allclose(later[pairs[:, 0], pairs[:, 1]],
                               expected_weight / expected_weight.sum())
    assert np.isclose(later.sum(), 1)


def test_rejects_illegal_saved_action_mass():
    _, hands, k, opening, _, _ = fixture()
    prefix = P1PrefixPolicy(opening)
    bad = np.zeros((len(hands), k + 1), np.float32)
    bad[:, 1] = 1  # Claim 0 is illegal after P2 has raised to claim 1.
    with raises(ValueError):
        prefix.install((0, 1), bad)


def test_root_opt_out_uses_updated_reach_per_p2_hand_and_p1_action():
    chance = np.asarray([[.35, .15], [.10, .40]])
    reference = np.asarray([[.7, .3], [.2, .8]])
    values = np.arange(2 * 2 * 2 * 3, dtype=np.float64).reshape(2, 2, 2, 3) / 11
    actual = root_outside(values, chance, reference)
    manual = np.empty(2)
    for h2 in range(2):
        menu_value = 0.0
        for action in range(2):
            candidates = [sum(chance[h1, h2] * reference[h1, action] *
                              values[action, h1, h2, option] for h1 in range(2))
                          for option in range(3)]
            menu_value += min(candidates)
        manual[h2] = -menu_value / chance[:, h2].sum()
    np.testing.assert_allclose(actual, manual)
    shifted = chance * np.asarray([.2, 1.8])[:, None]
    assert not np.allclose(root_outside(values, shifted, reference), actual)


if __name__ == "__main__":
    test_response_index_and_local_action_layout()
    test_p22_then_first_resolve_handoff_uses_saved_p1_reach_only()
    test_matched_meta_opening_and_response_then_third_resolve_and_repeat()
    test_rejects_illegal_saved_action_mass()
    test_root_opt_out_uses_updated_reach_per_p2_hand_and_p1_action()
