"""Checks for the bounded exact-terminal repeated-resolve smoke."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.smoke_cfr69_nested_tail import (
    NestedTailSmoke, child_counterfactual_chance,
)


def test_child_reach_uses_all_p1_hand_rows_and_no_p2_action_weights():
    chance = np.asarray([[.1, .2], [.3, .4]], dtype=np.float64)
    rows = np.asarray([[.8, .2], [.1, .9]], dtype=np.float64)
    actual = child_counterfactual_chance(chance, rows, 1)
    expected = chance * rows[:, 1, None]
    expected /= expected.sum()
    np.testing.assert_allclose(actual, expected)
    assert not np.allclose(actual.sum(axis=1), chance.sum(axis=1))


def test_nested_resolver_reaches_exact_terminal_calls_without_policy_model():
    torch.set_num_threads(1)
    truth = np.zeros((6, 2, 2), dtype=bool)
    truth[:, 0, 1] = True
    truth[4, 1, 0] = True
    chance = np.asarray([[0, .5], [.5, 0]], dtype=np.float64)
    resolver = NestedTailSmoke(truth, iterations=5, max_resolves=20)
    rows, values = resolver.solve((0, 1), chance)
    assert resolver.resolves > 1
    assert resolver.forced_calls > 0
    assert resolver.max_public_depth > 2
    np.testing.assert_allclose(rows.sum(axis=1), 1, atol=1e-5)
    assert np.isfinite(values).all()
    _, forced = resolver.solve((0, 1, 2, 5), chance)
    np.testing.assert_array_equal(forced, resolver.p1_call(5))


if __name__ == "__main__":
    test_child_reach_uses_all_p1_hand_rows_and_no_p2_action_weights()
    test_nested_resolver_reaches_exact_terminal_calls_without_policy_model()
