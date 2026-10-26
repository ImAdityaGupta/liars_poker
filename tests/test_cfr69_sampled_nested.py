"""Small exact checks for the sampled nested continuation prototype."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_sampled_nested import (
    p2_raise, sampled_leaf_batch, uniform_terminal_backup,
)


def test_uniform_backup_matches_scalar_game_tree():
    truth = np.array([False, True, False, True, False], dtype=bool)[:, None, None]
    values = uniform_terminal_backup(truth)

    def p1_turn(claim, option):
        call = -1.0 if truth[claim, 0, 0] else 1.0
        if claim == len(truth) - 1:
            return call
        return .5 * call + .5 * np.mean([
            after_p1(next_claim, option)
            for next_claim in range(claim + 1, len(truth))])

    def after_p1(claim, option):
        raised = p2_raise(claim, option, len(truth))
        if raised is None:
            return 1.0 if truth[claim, 0, 0] else -1.0
        return p1_turn(raised, option)

    for claim in range(len(truth)):
        for option in range(4):
            np.testing.assert_allclose(values[claim, 0, 0, option],
                                       after_p1(claim, option), atol=1e-6)


def test_sampled_rollout_visits_a_later_resolve_then_exact_terminal():
    class RaiseOneResolver:
        def __init__(self):
            self.truth = np.zeros((6, 1, 1), dtype=bool)
            self.truth[2, 0, 0] = True
            self.truth[5, 0, 0] = True
            self.k = 6
            self.cache = {}
            self.cache_hits = 0
            self.cfr_seconds = 0.0
            self.values_seconds = 0.0
            self.entry_sum = 0.0

        def rows(self, history, chance):
            self.cache[history] = (None, chance.copy())
            rows = np.zeros((1, self.k - history[-1]), np.float32)
            rows[0, 1] = 1.0
            return rows

    resolver = RaiseOneResolver()
    result = sampled_leaf_batch(
        resolver, (0, 1), np.ones((1, 1), dtype=np.float32),
        [2], np.array([[0, 0]], dtype=np.int16), 1, 7)
    assert result["passes"] == 2
    assert result["unique_later_resolves"] == 2
    assert result["sampled_p1_visits"] == 4
    assert [cell["mean_p1_payoff"] for cell in result["cells"]] == [
        1.0, -1.0, 1.0, -1.0]


if __name__ == "__main__":
    test_uniform_backup_matches_scalar_game_tree()
    test_sampled_rollout_visits_a_later_resolve_then_exact_terminal()
