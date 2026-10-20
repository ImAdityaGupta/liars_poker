import numpy as np

from liars_poker.infoset import CALL
from scripts.measure_cfr69_claim_reach import play_banked


class TinySolver:
    k = 3

    def _actions(self, history):
        return {0: (0,), 1: (CALL, 1), 3: (CALL, 2), 7: (CALL,)}[history]

    def _probs(self, history):
        row = {0: [0, 1, 0, 0],
               1: [0.25, 0, 0.75, 0],
               3: [0.5, 0, 0, 0.5],
               7: [1, 0, 0, 0]}[history]
        return np.asarray([row, row])

    def _choice(self, history, hand, seat):
        return 0 if history == 0 else CALL


def test_banked_calls_preserve_terminal_distribution_and_late_opportunities():
    solver = TinySolver()
    rng = np.random.default_rng(0)
    end, eligible = play_banked(solver, (0, 1), "blueprint_self", rng, cutoff=1)
    np.testing.assert_allclose(end, [0.25, 0.375, 0.375])
    np.testing.assert_allclose(eligible[0], [0, 0.75, 0])
    np.testing.assert_allclose(eligible[1], [0, 0, 0.375])

    end, eligible = play_banked(solver, (0, 1), "responder_first", rng, cutoff=1)
    np.testing.assert_allclose(end, [0.25, 0.75, 0])
    np.testing.assert_allclose(eligible, 0)


if __name__ == "__main__":
    test_banked_calls_preserve_terminal_distribution_and_late_opportunities()
