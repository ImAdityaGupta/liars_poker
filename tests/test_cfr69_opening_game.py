"""Checks for the opening game whose leaf choice is by opponent information set."""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.solve_cfr69_opening_game import action_values, opponent_reply, solve


def test_leaf_choice_uses_opponent_hand_not_our_hand():
    chance = np.full((2, 2), 0.25)
    policy = np.array([[1.0], [1.0]])
    values = np.zeros((1, 2, 2, 2))
    # Against opponent hand 0, option 0 is good for our hand 0 and bad for our
    # hand 1; option 1 reverses these. Neither option can be chosen separately
    # for the two hidden candidate hands.
    values[0, :, 0, 0] = (1.0, -1.0)
    values[0, :, 0, 1] = (-1.0, 1.0)
    values[0, :, 1, 0] = (1.0, 1.0)
    values[0, :, 1, 1] = (-1.0, -1.0)
    reply = opponent_reply(policy, values, chance)
    assert reply.shape == (1, 2)
    assert reply[0, 0] == 0  # tied over our possible hands
    assert reply[0, 1] == 1
    q = action_values(values, chance, reply)
    np.testing.assert_allclose(q[:, 0], (0.0, -1.0))


def test_one_value_favors_each_hands_best_opening():
    chance = np.full((2, 2), 0.25)
    blueprint = np.full((2, 2), 0.5)
    values = np.zeros((2, 2, 2, 1))
    values[0, 0, :, 0] = 0.8
    values[1, 0, :, 0] = -0.8
    values[0, 1, :, 0] = -0.6
    values[1, 1, :, 0] = 0.6
    result = solve(values, chance, blueprint, 100, (100,))[100][0]
    assert result[0, 0] > 0.95
    assert result[1, 1] > 0.95


if __name__ == "__main__":
    test_leaf_choice_uses_opponent_hand_not_our_hand()
    test_one_value_favors_each_hands_best_opening()
