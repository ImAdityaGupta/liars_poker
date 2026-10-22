import unittest

import numpy as np
import torch

from liars_poker.core import GameSpec
from liars_poker.core import possible_starting_hands
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from scripts.run_cfr69_guarded_first_response import OverlayResponder


class OverlayResponderTests(unittest.TestCase):
    def test_empty_overlay_r0_matches_plain_responder(self):
        torch.set_num_threads(1)
        spec = GameSpec(ranks=3, suits=2, hand_size=1,
                        claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
        policy = NeuralPolicy(spec, hidden_sizes=(8, 8))
        n = len(tuple(possible_starting_hands(spec)))
        opening = np.zeros((n, len(policy.rules.claims)), dtype=np.float32)
        opening[:, 0] = 1.0
        plain = BatchedLimitedBestResponse(policy, depth=1,
                                           root_probabilities=opening)
        r0 = OverlayResponder(policy, opening, {})
        histories = [1 << 0] * n
        hands = np.arange(n)
        np.testing.assert_array_equal(
            r0.depth_one_choices_many(histories, hands, 1),
            plain.depth_one_choices_many(histories, hands, 1))

    def test_batched_prefetch_keeps_saved_response_row(self):
        torch.set_num_threads(1)
        spec = GameSpec(ranks=3, suits=2, hand_size=1,
                        claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
        policy = NeuralPolicy(spec, hidden_sizes=(8, 8))
        opening = np.zeros((len(tuple(possible_starting_hands(spec))),
                            len(policy.rules.claims)), dtype=np.float32)
        opening[:, 0] = 1.0
        hid = (1 << 0) | (1 << 1)
        row = np.zeros((opening.shape[0], opening.shape[1] + 1), dtype=np.float32)
        row[:, 0] = 1.0
        responder = OverlayResponder(policy, opening, {hid: row})
        responder._fetch([hid])
        np.testing.assert_array_equal(responder._probs(hid), row)
        responder._probs.rows.pop(hid)
        np.testing.assert_array_equal(responder._probs(hid), row)


if __name__ == "__main__":
    unittest.main()
