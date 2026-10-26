import unittest

import torch

from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser


class QPrioritySelectionTest(unittest.TestCase):
    def test_q_guarantees_two_claims_and_preserves_uniform_coverage(self):
        traverser = GPUDeepCFRPlusTraverser.__new__(GPUDeepCFRPlusTraverser)
        traverser.device = torch.device("cpu")
        traverser.k = 10
        traverser.action_sample_schedule = (8,)
        traverser.action_sample_count = None
        traverser.action_sample_fraction = None
        traverser.action_min_sample_count = 1
        traverser.action_full_first = False
        traverser.action_priority_count = 1
        traverser.q_priority_count = 2
        traverser.action_risk_model = None
        traverser.action_value_model = object()
        traverser._learned_action_values = lambda *args: torch.tensor(
            [[0, 0, 0, 10, 9, 0, 0, 0, 0, 0, 0]], dtype=torch.float32,
        )
        traverser._sample_scores = lambda eligible, *args: torch.arange(
            eligible.shape[1], dtype=torch.float32,
        ).expand_as(eligible)
        legal = torch.ones((1, 11), dtype=torch.bool)
        regret = torch.zeros((1, 11))
        regret[0, 1] = 20
        parents, claims, inclusion, full_count, sampled_count = traverser._claim_edges(
            legal, regret, torch.zeros((1, 1)), 1,
            deal_idx=torch.zeros(1, dtype=torch.long),
            p1_counts=torch.zeros((1, 1)), p2_counts=torch.zeros((1, 1)),
        )
        self.assertEqual(sampled_count, 8)
        self.assertEqual(int(full_count), 10)
        self.assertTrue(torch.equal(parents, torch.zeros_like(parents)))
        probabilities = dict(zip(claims.tolist(), inclusion.tolist()))
        for claim in (0, 2, 3):
            self.assertEqual(probabilities[claim], 1.0)
        for claim in set(probabilities) - {0, 2, 3}:
            self.assertAlmostEqual(probabilities[claim], 5 / 7)


if __name__ == "__main__":
    unittest.main()
