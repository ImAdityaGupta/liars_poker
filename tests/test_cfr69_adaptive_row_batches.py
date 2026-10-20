import unittest

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import GameSpec
from scripts.benchmark_cfr69_adaptive_row_batches import next_batch_size, q_limit_for_batch


class AdaptiveRowBatchTests(unittest.TestCase):
    def test_grows_at_most_twofold(self):
        self.assertEqual(next_batch_size(32, 10000, 100000, 256), 64)

    def test_shrinks_after_large_frontier(self):
        self.assertEqual(next_batch_size(32, 200000, 100000, 256), 12)

    def test_obeys_maximum(self):
        self.assertEqual(next_batch_size(128, 10000, 100000, 192), 192)

    def test_q_budget_roughly_tracks_roots(self):
        self.assertEqual(q_limit_for_batch(820, 32, 128, 128), 3280)
        self.assertEqual(q_limit_for_batch(820, 32, 256, 128), 3280)

    def test_frontier_counters_match_profile(self):
        spec = GameSpec(ranks=3, suits=2, hand_size=1,
                        claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=17,
            regret_hidden_sizes=(16,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=8,
            regret_train_steps=1, strategy_train_steps=1,
            regret_buffer_capacity=1000, strategy_buffer_capacity=1000,
            traversal_backend="gpu_native", traversal_batch_size=4,
            validation_fraction=0,
        )
        result = GPUDeepCFRPlusTraverser(trainer).run_traversals(
            0, 4, profile=True, commit_records=False,
        )
        self.assertEqual(result["peak_frontier_rows"], result["peak_rows"])
        self.assertEqual(result["total_frontier_rows"], sum(
            depth["active_rows_in"] for depth in result["depth_profile"]
        ))


if __name__ == "__main__":
    unittest.main()
