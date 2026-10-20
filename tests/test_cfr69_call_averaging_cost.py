import unittest
import json
from pathlib import Path

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import GameSpec
from scripts.benchmark_cfr69_call_averaging import MeasuredCallTraverser
from scripts.queue_cfr69_allocation_screen import child_command


class CallAveragingCostTests(unittest.TestCase):
    def test_call2_recipe_passes_production_options(self):
        recipes = json.loads(Path("scripts/cfr69_suffix_repeat_early_24m_arms.json").read_text())
        command = child_command(
            Path("artifacts/test_call2"), "S8X2_K24_CALL2", 42304,
            65, 24_000_000, recipes=recipes, snapshot_iterations=64,
        )
        self.assertEqual(command[command.index("--call-averaging-opportunities") + 1], "2")
        self.assertEqual(command[command.index("--call-averaging-cache-size") + 1], "2048")
        self.assertEqual(command[command.index("--call-averaging-row-cap") + 1], "65536")

    def test_production_two_opportunity_cache_preserves_values(self):
        spec = GameSpec(
            ranks=3, suits=2, hand_size=1,
            claim_kinds=("RankHigh", "Pair"), suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=19,
            regret_hidden_sizes=(16,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=8,
            regret_train_steps=1, strategy_train_steps=0,
            regret_buffer_capacity=1000, strategy_buffer_capacity=1000,
            traversal_backend="gpu_native", traversal_batch_size=4,
            use_strategy_network=False, call_averaging=True,
            call_averaging_opportunities=2, call_averaging_row_cap=64,
            call_averaging_cache_size=32, validation_fraction=0,
        )
        for player in (0, 1):
            values = []
            for cache_size in (0, 32):
                trainer.call_averaging_cache_size = cache_size
                traverser = GPUDeepCFRPlusTraverser(trainer)
                torch.manual_seed(20261019 + player)
                result = traverser.run_traversals(
                    player, 4, profile=True, commit_records=False,
                )
                values.append(result["root_values"])
                self.assertEqual(traverser.call_averaging_max_depth, 4 - player)
                traverser.clear_call_averaging_cache()
                self.assertFalse(traverser.call_averaging_cache)
            torch.testing.assert_close(values[0], values[1], atol=1e-6, rtol=1e-6)

    def test_shallow_cache_preserves_depth_limited_call_values(self):
        spec = GameSpec(
            ranks=3, suits=2, hand_size=1,
            claim_kinds=("RankHigh", "Pair"), suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=17,
            regret_hidden_sizes=(16,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=8,
            regret_train_steps=1, strategy_train_steps=0,
            regret_buffer_capacity=1000, strategy_buffer_capacity=1000,
            traversal_backend="gpu_native", traversal_batch_size=4,
            use_strategy_network=False, call_averaging=True,
            validation_fraction=0,
        )
        for player in (0, 1):
            for opportunity_count in (1, 2, 3):
                trainer.call_averaging_max_depth = 2 * opportunity_count - player
                values = []
                for cache_size in (0, 32):
                    traverser = MeasuredCallTraverser(
                        trainer, inference_row_cap=64,
                        shallow_cache_size=cache_size,
                    )
                    torch.manual_seed(20261019 + player)
                    result = traverser.run_traversals(
                        player, 4, profile=True, commit_records=False,
                    )
                    self.assertTrue(torch.isfinite(result["root_values"]).all())
                    values.append(result["root_values"])
                torch.testing.assert_close(values[0], values[1], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
