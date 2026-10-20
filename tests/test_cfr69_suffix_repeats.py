import unittest
from pathlib import Path
import json

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import GameSpec
from scripts.queue_cfr69_allocation_screen import child_command


class SuffixRepeatSmokeTest(unittest.TestCase):
    def test_fork_recipe_passes_suffix_option(self):
        recipes = json.loads(
            Path("scripts/cfr69_suffix_repeat_fork_arms.json").read_text()
        )
        command = child_command(
            Path("artifacts/test_suffix_fork"), "S8X2", 46464,
            65, 8_000_000, recipes=recipes, snapshot_iterations=128,
        )
        self.assertEqual(command[command.index("--suffix-repeats") + 1], "2")
        self.assertEqual(command[command.index("--fork-from") + 1],
                         recipes["S8X2"]["fork_from"])

    def test_identical_terminal_suffixes_preserve_regret_target(self):
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=19,
            regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=16,
            regret_train_steps=1, strategy_train_steps=1,
            regret_buffer_capacity=2000, strategy_buffer_capacity=2000,
            validation_fraction=0.0,
            regret_target_mode="aggregate_then_clip",
            regret_accumulation_mode="cumulative",
            traversal_backend="gpu_native", traversal_batch_size=1,
            traverser_action_sample_schedule=(8,),
            traverser_action_baseline="call",
        )
        traverser = GPUDeepCFRPlusTraverser(trainer)
        original_strategy = traverser._regrets_and_strategy

        def opponent_calls(actor, features, legal_mask):
            regrets, strategy = original_strategy(actor, features, legal_mask)
            if actor == 1:
                strategy = torch.zeros_like(strategy)
                strategy[:, 0] = 1.0
            return regrets, strategy

        traverser._regrets_and_strategy = opponent_calls
        targets = []
        edge_counts = []
        for repeats in (1, 2):
            trainer.regret_buffers[0].clear()
            trainer.rng.seed(311)
            torch.manual_seed(311)
            result = traverser.run_traversals(0, 1, suffix_repeats=repeats)
            self.assertEqual(result["regret_records"], 1)
            edge_counts.append(result["sampled_claim_edges"])
            targets.append(trainer.regret_buffers[0].targets[0].clone())
        self.assertEqual(edge_counts[1], 2 * edge_counts[0])
        torch.testing.assert_close(targets[0], targets[1])

    def test_repeated_suffixes_keep_regret_rows_finite(self):
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=23,
            regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=16,
            regret_train_steps=1, strategy_train_steps=1,
            regret_buffer_capacity=200_000, strategy_buffer_capacity=200_000,
            regret_target_mode="aggregate_then_clip",
            regret_accumulation_mode="cumulative",
            traversal_backend="gpu_native", traversal_batch_size=2,
            traverser_action_sample_schedule=(8, 8),
            traverser_action_baseline="call",
        )
        traverser = GPUDeepCFRPlusTraverser(trainer)
        result = traverser.run_traversals(0, 2, suffix_repeats=2)
        self.assertGreater(result["sampled_claim_edges"], 0)
        self.assertGreater(result["regret_records"], 0)
        self.assertTrue(torch.isfinite(trainer.regret_buffers[0].targets[:trainer.regret_buffers[0].size]).all())
        with self.assertRaisesRegex(ValueError, "suffix_repeats"):
            traverser.run_traversals(0, 1, suffix_repeats=3)


if __name__ == "__main__":
    unittest.main()
