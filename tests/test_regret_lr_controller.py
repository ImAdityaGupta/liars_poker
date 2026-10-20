from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.regret_lr_controller import AdaptiveRegretLRController
from liars_poker.core import GameSpec


class AdaptiveRegretLRTests(unittest.TestCase):
    def test_per_player_updates_and_state_restore(self) -> None:
        controller = AdaptiveRegretLRController((1e-3, 5e-4))
        controller.observe([
            {"n": 1.0, "m": 1.2, "e": 0.6, "r": 1.2},
            {"n": 1.0, "m": 0.5, "e": 0.7, "r": 0.5},
        ])
        self.assertAlmostEqual(controller.learning_rates[0], 9e-4)
        self.assertAlmostEqual(controller.learning_rates[1], 5.25e-4)
        restored = AdaptiveRegretLRController.from_state_dict(controller.state_dict())
        self.assertEqual(restored.state_dict(), controller.state_dict())
        restored.observe([
            {"n": 1.0, "m": 0.8, "e": 1.1, "r": 0.8},
            {"n": 1.0, "m": 0.8, "e": 0.5, "r": 0.8},
        ])
        self.assertAlmostEqual(restored.learning_rates[0], 8.1e-4)

    def test_visited_fit_metrics_survive_checkpoint(self) -> None:
        torch.set_num_threads(1)
        spec = GameSpec(ranks=3, suits=2, hand_size=1,
                        claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=17,
            regret_hidden_sizes=(16,), strategy_hidden_sizes=(16,),
            regret_buffer_capacity=10_000, strategy_buffer_capacity=1_000,
            learning_rate=1e-3, batch_size=8,
            regret_train_steps=1, strategy_train_steps=1,
            regret_target_mode="aggregate_then_clip",
            regret_accumulation_mode="cumulative", regret_positive_weight=0.0,
            track_regret_fit_metrics=True,
            traversal_backend="gpu_native", traversal_batch_size=4,
            device_replay=True, strategy_replay_device="cpu",
            strategy_reservoir_sampler="current", validation_fraction=0,
        )
        first = trainer.run_iteration(traversals_per_player=4)
        for metrics in first["regret_fit_metrics"]:
            self.assertIsNotNone(metrics)
            self.assertGreater(metrics["visits"], 0)
            self.assertTrue(all(math.isfinite(metrics[key]) for key in ("n", "m", "e")))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            trainer.save_checkpoint(path)
            restored = DeepCFRPlusTrainer.load_checkpoint(path, device="cpu")
        self.assertTrue(restored.track_regret_fit_metrics)
        second = restored.run_iteration(traversals_per_player=4)
        self.assertEqual(second["iteration"], 2)
        self.assertTrue(all(metrics is not None for metrics in second["regret_fit_metrics"]))


if __name__ == "__main__":
    unittest.main()
