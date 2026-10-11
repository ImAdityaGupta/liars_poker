import unittest

import torch

from scripts.run_cfr_plus_18_neural_o4_cpu import _validated_strategy_buffers
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec


def make_buffer() -> dict:
    return {
        "features": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        "targets": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "legal_masks": torch.tensor([[True, True], [True, True]]),
        "weights": torch.ones(2),
        "size": 2,
        "seen": 2,
        "capacity": 10,
    }


class O4StrategyBufferValidationTests(unittest.TestCase):
    def test_drops_only_rows_with_nonfinite_features(self) -> None:
        buffer = make_buffer()
        buffer["features"][1, 0] = float("nan")

        result = _validated_strategy_buffers([buffer])[0]

        self.assertEqual(result["size"], 1)
        self.assertEqual(result["features"].tolist(), [[0.0, 1.0]])
        self.assertEqual(result["seen"], 2)

    def test_rejects_nonfinite_targets(self) -> None:
        buffer = make_buffer()
        buffer["targets"][1, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "Invalid legal strategy target"):
            _validated_strategy_buffers([buffer])

    def test_masks_illegal_target_garbage_and_renormalizes(self) -> None:
        buffer = make_buffer()
        buffer["targets"][1] = torch.tensor([0.2, 0.2])
        buffer["legal_masks"][1] = torch.tensor([True, False])
        buffer["targets"][1, 1] = 2.5e34

        result = _validated_strategy_buffers([buffer])[0]

        self.assertEqual(result["targets"][1].tolist(), [1.0, 0.0])

    def test_trainer_rejects_nonfinite_features_before_replay_write(self) -> None:
        trainer = DeepCFRPlusTrainer(
            GameSpec(ranks=4, suits=4, hand_size=2,
                     claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
                     suit_symmetry=True),
            device="cpu", seed=7,
            regret_hidden_sizes=(16,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=8,
            regret_train_steps=1, strategy_train_steps=1,
            regret_buffer_capacity=32, strategy_buffer_capacity=32,
            traversal_backend="gpu_native", traversal_batch_size=2,
        )
        features = torch.zeros(1, trainer.encoder.base_input_dim)
        features[0, 0] = float("nan")
        targets = torch.ones(1, trainer.encoder.action_dim)
        masks = torch.ones_like(targets, dtype=torch.bool)

        with self.assertRaisesRegex(FloatingPointError, "Non-finite traversal features"):
            trainer._add_device_records(
                trainer.strategy_buffers[0], trainer.strategy_validation_buffers[0],
                features, targets, masks, torch.ones(1),
            )
        self.assertEqual(trainer.strategy_buffers[0].size, 0)

        features.zero_()
        targets.zero_()
        targets[0, 0] = 0.2
        targets[0, 1] = 2.5e34
        masks.zero_()
        masks[0, 0] = True
        trainer._add_device_records(
            trainer.strategy_buffers[0], trainer.strategy_validation_buffers[0],
            features, targets, masks, torch.ones(1),
        )
        stored = trainer.strategy_buffers[0].targets[0]
        self.assertEqual(float(stored[0]), 1.0)
        self.assertEqual(float(stored[1]), 0.0)


if __name__ == "__main__":
    unittest.main()
