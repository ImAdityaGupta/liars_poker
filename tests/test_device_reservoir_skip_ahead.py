"""Device-reservoir sampling and resume checks."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from liars_poker.algo.deep_cfr import DeviceReservoirBuffer
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec


def add_rows(buffer, start, stop):
    values = torch.arange(start, stop, dtype=torch.float32)
    features = values[:, None]
    targets = (values + 0.25)[:, None]
    masks = (values.to(torch.int64) % 2 == 0)[:, None]
    weights = values + 0.5
    buffer.add_many(features, targets, masks, weights)


class SkipAheadBufferTests(unittest.TestCase):
    def test_cpu_default_and_explicit_legacy_sampler(self):
        self.assertEqual(DeviceReservoirBuffer(4, 1, 1, "cpu").sampler, "skip_ahead")
        self.assertEqual(
            DeviceReservoirBuffer(4, 1, 1, "cpu", sampler="current").sampler,
            "current",
        )

    def test_rows_and_weights_stay_aligned(self):
        buffer = DeviceReservoirBuffer(10, 1, 1, "cpu", sampler="skip_ahead", sampler_seed=9)
        add_rows(buffer, 0, 25)
        self.assertEqual(buffer.size, 10)
        self.assertEqual(buffer.seen, 25)
        values = buffer.features[:buffer.size, 0]
        self.assertTrue(torch.equal(buffer.targets[:buffer.size, 0], values + 0.25))
        self.assertTrue(torch.equal(buffer.weights[:buffer.size], values + 0.5))
        self.assertTrue(torch.equal(
            buffer.legal_masks[:buffer.size, 0], values.to(torch.int64) % 2 == 0
        ))

    def test_resume_preserves_future_replacements(self):
        original = DeviceReservoirBuffer(20, 1, 1, "cpu", sampler="skip_ahead", sampler_seed=21)
        add_rows(original, 0, 60)
        resumed = DeviceReservoirBuffer.from_state_dict(original.state_dict(), device="cpu")
        add_rows(original, 60, 260)
        add_rows(resumed, 60, 260)
        for field in ("features", "targets", "legal_masks", "weights"):
            self.assertTrue(torch.equal(getattr(original, field), getattr(resumed, field)))
        self.assertEqual(original.sampler_rng.getstate(), resumed.sampler_rng.getstate())
        self.assertEqual(original.seen, resumed.seen)

    def test_full_buffer_inclusion(self):
        repetitions = 5_000
        counts = np.zeros(20, dtype=np.int64)
        for seed in range(repetitions):
            buffer = DeviceReservoirBuffer(4, 1, 1, "cpu", sampler="skip_ahead", sampler_seed=seed)
            add_rows(buffer, 0, 20)
            counts[buffer.features[:, 0].to(torch.int64).numpy()] += 1
        expected = repetitions / 5
        chi_square = np.square(counts - expected).sum() / expected
        self.assertLess(chi_square, 45)

    def test_trainer_checkpoint_restores_sampler(self):
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=11,
            regret_hidden_sizes=(16, 16), strategy_hidden_sizes=(16, 16),
            regret_buffer_capacity=20, strategy_buffer_capacity=20,
            device_replay=True, strategy_replay_device="cpu",
            validation_fraction=0.0,
        )
        self.assertEqual(trainer.strategy_reservoir_sampler, "skip_ahead")
        buffer = trainer.strategy_buffers[0]
        feature_count = buffer.input_dim
        action_count = buffer.action_dim
        for start in (0, 50):
            values = torch.arange(start, start + 50, dtype=torch.float32)
            buffer.add_many(
                values[:, None].expand(-1, feature_count).clone(),
                values[:, None].expand(-1, action_count).clone(),
                torch.ones((50, action_count), dtype=torch.bool),
                values + 0.5,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            trainer.save_checkpoint(path)
            restored = DeepCFRPlusTrainer.load_checkpoint(path, device="cpu")
            self.assertEqual(restored.strategy_reservoir_sampler, "skip_ahead")
            self.assertEqual(buffer.sampler_rng.getstate(), restored.strategy_buffers[0].sampler_rng.getstate())
            self.assertTrue(torch.equal(buffer.features, restored.strategy_buffers[0].features))

            legacy_state = trainer.checkpoint_dict()
            legacy_state["config"].pop("strategy_reservoir_sampler")
            for saved_buffer in legacy_state["strategy_buffers"]:
                saved_buffer.pop("sampler")
                saved_buffer.pop("sampler_rng_state")
            torch.save(legacy_state, path)
            legacy = DeepCFRPlusTrainer.load_checkpoint(path, device="cpu")
            self.assertEqual(legacy.strategy_reservoir_sampler, "current")
            self.assertTrue(all(item.sampler == "current" for item in legacy.strategy_buffers))


if __name__ == "__main__":
    unittest.main()
