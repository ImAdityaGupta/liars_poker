import unittest

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter, ActionValueReplay
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec


class ActionValueBaselineOnlineTests(unittest.TestCase):
    def test_full_expansion_uses_q_only_at_opponent_nodes(self) -> None:
        from tempfile import TemporaryDirectory
        from pathlib import Path

        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        fitter = ActionValueFitter(26, 19, device="cpu")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "q.pt"
            fitter.save_inference(path)
            trainer = DeepCFRPlusTrainer(
                spec, device="cpu", seed=17,
                regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
                learning_rate=1e-3, batch_size=16,
                regret_train_steps=1, strategy_train_steps=1,
                regret_buffer_capacity=20_000, strategy_buffer_capacity=20_000,
                regret_target_mode="aggregate_then_clip",
                regret_accumulation_mode="cumulative", regret_positive_weight=0.0,
                traversal_backend="gpu_native", traversal_batch_size=4,
            )
            trainer.traverser_action_baseline = "none"
            trainer.opponent_action_value_baseline = True
            trainer.action_value_model_path = str(path)
            trainer._action_value_records = []
            result = trainer.run_iteration(traversals_per_player=4)
            self.assertIsNotNone(trainer._gpu_traverser.action_value_model)
            self.assertIsNone(trainer._gpu_traverser.action_sample_schedule)
            self.assertEqual(trainer._gpu_traverser.action_baseline, "none")
            self.assertEqual(result["action_sampling"]["claim_edge_fraction"], 1.0)

    def test_traversal_collects_selected_action_returns(self) -> None:
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        trainer = DeepCFRPlusTrainer(
            spec, device="cpu", seed=17,
            regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
            learning_rate=1e-3, batch_size=16,
            regret_train_steps=1, strategy_train_steps=1,
            regret_buffer_capacity=20_000, strategy_buffer_capacity=20_000,
            regret_target_mode="aggregate_then_clip",
            regret_accumulation_mode="cumulative", regret_positive_weight=0.0,
            traversal_backend="gpu_native", traversal_batch_size=4,
            traverser_action_sample_schedule=(18, 4),
            traverser_action_priority_count=2,
        )
        trainer._action_value_records = []
        trainer.action_value_record_limit_per_layer = 8
        trainer.run_iteration(traversals_per_player=4)
        self.assertTrue(trainer._action_value_records)
        replay = ActionValueReplay(26, capacity=1000, validation_capacity=100)
        replay.add(trainer._action_value_records, validation=False)
        self.assertGreater(replay.train_size, 0)
        self.assertEqual(replay.train_inputs.shape[1], 26)
        self.assertTrue(torch.isfinite(replay.train_values[:replay.train_size]).all())

    def test_replay_and_fitter_round_trip(self) -> None:
        replay = ActionValueReplay(5, capacity=600, validation_capacity=300)
        records = [(torch.rand(512, 5), torch.zeros(512, dtype=torch.long),
                    torch.ones(512))]
        replay.add(records, validation=False)
        replay.add(records, validation=True)
        restored = ActionValueReplay.from_state_dict(replay.state_dict())
        self.assertEqual(restored.train_size, 512)
        self.assertEqual(restored.validation_size, 300)
        fitter = ActionValueFitter(5, 3, device="cpu")
        result = fitter.fit(restored, steps=20, batch_size=32)
        self.assertIn("validation_mse", result)
        second = ActionValueFitter(5, 3, device="cpu")
        second.load_state_dict(fitter.state_dict())
        self.assertEqual(second.ready, fitter.ready)

    def test_wide_fitter_inference_round_trip(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        fitter = ActionValueFitter(40, 31, device="cpu", hidden_size=512)
        inputs = torch.rand(2, 40)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "q.pt"
            fitter.save_inference(path)
            payload = torch.load(path, weights_only=True)
        self.assertEqual(payload["hidden_size"], 512)
        self.assertEqual(fitter.model(inputs).shape, (2, 31))
        self.assertEqual(fitter.state_dict()["hidden_size"], 512)
        with self.assertRaisesRegex(ValueError, "hidden size"):
            ActionValueFitter(40, 31, device="cpu").load_state_dict(fitter.state_dict())


if __name__ == "__main__":
    unittest.main()
