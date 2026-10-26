import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from liars_poker.training import average_policy_refit, cfr_plus_30, cfr_plus_69
from liars_poker.training import cfr_plus_edge_budget
from scripts import cfr_plus_69_edge_budget, run_cfr_plus_18_neural_o4_cpu
from scripts import run_cfr_plus_30_5090, run_cfr_plus_69_sparse_adaptive


class RecipeExtractionTests(unittest.TestCase):
    def test_historical_imports_resolve_to_library_implementations(self) -> None:
        self.assertIs(run_cfr_plus_18_neural_o4_cpu.freeze_input,
                      average_policy_refit.freeze_input)
        self.assertIs(run_cfr_plus_18_neural_o4_cpu.fit_one,
                      average_policy_refit.fit_one)
        self.assertIs(run_cfr_plus_30_5090.make_trainer, cfr_plus_30.make_trainer)
        self.assertIs(run_cfr_plus_69_sparse_adaptive.make_trainer, cfr_plus_69.make_trainer)
        self.assertIs(cfr_plus_69_edge_budget.allocated_roots,
                      cfr_plus_edge_budget.allocated_roots)

    def test_69_factory_preserves_target_and_action_settings(self) -> None:
        buffers = [SimpleNamespace(require_no_overwrite=False) for _ in range(2)]
        fake_trainer = SimpleNamespace(regret_buffers=buffers)
        config = {
            "seed": 17, "regret_batch_size": 4096, "regret_train_steps": 120,
            "strategy_train_steps": 30, "regret_buffer_capacity": 8_000_000,
            "strategy_buffer_capacity": 8_000_000, "traversal_batch_size": 512,
            "action_schedule": [8, 8], "q_record_limit_per_layer": 128,
            "call_averaging": False, "regret_record_weighting": "unit",
        }
        with patch.object(cfr_plus_69, "DeepCFRPlusTrainer", return_value=fake_trainer) as factory:
            self.assertIs(cfr_plus_69.make_trainer(config), fake_trainer)
        self.assertEqual(factory.call_args.args[0], cfr_plus_69.SPEC)
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["traverser_action_sample_schedule"], (8, 8))
        self.assertEqual(kwargs["regret_record_weighting"], "unit")
        self.assertEqual(kwargs["regret_train_steps"], 120)
        self.assertEqual(kwargs["regret_accumulation_mode"], "cumulative")
        self.assertEqual(kwargs["regret_target_mode"], "aggregate_then_clip")
        self.assertTrue(all(buffer.require_no_overwrite for buffer in buffers))
        self.assertEqual(fake_trainer.action_value_record_limit_per_layer, 128)

    def test_30_factory_preserves_average_replay_device(self) -> None:
        buffers = [SimpleNamespace(require_no_overwrite=False) for _ in range(2)]
        fake_trainer = SimpleNamespace(regret_buffers=buffers)
        config = {
            "seed": 17, "regret_batch_size": 4096, "regret_train_steps": 24,
            "strategy_train_steps": 6, "regret_buffer_capacity": 8_000_000,
            "strategy_buffer_capacity": 8_000_000, "traversal_batch_size": 512,
        }
        with patch.object(cfr_plus_30, "DeepCFRPlusTrainer", return_value=fake_trainer) as factory:
            self.assertIs(cfr_plus_30.make_trainer(config), fake_trainer)
        self.assertEqual(factory.call_args.args[0], cfr_plus_30.SPEC)
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["strategy_replay_device"], "cpu")
        self.assertEqual(kwargs["regret_train_steps"], 24)
        self.assertTrue(all(buffer.require_no_overwrite for buffer in buffers))

    def test_frozen_average_input_retains_checkpoint_fields(self) -> None:
        fake_trainer = SimpleNamespace(
            spec=cfr_plus_30.SPEC, strategy_hidden_sizes=(16, 16), iteration=7,
            strategy_nets=[torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)],
            strategy_optimizers=[torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
                                 for _ in range(2)],
            strategy_buffers=[SimpleNamespace(state_dict=lambda: {"size": 1}) for _ in range(2)],
            encoder=SimpleNamespace(claim_probability_features=False),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "FIT_INPUT.pt"
            average_policy_refit.freeze_input(
                fake_trainer, path,
                {"measured_training_s": 120, "cumulative_sampled_claim_edges": 456},
            )
            saved = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(saved["iteration"], 7)
        self.assertEqual(saved["measured_training_min"], 2.0)
        self.assertEqual(saved["cumulative_sampled_claim_edges"], 456)
        self.assertEqual(len(saved["strategy_buffers"]), 2)


if __name__ == "__main__":
    unittest.main()
