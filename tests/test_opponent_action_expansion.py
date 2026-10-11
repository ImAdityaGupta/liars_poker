import unittest
import tempfile
from pathlib import Path

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer, DeviceRecentBuffer
from liars_poker.algo.action_risk import fixed_size_sample, policy_inclusion_probabilities
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import GameSpec


class OpponentActionExpansion(unittest.TestCase):
    def test_uniform_regret_reservoir_preserves_records_across_chunks(self) -> None:
        first_half_count = 0
        for seed in range(200):
            torch.manual_seed(seed)
            buffer = DeviceRecentBuffer(10, 1, 1, "cpu")
            buffer.uniform_reservoir = True
            records = torch.arange(20, dtype=torch.float32).unsqueeze(1)
            for start in (0, 10):
                batch = records[start:start + 10]
                buffer.add_many(batch, batch * 2, torch.ones_like(batch, dtype=torch.bool), batch[:, 0])
            self.assertEqual(buffer.size, 10)
            self.assertEqual(buffer.seen, 20)
            torch.testing.assert_close(buffer.targets[:10], buffer.features[:10] * 2)
            torch.testing.assert_close(buffer.weights[:10], buffer.features[:10, 0])
            first_half_count += int((buffer.features[:10, 0] < 10).sum())
        self.assertLess(abs(first_half_count - 1000), 100)

    def test_recursive_baseline_backup_is_unbiased(self) -> None:
        strategy = torch.tensor([0.2, 0.3, 0.5])
        actual_values = torch.tensor([0.9, -0.4, 0.7])
        actor_baselines = torch.tensor([-0.9, 0.8, -0.2])
        traverser_baselines = -actor_baselines
        expected_baseline = (strategy * traverser_baselines).sum()
        estimates = GPUDeepCFRPlusTraverser._opponent_sample_backup(
            actual_values, expected_baseline, traverser_baselines
        )
        torch.testing.assert_close(
            (strategy * estimates).sum(), (strategy * actual_values).sum()
        )
        torch.testing.assert_close(
            GPUDeepCFRPlusTraverser._opponent_sample_backup(
                actual_values, torch.zeros(()), torch.zeros_like(actual_values)
            ), actual_values
        )

    def test_top_one_plus_tail_with_q_baseline_is_unbiased(self) -> None:
        strategy = torch.tensor([0.6, 0.3, 0.1])
        actual = torch.tensor([0.4, -0.7, 0.8])
        baseline = torch.tensor([0.4, 0.2, -0.3])
        expected_baseline = torch.dot(strategy, baseline)
        tail_mass = strategy[1:].sum()
        estimates = []
        for tail_action in (1, 2):
            conditional_probability = strategy[tail_action] / tail_mass
            correction = (strategy[0] * (actual[0] - baseline[0])
                          + tail_mass * (actual[tail_action] - baseline[tail_action]))
            estimates.append((conditional_probability, expected_baseline + correction))
        estimate = sum(probability * value for probability, value in estimates)
        torch.testing.assert_close(estimate, torch.dot(strategy, actual))

        empty = torch.empty(0, dtype=torch.long)
        empty_values = torch.empty(0)
        result = GPUDeepCFRPlusTraverser._opponent_split_backup(
            actual[:1], empty, empty_values, empty_values,
            torch.tensor([actual[0], actual[2]]), torch.tensor([0, 0]),
            torch.tensor([strategy[0], tail_mass]),
            torch.tensor([baseline[0], baseline[2]]), expected_baseline.reshape(1),
        )
        tail_two_estimate = (expected_baseline + strategy[0] * (actual[0] - baseline[0])
                             + tail_mass * (actual[2] - baseline[2]))
        torch.testing.assert_close(result, tail_two_estimate.reshape(1))

    def test_sample_two_policy_marginals_and_q_estimator_unbiased(self) -> None:
        strategy = torch.tensor([[0.4, 0.35, 0.25, 0.0]], dtype=torch.float64)
        legal = torch.tensor([[True, True, True, True]])
        probabilities = policy_inclusion_probabilities(
            strategy, legal, torch.tensor([2]),
        )
        torch.testing.assert_close(
            probabilities, torch.tensor([[0.8, 0.7, 0.5, 0.0]], dtype=torch.float64),
        )
        torch.testing.assert_close(
            probabilities.sum(dim=1), torch.tensor([2.0], dtype=torch.float64),
        )

        draws = 30_000
        selected = fixed_size_sample(probabilities.expand(draws, -1))
        self.assertTrue((selected.sum(dim=1) == 2).all())
        empirical = selected.double().mean(dim=0)
        torch.testing.assert_close(empirical, probabilities[0], atol=0.012, rtol=0)

        actual = torch.tensor([0.7, -0.8, 0.4, 0.0], dtype=torch.float64)
        baseline = torch.tensor([0.7, 0.1, -0.2, 0.0], dtype=torch.float64)
        baseline_value = torch.dot(strategy[0], baseline)
        correction = (selected.double() * strategy / probabilities.clamp_min(1e-30)
                      * (actual - baseline)).sum(dim=1)
        estimate = baseline_value + correction
        torch.testing.assert_close(
            estimate.mean(), torch.dot(strategy[0], actual), atol=0.01, rtol=0,
        )

    def test_recursive_learned_baseline_runs_both_seats_and_branch_modes(self) -> None:
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        with tempfile.TemporaryDirectory() as folder:
            model = torch.nn.Sequential(
                torch.nn.Linear(26, 256), torch.nn.ReLU(),
                torch.nn.Linear(256, 256), torch.nn.ReLU(),
                torch.nn.Linear(256, 19),
            )
            path = Path(folder) / "baseline.pt"
            torch.save({"state_dict": model.state_dict(), "input_dim": 26,
                        "action_dim": 19}, path)
            for mode in ("sample_one", "top_one_plus_tail", "sample_two"):
                trainer = DeepCFRPlusTrainer(
                    spec, device="cuda" if torch.cuda.is_available() else "cpu", seed=11,
                    regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
                    regret_buffer_capacity=20_000, strategy_buffer_capacity=20_000,
                    batch_size=16, regret_train_steps=1, strategy_train_steps=1,
                    regret_target_mode="aggregate_then_clip",
                    regret_accumulation_mode="cumulative", regret_positive_weight=0.0,
                    traversal_backend="gpu_native", traversal_batch_size=4,
                    traverser_action_sample_count=4, traverser_action_priority_count=2,
                    traverser_action_baseline="learned", action_value_model_path=str(path),
                    opponent_action_value_baseline=True, opponent_action_mode=mode,
                )
                self.assertEqual(trainer.run_iteration(traversals_per_player=4)["iteration"], 1)
                checkpoint = Path(folder) / f"checkpoint_{mode}.pt"
                trainer.save_checkpoint(checkpoint)
                restored = DeepCFRPlusTrainer.load_checkpoint(checkpoint, device="cpu")
                self.assertTrue(restored.opponent_action_value_baseline)
                self.assertEqual(restored.opponent_action_mode, mode)

    def test_frozen_learned_baseline_runs_one_iteration(self) -> None:
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        with tempfile.TemporaryDirectory() as folder:
            model = torch.nn.Sequential(
                torch.nn.Linear(26, 256), torch.nn.ReLU(),
                torch.nn.Linear(256, 256), torch.nn.ReLU(),
                torch.nn.Linear(256, 19),
            )
            path = Path(folder) / "baseline.pt"
            torch.save({"state_dict": model.state_dict(), "input_dim": 26,
                        "action_dim": 19}, path)
            trainer = DeepCFRPlusTrainer(
                spec, device="cpu", seed=11,
                regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
                regret_buffer_capacity=20_000, strategy_buffer_capacity=20_000,
                batch_size=16, regret_train_steps=1, strategy_train_steps=1,
                regret_target_mode="aggregate_then_clip",
                regret_accumulation_mode="cumulative", regret_positive_weight=0.0,
                traversal_backend="gpu_native", traversal_batch_size=4,
                traverser_action_sample_count=4, traverser_action_priority_count=2,
                traverser_action_baseline="learned", action_value_model_path=str(path),
            )
            self.assertEqual(trainer.run_iteration(traversals_per_player=4)["iteration"], 1)

    def test_both_training_arms_run_on_cpu(self) -> None:
        spec = GameSpec(
            ranks=4, suits=4, hand_size=2,
            claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
            suit_symmetry=True,
        )
        for cap in (None, 4):
            with self.subTest(cap=cap):
                trainer = DeepCFRPlusTrainer(
                    spec, device="cpu", seed=11,
                    regret_hidden_sizes=(32,), strategy_hidden_sizes=(16,),
                    regret_buffer_capacity=20_000, strategy_buffer_capacity=20_000,
                    batch_size=16, regret_train_steps=1, strategy_train_steps=1,
                    regret_target_mode="aggregate_then_clip",
                    regret_accumulation_mode="cumulative",
                    regret_positive_weight=0.0,
                    traversal_backend="gpu_native", traversal_batch_size=4,
                    traverser_action_sample_count=cap,
                    traverser_action_priority_count=0 if cap is None else 2,
                    opponent_action_mode="top_one_plus_tail",
                )
                result = trainer.run_iteration(traversals_per_player=4)
                self.assertEqual(result["iteration"], 1)
                self.assertGreater(sum(result["new_regret_records"]), 0)

    def test_two_actions_integrate_exactly(self) -> None:
        strategy = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
        parents, columns, weights = GPUDeepCFRPlusTraverser._top_one_plus_tail(strategy)
        values = torch.tensor([[0.4, -0.6], [-0.2, 0.9]])
        estimate = torch.zeros(2)
        estimate.index_add_(0, parents, weights * values[parents, columns])
        torch.testing.assert_close(estimate, (strategy * values).sum(dim=1))
        torch.testing.assert_close(torch.zeros(2).index_add_(0, parents, weights), torch.ones(2))

    def test_sampled_tail_is_unbiased(self) -> None:
        torch.manual_seed(19)
        strategy = torch.tensor([[0.6, 0.3, 0.1]]).expand(10_000, -1)
        values = torch.tensor([0.2, -0.8, 0.9])
        parents, columns, weights = GPUDeepCFRPlusTraverser._top_one_plus_tail(strategy)
        estimate = torch.zeros(len(strategy))
        estimate.index_add_(0, parents, weights * values[columns])
        expected = float((strategy[0] * values).sum())
        self.assertAlmostEqual(float(estimate.mean()), expected, delta=0.01)
        self.assertTrue((columns[:len(strategy)] == 0).all())
        self.assertTrue((columns[len(strategy):] != 0).all())


if __name__ == "__main__":
    unittest.main()
