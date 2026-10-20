import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from liars_poker.core import GameSpec
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import load_policy
from scripts.evaluate_cfr_plus_69_depth1_call_queue import game_inputs as existing_game_inputs
from scripts.run_cfr_plus_69_depth1_value_pilot import score_game
from scripts.run_cfr69_average_weight_study import (
    cosine_lr,
    fit,
    game_inputs,
    interval,
    minibatch_loss,
    prepare,
    sample_indices,
    score_call_game,
)


class AverageWeightStudyTests(unittest.TestCase):
    def test_independent_cosine_schedule_reaches_both_endpoints(self) -> None:
        for steps in (1000, 2000, 5000):
            self.assertAlmostEqual(cosine_lr(1, steps, 3e-4, 1e-5), 3e-4)
            self.assertAlmostEqual(cosine_lr(steps, steps, 3e-4, 1e-5), 1e-5)
            self.assertGreater(cosine_lr(steps // 2, steps, 3e-4, 1e-5), 1e-5)

    def test_proportional_sampler_matches_weighted_objective(self) -> None:
        weights = torch.tensor([1.0, 3.0, 6.0], dtype=torch.float64)
        cumulative = weights.cumsum(0)
        torch.manual_seed(17)
        indices = sample_indices(weights, 50_000, "P", cumulative)
        frequencies = torch.bincount(indices, minlength=3) / len(indices)
        self.assertTrue(torch.allclose(frequencies.double(), weights / weights.sum(), atol=0.005))
        values = torch.tensor([0.1, 0.4, 0.9])
        expected = (values * weights.float()).sum() / weights.sum()
        self.assertAlmostEqual(values[indices].mean().item(), expected.item(), delta=0.005)
        parameter = torch.tensor(0.25, requires_grad=True)
        full_loss = ((parameter - values).square() * weights.float()).sum() / weights.sum()
        full_gradient = torch.autograd.grad(full_loss, parameter)[0]
        sampled_loss = (parameter - values[indices]).square().mean()
        sampled_gradient = torch.autograd.grad(sampled_loss, parameter)[0]
        self.assertAlmostEqual(sampled_gradient.item(), full_gradient.item(), delta=0.01)

    def test_current_loss_and_global_normalizer_have_expected_targets(self) -> None:
        errors = torch.tensor([0.1, 0.9])
        weights = torch.tensor([1.0, 9.0])
        self.assertAlmostEqual(minibatch_loss(errors, weights, "W").item(), 0.82, places=5)
        self.assertAlmostEqual(minibatch_loss(errors, weights, "G", 5.0).item(), 0.82, places=5)
        self.assertAlmostEqual(minibatch_loss(errors, weights, "U").item(), 0.5, places=5)

    def test_frozen_checkpoint_fits_all_arms_and_saves_matched_steps(self) -> None:
        spec = GameSpec(ranks=6, suits=4, hand_size=4,
                        claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
                        suit_symmetry=True)
        policy = NeuralPolicy(spec, hidden_sizes=(16,), device="cpu")
        networks = (policy.model_p1, policy.model_p2)
        optimizers = [torch.optim.Adam(network.parameters(), lr=1e-3) for network in networks]
        rows = 8
        features = torch.zeros(rows, policy.encoder.base_input_dim)
        features[:, 0] = 4
        features[1::2, policy.encoder.spec.ranks] = 1
        action_count = policy.encoder.action_dim
        targets = torch.zeros(rows, action_count)
        targets[:4, 1] = 1
        targets[4:, 2] = 1
        buffers = [{"kind": "device_recent", "capacity": rows,
                    "input_dim": features.shape[1], "action_dim": action_count,
                    "features": features, "targets": targets,
                    "legal_masks": torch.ones_like(targets, dtype=torch.bool),
                    "weights": torch.tensor([1.0, 3.0] * 4),
                    "size": rows, "seen": rows, "cursor": 0} for _ in range(2)]
        state = {"spec": json.loads(spec.to_json()), "iteration": 30_000,
                 "config": {"strategy_hidden_sizes": (16,), "use_strategy_network": True},
                 "strategy_nets": [network.state_dict() for network in networks],
                 "strategy_optimizers": [optimizer.state_dict() for optimizer in optimizers],
                 "strategy_buffers": buffers}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pt"
            output = Path(directory) / "study"
            torch.save(state, source)
            prepare(source, output)
            with patch("scripts.run_cfr69_average_weight_study.MILESTONES", (1, 2)):
                fit(output, "cpu", 2, 4, ("W", "P", "U"), 1)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["iteration"], 30_000)
            self.assertEqual(manifest["reservoirs"][0]["depth"]["1"]["rows"], 4)
            for arm in ("W", "P", "U"):
                snapshot = output / "fits" / arm / "00002_policy"
                loaded, loaded_spec = load_policy(snapshot)
                self.assertEqual(loaded_spec, spec)
                earlier, _ = load_policy(output / "fits" / arm / "00001_policy")
                for player in (1, 2):
                    final_model = getattr(loaded, f"model_p{player}")
                    early_model = getattr(earlier, f"model_p{player}")
                    self.assertTrue(any(not torch.equal(final_model.state_dict()[key], early_model.state_dict()[key])
                                        for key in final_model.state_dict()))
                self.assertTrue((output / "fits" / arm / "READY.json").exists())

    def test_interval_uses_complete_game_scores(self) -> None:
        import numpy as np

        values = np.array([[0.1, 0.9], [0.9, 0.1], [0.3, 0.7]])
        estimate = interval(values)
        self.assertAlmostEqual(estimate["mean"], 0.0)
        self.assertAlmostEqual(estimate["low"], 0.0)
        self.assertAlmostEqual(estimate["high"], 0.0)

    def test_call_scoring_matches_existing_evaluator(self) -> None:
        import numpy as np

        spec = GameSpec(ranks=4, suits=4, hand_size=2,
                        claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"), suit_symmetry=True)
        policy = NeuralPolicy(spec, hidden_sizes=(16,), device="cpu")
        solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=1000, max_batch_histories=32)
        probabilities = solver.hand_weights / solver.hand_weights.sum()
        hands, uniforms = game_inputs(417, 0, probabilities, solver.k)
        old_hands, old_uniforms = existing_game_inputs(417, 0, probabilities, solver.k)
        np.testing.assert_array_equal(hands, old_hands)
        np.testing.assert_array_equal(uniforms, old_uniforms)
        for seat in (0, 1):
            actual = score_call_game(solver, int(hands[seat]), seat, uniforms[seat])
            expected = score_game(solver, None, "call", int(hands[seat]), seat, uniforms[seat])
            self.assertAlmostEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
