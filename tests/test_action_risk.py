import unittest

import torch

from liars_poker.algo.action_risk import (
    ActionRiskFitter, decision_aware_optional_counts, decision_aware_risk,
    fixed_size_sample, risk_inclusion_probabilities,
)
from liars_poker.algo.action_value_baseline import ActionValueReplay


class ActionRiskTests(unittest.TestCase):
    def test_decision_aware_selector_preserves_floor_and_budget(self) -> None:
        eligible = torch.tensor([[True, True, True, True]])
        risk = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        values = torch.tensor([[0.5, 0.4, -0.8, -0.9]])
        adjusted = decision_aware_risk(risk, values, eligible)
        probabilities = risk_inclusion_probabilities(adjusted, eligible, torch.tensor([2]))
        self.assertGreater(probabilities[0, 1], probabilities[0, 3])
        self.assertTrue(torch.all(probabilities >= 0.25))
        self.assertAlmostEqual(float(probabilities.sum()), 2.0)

    def test_frontier_weighting_preserves_uniform_floor_and_fixed_budget(self) -> None:
        eligible = torch.tensor([[True, True, True, True, False]])
        risk = torch.tensor([[1.0, 1.0, 1.0, 1.0, 10.0]])
        values = torch.tensor([[0.5, 0.4, -0.8, -0.9, 5.0]])
        call = torch.tensor([0.6])
        adjusted = decision_aware_risk(risk, values, eligible, call)
        probabilities = risk_inclusion_probabilities(
            adjusted, eligible, torch.tensor([2]),
        )
        self.assertGreater(probabilities[0, 0], probabilities[0, 3])
        self.assertTrue(torch.all(probabilities[0, :4] >= 0.25))
        self.assertEqual(float(probabilities[0, 4]), 0.0)
        self.assertAlmostEqual(float(probabilities.sum()), 2.0)

    def test_confidence_gate_reduces_only_later_clear_cases(self) -> None:
        eligible = torch.ones((2, 3), dtype=torch.bool)
        gap = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.1, 1.0]])
        risk = torch.full((2, 3), 0.01)
        counts = torch.tensor([5, 5])
        self.assertEqual(decision_aware_optional_counts(counts, eligible, gap, risk, 0).tolist(), [5, 5])
        self.assertEqual(decision_aware_optional_counts(counts, eligible, gap, risk, 1).tolist(), [2, 5])
        self.assertEqual(decision_aware_optional_counts(counts, eligible, gap, risk, 2).tolist(), [1, 5])

    def test_fixed_size_sampling_has_requested_marginals(self) -> None:
        rows = 10_000
        eligible = torch.tensor([[True, True, True, True, True, False]]).expand(rows, -1)
        risks = torch.tensor([[16.0, 4.0, 1.0, 0.0, 0.0, 50.0]]).expand(rows, -1)
        probabilities = risk_inclusion_probabilities(
            risks, eligible, torch.full((rows,), 2),
        )
        chosen = fixed_size_sample(probabilities, torch.Generator().manual_seed(17))
        self.assertTrue(torch.all(chosen.sum(dim=1) == 2))
        self.assertTrue(torch.allclose(probabilities.sum(dim=1), torch.full((rows,), 2.0).double()))
        self.assertTrue(torch.all(probabilities[:, :5] >= 0.2))
        self.assertTrue(torch.all(probabilities[:, 5] == 0))
        self.assertTrue(torch.allclose(chosen.double().mean(dim=0),
                                       probabilities.mean(dim=0), atol=0.02))

    def test_zero_risk_and_capped_surplus(self) -> None:
        eligible = torch.tensor([[True, True, True, True],
                                 [True, True, False, False]])
        risks = torch.tensor([[100.0, 0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 0.0]])
        probabilities = risk_inclusion_probabilities(risks, eligible,
                                                    torch.tensor([3, 1]))
        self.assertTrue(torch.allclose(probabilities.sum(dim=1),
                                       torch.tensor([3.0, 1.0]).double()))
        self.assertTrue(torch.allclose(probabilities[1, :2], torch.tensor([0.5, 0.5]).double()))
        self.assertTrue(torch.all(probabilities <= 1))

    def test_fitter_uses_continuing_optimizer(self) -> None:
        replay = ActionValueReplay(3, capacity=2048, validation_capacity=512)
        inputs = torch.rand(1024, 3)
        actions = torch.zeros(1024, dtype=torch.long)
        values = inputs[:, 0] * 2
        replay.add([(inputs, actions, values)], validation=False)
        replay.add([(inputs[:512], actions[:512], values[:512])], validation=True)
        q_model = torch.nn.Linear(3, 2)
        fitter = ActionRiskFitter(3, 2, device="cpu", hidden_size=16)
        fitter.fit(replay, q_model, steps=2, batch_size=32)
        step = max(int(state["step"].item()) for state in fitter.optimizer.state.values())
        fitter.fit(replay, q_model, steps=2, batch_size=32)
        self.assertEqual(max(int(state["step"].item()) for state in fitter.optimizer.state.values()),
                         step + 2)


if __name__ == "__main__":
    unittest.main()
