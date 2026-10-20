import numpy as np
import torch

from liars_poker.core import GameSpec
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from scripts.evaluate_cfr69_current_recent import RecentMixtureBestResponse
from scripts.run_cfr_plus_69_depth1_value_pilot import score_game


def make_policy(call_bias: float, first_claim_bias: float):
    spec = GameSpec(ranks=3, suits=2, hand_size=1,
                    claim_kinds=("RankHigh",), suit_symmetry=True)
    policy = NeuralRegretMatchingPolicy(spec, hidden_sizes=(8,))
    with torch.no_grad():
        for model in (policy.model_p1, policy.model_p2):
            for parameter in model.parameters():
                parameter.zero_()
            model.net[-1].bias.fill_(1.0)
        policy.model_p1.net[-1].bias[0] = call_bias
        policy.model_p1.net[-1].bias[1] = first_claim_bias
    return policy


def test_recent_mixture_uses_own_reach_posterior():
    policies = [make_policy(4.0, 4.0), make_policy(1.0, 1.0)]
    solver = RecentMixtureBestResponse(policies, [1, 1])
    history = (1 << 0) | (1 << 1)
    component_reaches = np.stack([
        component._reach(history, 1) for component in solver.components
    ])
    component_probabilities = np.stack([
        component._probs(history) for component in solver.components
    ])
    posterior = component_reaches / component_reaches.sum(axis=0)
    expected = np.einsum("ch,cha->ha", posterior, component_probabilities)
    np.testing.assert_allclose(solver._probs(history), expected, atol=1e-7)
    assert not np.allclose(posterior[0], 0.5)


def test_identical_components_match_single_policy():
    policy = make_policy(2.0, 3.0)
    solver = RecentMixtureBestResponse([policy, policy], [1, 2])
    direct = BatchedLimitedBestResponse(policy, depth=1)
    for history in (0, 1 << 0, (1 << 0) | (1 << 1)):
        np.testing.assert_allclose(solver._probs(history), solver.components[0]._probs(history),
                                   atol=1e-7)
    for seat in (0, 1):
        uniform_draws = np.full(solver.k + 1, 0.4)
        for hand in range(solver.n):
            mixed = score_game(solver, None, "call", hand, seat, uniform_draws)
            single = score_game(direct, None, "call", hand, seat, uniform_draws)
            np.testing.assert_allclose(mixed, single, atol=1e-7)


if __name__ == "__main__":
    test_recent_mixture_uses_own_reach_posterior()
    test_identical_components_match_single_policy()
