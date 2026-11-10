import numpy as np
import pytest
import torch

from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator, counter_uniforms
from liars_poker.eval.sampled_best_response import score_trajectory


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("regret", [False, True])
def test_tensor_matches_reference_values_and_games(sizes, regret):
    torch.set_num_threads(1)
    torch.manual_seed(12)
    policy_type = NeuralRegretMatchingPolicy if regret else NeuralPolicy
    policy = policy_type(GameSpec(3, 4, sizes[0], ("RankHigh", "Pair", "Trips"),
                                  True, False, sizes[1]), hidden_sizes=(16,))
    for model in (policy.model_p1, policy.model_p2):
        with torch.no_grad():
            model.net[-1].weight.normal_(0, .2)
            model.net[-1].bias.normal_(0, .2)
    reference = BatchedLimitedBestResponse(policy)
    tensor = TensorD1Evaluator(policy, inference_rows=37, parent_chunk=3)
    for hid in (0, 1, 3, 5, 11, 19, 63):
        seat = hid.bit_count() % 2
        hands = np.arange(reference.hand_counts[seat])
        history = torch.tensor([[(hid >> i) & 1 for i in range(reference.k)]] * len(hands), dtype=torch.float32)
        belief = reference.blockers_by_player[seat] * reference._reach(hid, seat)[None]
        mass = belief.sum(1)
        valid = mass > 0
        if not valid.any():
            continue
        # Off-path histories with zero likelihood have no defined posterior.
        belief = belief[valid] / mass[valid, None]
        hands, history = hands[valid], history[valid]
        got = tensor.action_values(history, torch.tensor(hands), torch.tensor(belief), seat).numpy()
        actions, expected = reference._depth_one_values_for_hands(hid, hands, seat)
        columns = [reference.rules.action_column(a) for a in actions]
        # Different GEMM batch shapes perturb regret matching near zero;
        # compare at float32 accuracy while scoring reductions use float64.
        np.testing.assert_allclose(got[:, columns], expected / mass[valid, None], atol=1e-6)
    for seat in (0, 1):
        draws = counter_uniforms(22, 0, 100, reference.k + 2, seat)
        weights = reference.hand_weights_by_player[seat]
        hands = np.searchsorted(np.cumsum(weights / weights.sum()), draws[:, 0])
        got = tensor.play_draws(hands, draws[:, 1:], seat)
        expected = [score_trajectory(reference, int(h), seat, u) for h, u in zip(hands, draws[:, 1:])]
        np.testing.assert_allclose(got, expected, atol=1e-6)
    whole = tensor.sample_scores(games=40, seed=9, trajectory_batch_size=40)
    split = np.concatenate([tensor.sample_scores(games=20, seed=9, start_game=s, trajectory_batch_size=7)
                            for s in (0, 20)])
    np.testing.assert_allclose(whole, split, atol=2e-7)


def test_showdown_mask_and_counter_shards():
    spec = GameSpec(6, 4, 2, ("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"), True)
    evaluator = TensorD1Evaluator(NeuralPolicy(spec, hidden_sizes=(8,)))
    assert evaluator.k == 69
    assert evaluator.legal[0].sum() == 39
    assert len(evaluator.hands[0]) == 21
    whole = counter_uniforms(19, 0, 50, 71, 1)
    np.testing.assert_array_equal(whole, np.concatenate([counter_uniforms(19, s, 25, 71, 1) for s in (0, 25)]))
    assert not np.array_equal(whole, counter_uniforms(19, 0, 50, 71, 0))
