import numpy as np
import pytest
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.core import GameSpec
from liars_poker.eval.sampled_best_response import sample_scores, score_trajectory, summarize_scores
from liars_poker.infoset import is_terminal_action
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy


@pytest.fixture(autouse=True)
def small_cpu_work():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_policy(sizes, exact, regret=False):
    torch.manual_seed(18)
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair"), True, exact, sizes[1])
    policy_type = NeuralRegretMatchingPolicy if regret else NeuralPolicy
    return policy_type(spec, hidden_sizes=(8,))


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1), (1, 1)])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("regret", [False, True])
def test_batched_queries_values_and_choices_match_reference(sizes, exact, regret):
    policy = make_policy(sizes, exact, regret)
    reference = LimitedBestResponse(policy)
    batched = BatchedLimitedBestResponse(policy, max_batch_histories=3)
    batched._fetch(list(range(1 << reference.k)))
    for history in range(1 << reference.k):
        seat = history.bit_count() % 2
        np.testing.assert_allclose(batched._probs(history), reference._probs(history), atol=1e-7)
        hands = np.arange(reference.hand_counts[seat])
        actions, observed = batched._depth_one_values_for_hands(history, hands, seat)
        expected = np.array([
            [reference._win(history, hand, seat, seat, reference._reach(history, seat), action)
             if is_terminal_action(action) else reference._next_opponent(
                 history | (1 << action), hand, seat, 1, planning=True)
             for action in actions] for hand in hands
        ])
        np.testing.assert_allclose(observed, expected, atol=2e-6)
        chosen = batched.depth_one_choices_many([history] * len(hands), hands, seat)
        for hand, action in enumerate(chosen):
            assert expected[hand, actions.index(int(action))] == pytest.approx(expected[hand].max(), abs=2e-6)
    for seat in (0, 1):
        assert batched.evaluate_seat(seat)["p"] == pytest.approx(reference.evaluate_seat(seat)["p"], abs=1e-6)


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("exact", [False, True])
def test_sampling_is_shard_and_batch_invariant_and_matches_scalar(sizes, exact):
    policy = make_policy(sizes, exact)
    solver = BatchedLimitedBestResponse(policy)
    scores = sample_scores(solver, games=80, seed=22)
    split = np.concatenate([sample_scores(solver, games=40, seed=22, start_game=start,
                                          trajectory_batch_size=7) for start in (0, 40)])
    np.testing.assert_allclose(scores, split, atol=1e-12)
    for game in range(80):
        for seat in (0, 1):
            random = np.random.default_rng(np.random.SeedSequence([22, game, seat]))
            weights = solver.hand_weights_by_player[seat]
            hand = random.choice(len(weights), p=weights / weights.sum())
            expected = score_trajectory(solver, hand, seat, random.random(solver.k + 1))
            assert scores[game, seat] == pytest.approx(expected, abs=1e-7)
    target = np.array([solver.evaluate_seat(seat)["p"] for seat in (0, 1)])
    samples = sample_scores(solver, games=2000)
    standard_error = np.sqrt(samples.var(axis=0, ddof=1) / len(samples))
    assert np.all(np.abs(samples.mean(axis=0) - target) < 5 * standard_error + 1e-7)


def test_dense_exact_and_deeper_search_still_match():
    spec = GameSpec(2, 2, 1, ("RankHigh", "Pair"), True, True)
    policy = DenseTabularPolicy(spec)
    for depth in (1, 2, 4):
        batched = BatchedLimitedBestResponse(policy, depth=depth)
        reference = LimitedBestResponse(policy, depth=depth)
        for seat in (0, 1):
            assert batched.evaluate_seat(seat)["p"] == pytest.approx(reference.evaluate_seat(seat)["p"], abs=1e-7)


def test_root_override_uses_first_players_domain():
    policy = make_policy((1, 2), True)
    plain = LimitedBestResponse(policy)
    opening = plain._probs(0)[:, 1:plain.k + 1]
    solver = BatchedLimitedBestResponse(policy, root_probabilities=opening)
    np.testing.assert_allclose(solver._probs(0), plain._probs(0), atol=1e-7)
    with pytest.raises(ValueError, match="shape"):
        BatchedLimitedBestResponse(policy, root_probabilities=np.ones((3, plain.k)) / plain.k)


def test_summary_reports_seat_values_not_distance_from_half():
    result = summarize_scores([[0.9, 0.2], [0.8, 0.3], [0.7, 0.4]])
    assert result["p_first"] == pytest.approx(0.8)
    assert result["p_second"] == pytest.approx(0.3)
    assert result["exploitability_estimate"] == pytest.approx(0.1)
    assert result["low"] < 0.1 < result["high"]
    assert summarize_scores([[0.4, 0.4]])["exploitability_estimate"] == pytest.approx(-0.2)
