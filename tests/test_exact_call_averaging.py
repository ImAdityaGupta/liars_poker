"""Posterior terminal utilities and full traversal targets, checked independently."""

from collections import Counter

import numpy as np
import pytest
import torch

from liars_poker import CALL, EXACT, GameSpec
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import generate_deck, possible_starting_hands
from liars_poker.env import resolve_terminal_winner


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def trainer_for(spec, **kwargs):
    return DeepCFRPlusTrainer(
        spec, device="cpu", hidden_sizes=(8,), seed=23,
        regret_buffer_capacity=2048, strategy_buffer_capacity=2048,
        regret_train_steps=1, strategy_train_steps=1, batch_size=8,
        traversal_backend="gpu_native", traversal_batch_size=4,
        call_averaging=True, validation_fraction=0,
        regret_target_mode="aggregate_then_clip", regret_accumulation_mode="cumulative",
        regret_positive_weight=0, **kwargs,
    )


def terminal_value(spec, traverser, actor, own, opponent, claim, terminal):
    hands = (own, opponent) if traverser == 0 else (opponent, own)
    history = (claim, terminal) if actor == 1 else (0, claim, terminal)
    winner = resolve_terminal_winner(spec, history, *hands)
    return 1. if winner == ("P1" if traverser == 0 else "P2") else -1.


@pytest.mark.parametrize("traverser", [0, 1])
@pytest.mark.parametrize("caller", [0, 1])
def test_terminal_averages_match_enumerated_blocker_adjusted_deals(traverser, caller):
    spec = GameSpec(3, 2, 1, ("RankHigh", "Pair"), True, True)
    traversal = GPUDeepCFRPlusTraverser(trainer_for(spec))
    hands = possible_starting_hands(spec)
    for own_index, own in enumerate(hands):
        remaining = list(generate_deck(spec))
        remaining.remove(own[0])
        frequencies = Counter(remaining)
        posterior = traversal.opponent_prior[own_index:own_index + 1]
        expected_prior = [frequencies[hand[0]] / len(remaining) for hand in hands]
        np.testing.assert_allclose(posterior.numpy()[0], expected_prior)
        for claim in range(traversal.k):
            for terminal, method in ((CALL, traversal._averaged_call_values),
                                     (EXACT, traversal._averaged_exact_values)):
                expected = sum(terminal_value(spec, traverser, caller, own, (card,),
                                              claim, terminal) for card in remaining) / len(remaining)
                actual = method(traverser, caller, torch.tensor([claim]), torch.tensor([0]),
                                traversal.opponent_hand_counts[own_index:own_index + 1], posterior)
                assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_exact_truth_checks_all_higher_claims_not_just_next():
    spec = GameSpec(3, 4, 2, ("RankHigh", "Pair", "TwoPair", "Trips"), True, True)
    traversal = GPUDeepCFRPlusTraverser(trainer_for(spec))
    hands = possible_starting_hands(spec)
    for own_index, own in enumerate(hands):
        for opponent_index, opponent in enumerate(hands):
            for claim in range(traversal.k):
                expected = terminal_value(spec, 0, 1, own, opponent, claim, EXACT) < 0
                assert traversal.exact_by_hand[claim, own_index, opponent_index].item() == expected


@pytest.mark.parametrize("traverser", [0, 1])
@pytest.mark.parametrize("dealt_opponent", [1, 2, 3])
@pytest.mark.parametrize("cache_size", [0, 8])
def test_averaged_traversal_targets_condition_on_observed_opponent_actions(
        traverser, dealt_opponent, cache_size):
    spec = GameSpec(3, 2, 1, ("RankHigh", "Pair"), True, True)
    trainer = trainer_for(spec, call_averaging_cache_size=cache_size)
    trainer.iteration = 1
    traversal = GPUDeepCFRPlusTraverser(trainer)
    own = torch.tensor([[1., 0., 0.]])
    opponent = torch.zeros_like(own)
    opponent[0, dealt_opponent - 1] = 1
    first, second = (own, opponent) if traverser == 0 else (opponent, own)
    traversal._sample_deals = lambda count: (first, second, first + second)

    def choose(hand, history):
        if not history:
            return 0 if hand <= 2 else 1
        if hand == 1 or history[-1] == traversal.k - 1:
            return EXACT
        if hand == 2:
            return CALL
        return history[-1] + 1

    def strategy(actor, features, mask):
        probabilities = mask.float() / mask.sum(dim=1, keepdim=True)
        if actor != traverser:
            probabilities.zero_()
            for index, feature in enumerate(features):
                hand = int(feature[:spec.ranks].argmax()) + 1
                history = tuple(torch.nonzero(feature[spec.ranks:]).flatten().tolist())
                probabilities[index, trainer.rules.action_column(choose(hand, history))] = 1
        return torch.zeros_like(probabilities), probabilities

    traversal._regrets_and_strategy = strategy
    result = traversal.run_traversals(traverser, 1, profile=True)
    expected_rows = {}

    def expected_value(history, beliefs):
        actor = len(history) % 2

        def action_value(action, posterior):
            if action in (CALL, EXACT):
                return sum(probability * terminal_value(
                    spec, traverser, actor, (1,), (hand,), history[-1], action)
                    for hand, probability in posterior.items())
            return expected_value(history + (action,), posterior)

        if actor != traverser:
            selected = choose(dealt_opponent, history)
            posterior = {hand: probability for hand, probability in beliefs.items()
                         if choose(hand, history) == selected}
            mass = sum(posterior.values())
            posterior = {hand: probability / mass for hand, probability in posterior.items()}
            return action_value(selected, posterior)
        actions = trainer.rules.legal_actions_from_last(history[-1] if history else None)
        values = [action_value(action, beliefs) for action in actions]
        mean = np.mean(values)
        targets = np.zeros(trainer.encoder.action_dim)
        for action, value in zip(actions, values):
            targets[trainer.rules.action_column(action)] = value - mean
        expected_rows[history] = targets
        return mean

    expected_root = expected_value((), {1: .2, 2: .4, 3: .4})
    assert result["root_values"].item() == pytest.approx(expected_root, abs=1e-6)
    buffer = trainer.regret_buffers[traverser]
    assert buffer.size == len(expected_rows)
    for index in range(buffer.size):
        history = tuple(np.flatnonzero(np.asarray(buffer.features[index])[spec.ranks:]))
        np.testing.assert_allclose(np.asarray(buffer.targets[index]), expected_rows[history], atol=1e-6)


@pytest.mark.parametrize("opportunities", [1, 2, None])
def test_exact_terminal_never_enters_continuation_posterior(opportunities):
    spec = GameSpec(2, 2, 1, ("RankHigh", "Pair"), True, True)
    trainer = trainer_for(spec, call_averaging_opportunities=opportunities)
    for player in (0, 1):
        traversal = GPUDeepCFRPlusTraverser(trainer)

        def strategy(actor, features, mask):
            probabilities = torch.zeros_like(mask, dtype=torch.float32)
            columns = torch.where(mask[:, -1], traversal.k + 1, 1)
            probabilities.scatter_(1, columns[:, None], 1.)
            return torch.zeros_like(probabilities), probabilities

        traversal._regrets_and_strategy = strategy
        result = traversal.run_traversals(player, 3, profile=True, commit_records=False)
        assert torch.isfinite(result["root_values"]).all()


def test_exact_averaging_rejects_backend_that_would_ignore_it():
    spec = GameSpec(2, 2, 1, ("RankHigh", "Pair"), True, True)
    with pytest.raises(NotImplementedError, match="averaging requires gpu_native"):
        DeepCFRPlusTrainer(spec, call_averaging=True, traversal_backend="recursive")
