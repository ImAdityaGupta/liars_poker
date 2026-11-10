"""Reference comparisons enumerate physical deals, not uniformly weighted hand types."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import numpy as np
import pytest
import torch

from liars_poker import GameSpec, InfoSet
from liars_poker.algo.br_exact import best_response_exact
from liars_poker.algo.br_exact_streaming import StreamingExactBestResponse
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.core import generate_deck
from liars_poker.env import resolve_terminal_winner, rules_for_spec
from liars_poker.eval.match import exact_eval_tabular
from liars_poker.infoset import is_terminal_action
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import save_policy


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def physical_deals(spec):
    deck = generate_deck(spec)
    indices = tuple(range(len(deck)))
    counts = Counter()
    for first in combinations(indices, spec.hand_size_for(0)):
        remaining = [index for index in indices if index not in first]
        for second in combinations(remaining, spec.hand_size_for(1)):
            hands = tuple(sorted(deck[index] for index in first)), tuple(sorted(deck[index] for index in second))
            counts[hands] += 1
    return counts


def physical_best_response(spec, policy, seat):
    rules = rules_for_spec(spec)
    conditional = defaultdict(Counter)
    for hands, multiplicity in physical_deals(spec).items():
        conditional[hands[seat]][hands[1 - seat]] += multiplicity

    @lru_cache(None)
    def probabilities(hand, history):
        return policy.action_probs(InfoSet(1 - seat, hand, history))

    def solve(own, history, beliefs):
        if history and is_terminal_action(history[-1]):
            value = 0.0
            for opponent, mass in beliefs.items():
                hands = (own, opponent) if seat == 0 else (opponent, own)
                value += mass * (resolve_terminal_winner(spec, history, *hands) == f"P{seat + 1}")
            return value
        actions = rules.legal_actions_from_last(history[-1] if history else None)
        if len(history) % 2 == seat:
            return max(solve(own, history + (action,), beliefs) for action in actions)
        return sum(solve(own, history + (action,), {
            hand: mass * probabilities(hand, history).get(action, 0.0)
            for hand, mass in beliefs.items()
        }) for action in actions)

    mass = sum(sum(beliefs.values()) for beliefs in conditional.values())
    return sum(solve(own, (), beliefs) for own, beliefs in conditional.items()) / mass


def nonuniform_policy(spec):
    policy = NeuralPolicy(spec, hidden_sizes=(8,))
    generator = torch.Generator().manual_seed(73)
    with torch.no_grad():
        for model in (policy.model_p1, policy.model_p2):
            for parameter in model.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.4)
    return policy


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_reference_br_matches_independent_physical_deal_tree(sizes, symmetry, allow_exact):
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair", "Trips"), symmetry, allow_exact, sizes[1])
    policy = nonuniform_policy(spec)
    response, metadata = best_response_exact(spec, policy)
    actual = metadata["computer"].exploitability()
    expected = [physical_best_response(spec, policy, seat) for seat in (0, 1)]
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert sum(actual) - 1 >= -1e-10
    assert exact_eval_tabular(spec, response, policy)["P1"] == pytest.approx(expected[0])
    assert exact_eval_tabular(spec, policy, response)["P2"] == pytest.approx(expected[1])
    assert all(len(infoset.hand) == spec.hand_size_for(infoset.pid) for infoset in response.probs)


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_lazy_neural_search_uses_actor_hand_domain_and_reaches_exact_at_full_depth(sizes, allow_exact):
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair", "Trips"), True, allow_exact, sizes[1])
    policy = nonuniform_policy(spec)
    _, metadata = best_response_exact(spec, policy)
    reference = metadata["computer"].exploitability()
    search = LimitedBestResponse(policy, depth=6)
    shallow = LimitedBestResponse(policy, depth=1)
    for seat in (1, 0, 1):
        result = search.evaluate_seat(seat)
        assert result["p"] == pytest.approx(reference[seat], abs=2e-7)
        assert shallow.evaluate_seat(seat)["p"] <= reference[seat] + 2e-7
        assert search._reach(0, seat).shape == (search.hand_counts[1 - seat],)
    assert search._probs(0).shape[0] == search.hand_counts[0]
    assert search._probs(1).shape[0] == search.hand_counts[1]


def test_unported_search_backends_reject_asymmetric_specs():
    spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, hand_size_p2=2)
    policy = nonuniform_policy(spec)
    for backend in (StreamingExactBestResponse,):
        with pytest.raises(ValueError, match="asymmetric"):
            backend(policy)


def test_exact_br_rejects_wrong_ordered_game():
    spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, hand_size_p2=2)
    policy = nonuniform_policy(spec)
    with pytest.raises(ValueError, match="spec"):
        best_response_exact(replace(spec, hand_size=2, hand_size_p2=1), policy)


def test_saved_policy_exact_evaluator_uses_reference_backend(tmp_path):
    from liars_poker.eval.neural_evaluators import evaluate_saved_policy_exact

    spec = GameSpec(2, 2, 1, ("RankHigh",), True, hand_size_p2=2)
    policy = nonuniform_policy(spec)
    save_policy(policy, str(tmp_path))
    result = evaluate_saved_policy_exact(tmp_path, context={"iteration": 3})
    expected = [physical_best_response(spec, policy, seat) for seat in (0, 1)]
    assert result["p_first"] == pytest.approx(expected[0])
    assert result["p_second"] == pytest.approx(expected[1])
    assert result["exploitability"] == pytest.approx(sum(expected) - 1)
    assert result["dense_compile_s"] == 0
    assert result["exact_backend"] == "reference"
