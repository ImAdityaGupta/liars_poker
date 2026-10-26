"""End-to-end checks: terminal utilities, exact solvers, and sampled regret targets."""

from itertools import combinations

import numpy as np
import pytest
import torch

from liars_poker import CALL, EXACT, Env, GameSpec, InfoSet, RandomPolicy
from liars_poker.algo.br_exact import best_response_exact
from liars_poker.algo.br_exact_dense_new import best_response_exact as iterative_br
from liars_poker.algo.br_exact_dense_to_dense import best_response_dense
from liars_poker.algo.br_exact_streaming import StreamingExactBestResponse
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.algo.cfr_plus_dense import CFRPlusDense
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import generate_deck
from liars_poker.env import resolve_terminal_winner, rules_for_spec
from liars_poker.eval.match import exact_eval_tabular
from liars_poker.eval.match_dense import evaluate_dense_match, evaluate_dense_response
from liars_poker.infoset import is_terminal_action
from liars_poker.policies.tabular_dense import DenseTabularPolicy


@pytest.fixture(autouse=True)
def single_thread_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_spec(allow_exact=True, suit_symmetry=True):
    return GameSpec(2, 2, 1, ("RankHigh", "Pair"), suit_symmetry, allow_exact)


def physical_deal_payoff(spec, first, second):
    deck = generate_deck(spec)
    total = 0.0
    deals = 0

    def value(env):
        if env._done:
            return float(env._winner == 0)
        actor = len(env._history_tuple) % 2
        hand = (env._p1_hand, env._p2_hand)[actor]
        state = InfoSet(actor, hand, env._history_tuple)
        probabilities = (first if actor == 0 else second).action_probs(state)
        result = 0.0
        for action, probability in probabilities.items():
            child = Env(spec)
            child.reset(hands=(env._p1_hand, env._p2_hand))
            for past in env._history_tuple:
                child.step(past)
            child.step(action)
            result += probability * value(child)
        return result

    first.bind_rules(rules_for_spec(spec))
    second.bind_rules(rules_for_spec(spec))
    for first_index, second_index in combinations(range(len(deck)), 2):
        for order in ((first_index, second_index), (second_index, first_index)):
            env = Env(spec)
            env.reset(hands=((deck[order[0]],), (deck[order[1]],)))
            total += value(env)
            deals += 1
    return total / deals


@pytest.mark.parametrize("allow_exact", [False, True])
@pytest.mark.parametrize("suit_symmetry", [False, True])
def test_dense_and_dictionary_match_exhaustive_physical_deals(allow_exact, suit_symmetry):
    spec = tiny_spec(allow_exact, suit_symmetry)
    opponent = DenseTabularPolicy(spec)
    rng = np.random.default_rng(123)
    opponent.S[:] = rng.uniform(.05, 1, opponent.S.shape) * opponent.legal_mask[:, None, :]
    opponent.S[:] /= opponent.S.sum(axis=2, keepdims=True)
    opponent.recompute_likelihoods()
    responder, report = best_response_dense(spec, opponent)
    expected = physical_deal_payoff(spec, responder, opponent)
    assert evaluate_dense_match(spec, responder, opponent)["P1"] == pytest.approx(expected)
    assert exact_eval_tabular(spec, responder, opponent)["P1"] == pytest.approx(expected)
    assert report["computer"].exploitability()[0] == pytest.approx(expected)
    assert report["computer"].exploitability()[1] == pytest.approx(
        1 - physical_deal_payoff(spec, opponent, responder))


@pytest.mark.parametrize("allow_exact", [False, True])
def test_exact_solvers_and_realized_best_responses_agree(allow_exact):
    spec = tiny_spec(allow_exact)
    opponent = DenseTabularPolicy(spec)
    rng = np.random.default_rng(29)
    opponent.S[:] = rng.random(opponent.S.shape) * opponent.legal_mask[:, None, :]
    opponent.S[:] /= opponent.S.sum(axis=2, keepdims=True)
    opponent.recompute_likelihoods()
    response, report = best_response_dense(spec, opponent)
    expected = report["computer"].exploitability()
    for solve in (best_response_exact, iterative_br):
        candidate, other = solve(spec, opponent)
        np.testing.assert_allclose(other["computer"].exploitability(), expected, atol=1e-7)
        assert exact_eval_tabular(spec, candidate, opponent)["P1"] == pytest.approx(expected[0])
        assert 1 - exact_eval_tabular(spec, opponent, candidate)["P1"] == pytest.approx(expected[1])
    np.testing.assert_allclose(evaluate_dense_response(spec, opponent, response), expected)
    streaming = StreamingExactBestResponse(opponent, batch_histories=3)
    np.testing.assert_allclose([
        streaming.seat_value(streaming.solve_subtree(0, np.ones(len(opponent.hands)), seat))
        for seat in (0, 1)], expected)
    limited = LimitedBestResponse(opponent, depth=len(opponent.rules.claims))
    np.testing.assert_allclose([limited.evaluate_seat(seat)["p"] for seat in (0, 1)], expected)


@pytest.mark.parametrize("allow_exact", [False, True])
def test_tabular_cfr_learns_small_game(allow_exact):
    spec = tiny_spec(allow_exact)
    trainer = CFRPlusDense(spec)
    _, initial = best_response_dense(spec, trainer.average_policy())
    initial_gap = sum(initial["computer"].exploitability()) - 1
    for _ in range(120):
        trainer.iterate()
    policy = trainer.average_policy()
    _, final = best_response_dense(spec, policy)
    final_gap = sum(final["computer"].exploitability()) - 1
    assert final_gap < initial_gap / 5
    assert final_gap < .03
    np.testing.assert_allclose(policy.S.sum(axis=2), 1)
    assert np.all(policy.S >= 0)
    assert np.all(policy.S * ~policy.legal_mask[:, None, :] == 0)


def make_trainer(spec, **kwargs):
    settings = dict(hidden_sizes=(8,), batch_size=8, seed=47,
                    regret_buffer_capacity=256, strategy_buffer_capacity=256,
                    regret_train_steps=1, strategy_train_steps=1,
                    regret_target_mode="aggregate_then_clip",
                    regret_accumulation_mode="cumulative", regret_positive_weight=0,
                    traversal_backend="gpu_native", traversal_batch_size=4)
    settings.update(kwargs)
    return DeepCFRPlusTrainer(spec, **settings)


@pytest.mark.parametrize("traverser", [0, 1])
@pytest.mark.parametrize("opponent_terminal", [CALL, EXACT])
@pytest.mark.parametrize("mode", ["ordinary", "streaming", "split", "sample_two", "repeat"])
def test_tensor_traversal_targets_match_independent_game_tree(traverser, opponent_terminal, mode):
    spec = tiny_spec()
    trainer = make_trainer(spec, traversal_streaming=mode == "streaming",
                           traversal_live_row_budget=3 if mode == "streaming" else None,
                           opponent_action_mode={"split": "top_one_plus_tail",
                                                 "sample_two": "sample_two"}.get(mode, "sample_one"))
    trainer.iteration = 1
    traversal = GPUDeepCFRPlusTraverser(trainer)
    first = torch.tensor([[1., 0.]])
    second = torch.tensor([[0., 1.]])
    traversal._sample_deals = lambda count: (first, second, first + second)

    def strategy(actor, features, legal_mask):
        probabilities = legal_mask.float() / legal_mask.sum(dim=1, keepdim=True)
        if actor != traverser:
            probabilities.zero_()
            chosen = torch.where(legal_mask[:, 0], trainer.rules.action_column(opponent_terminal),
                                 legal_mask.long().argmax(dim=1))
            probabilities.scatter_(1, chosen[:, None], 1.)
        return torch.zeros_like(probabilities), probabilities

    traversal._regrets_and_strategy = strategy
    traversal.run_traversals(traverser, 1, suffix_repeats=2 if mode == "repeat" else 1)
    buffer = trainer.regret_buffers[traverser]
    assert buffer.size > 0

    def value(history):
        if history and is_terminal_action(history[-1]):
            winner = resolve_terminal_winner(spec, history, (1,), (2,))
            return 1. if winner == ("P1" if traverser == 0 else "P2") else -1.
        actions = trainer.rules.legal_actions_from_last(history[-1] if history else None)
        if len(history) % 2 != traverser:
            return value(history + ((opponent_terminal if history else actions[0]),))
        return sum(value(history + (action,)) for action in actions) / len(actions)

    for index in range(buffer.size):
        features = np.asarray(buffer.features[index])
        history = tuple(np.flatnonzero(features[spec.ranks:]))
        actions = trainer.rules.legal_actions_from_last(history[-1] if history else None)
        expected = np.zeros(trainer.encoder.action_dim)
        values = [value(history + (action,)) for action in actions]
        for action, utility in zip(actions, values):
            expected[trainer.rules.action_column(action)] = utility - np.mean(values)
        np.testing.assert_allclose(np.asarray(buffer.targets[index]), expected, atol=1e-6)


@pytest.mark.parametrize("allow_exact", [False, True])
@pytest.mark.parametrize("backend", ["recursive", "gpu_native"])
def test_neural_training_checkpoint_resume_preserves_game(tmp_path, allow_exact, backend):
    trainer = make_trainer(tiny_spec(allow_exact), traversal_backend=backend,
                           regret_target_mode="clip_on_read" if backend == "recursive" else "aggregate_then_clip")
    trainer.run_iteration(traversals_per_player=5)
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint)
    restored = DeepCFRPlusTrainer.load_checkpoint(checkpoint)
    assert restored.spec == trainer.spec
    assert restored.encoder.action_dim == trainer.encoder.action_dim
    assert restored.iteration == trainer.iteration
    for original, copied in zip(trainer.regret_nets, restored.regret_nets):
        for before, after in zip(original.parameters(), copied.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    metrics = restored.run_iteration(traversals_per_player=5)
    assert restored.iteration == 2
    for network in (*restored.regret_nets, *restored.strategy_nets):
        assert all(torch.isfinite(parameter).all() for parameter in network.parameters())


@pytest.mark.parametrize("backend", ["recursive", "batched", "gpu_native"])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_deep_cfr_learns_terminal_action_advantages(backend, allow_exact):
    from liars_poker.algo.deep_cfr import DeepCFRTrainer

    spec = GameSpec(1, 2, 1, ("RankHigh",), True, allow_exact)
    trainer = DeepCFRTrainer(
        spec, hidden_sizes=(8,), advantage_buffer_capacity=32, strategy_buffer_capacity=32,
        advantage_train_steps=0, strategy_train_steps=0, highest_regret_fallback=False,
        traversal_backend=backend, traversal_batch_size=2, seed=1)
    with torch.no_grad():
        for network in trainer.advantage_nets:
            for parameter in network.parameters():
                parameter.zero_()
    trainer.run_iteration(traversals_per_player=2)
    buffer = trainer.advantage_buffers[1]
    expected = np.array([-1., 0., 1.] if allow_exact else [0., 0.])
    assert buffer.size == 2
    np.testing.assert_allclose(np.asarray(buffer.targets[:buffer.size]),
                               np.tile(expected, (2, 1)), atol=1e-6)


@pytest.mark.parametrize("allow_exact", [False, True])
def test_dense_training_run_roundtrip_preserves_saved_state(tmp_path, allow_exact):
    from liars_poker.training.cfr_plus_dense import save_cfr_plus_run, load_cfr_plus_state

    trainer = CFRPlusDense(tiny_spec(allow_exact))
    for _ in range(4):
        trainer.iterate()
    save_cfr_plus_run("test", policy=trainer.average_policy(), cfr=trainer,
                      logs={}, spec=trainer.spec, iterations_done=4, eval_every=1, root=tmp_path)
    restored, spec, _, iteration = load_cfr_plus_state(tmp_path / "test")
    assert spec == trainer.spec
    assert iteration == 4
    np.testing.assert_array_equal(restored.R0, trainer.R0)
    np.testing.assert_array_equal(restored.R1, trainer.R1)
    np.testing.assert_array_equal(restored.average_policy().S, trainer.average_policy().S)
    restored.iterate()
    assert restored.iteration == 5
    assert np.isfinite(restored.average_policy().S).all()


def test_exact_terminal_never_consumes_sampled_claim_budget():
    trainer = make_trainer(tiny_spec(), traverser_action_sample_count=1)
    traversal = GPUDeepCFRPlusTraverser(trainer)
    mask = traversal.legal_masks[1:2]
    regret_values = torch.zeros_like(mask, dtype=torch.float32)
    regret_values[:, -1] = 1e9
    parents, claims, inclusion, full_count, count = traversal._claim_edges(
        mask, regret_values, traversal.history.zeros(1), 1)
    assert count == 1
    assert full_count == traversal.k - 1
    assert claims.min() >= 1 and claims.max() < traversal.k
    assert inclusion.item() == pytest.approx(1 / (traversal.k - 1))


@pytest.mark.parametrize("opponent_mode", ["sample_one", "top_one_plus_tail", "sample_two"])
def test_learned_baselines_cannot_override_exact_terminal(opponent_mode):
    trainer = make_trainer(GameSpec(1, 2, 1, ("RankHigh",), True, True),
                           opponent_action_mode=opponent_mode)
    traversal = GPUDeepCFRPlusTraverser(trainer)
    traversal.action_baseline = "learned"
    traversal.opponent_action_value_baseline = True
    traversal.action_value_model = object()
    traversal._learned_action_values = lambda deal, history, first, second: torch.full((len(deal), 3), 99.)
    traversal._regrets_and_strategy = lambda actor, features, mask: (
        torch.zeros_like(mask, dtype=torch.float32), mask.float() / mask.sum(dim=1, keepdim=True))
    traversal.run_traversals(1, 2)
    buffer = trainer.regret_buffers[1]
    np.testing.assert_allclose(np.asarray(buffer.targets[:buffer.size]),
                               np.tile([-1., 0., 1.], (2, 1)), atol=1e-6)


def test_unported_backends_fail_explicitly():
    from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
    from liars_poker.algo.br_neural import NeuralBRTrainer

    spec = tiny_spec()
    for construct in (
        lambda: BatchedLimitedBestResponse(DenseTabularPolicy(spec)),
        lambda: NeuralBRTrainer(spec, DenseTabularPolicy(spec)),
    ):
        with pytest.raises(NotImplementedError, match="Exact"):
            construct()


@pytest.mark.parametrize("allow_exact", [False, True])
def test_single_claim_game_has_known_values(allow_exact):
    spec = GameSpec(1, 2, 1, ("RankHigh",), True, allow_exact)
    policy = DenseTabularPolicy(spec)
    _, report = best_response_dense(spec, policy)
    np.testing.assert_allclose(report["computer"].exploitability(),
                               (.5, 1.) if allow_exact else (1., 0.))


def test_other_tabular_trainers_learn_to_declare_exact():
    from liars_poker.algo.cfr_exact_dense import CFRExactDense
    from liars_poker.algo.cfr_external_sampling_dense import CFRExternalSamplingDense

    spec = GameSpec(1, 2, 1, ("RankHigh",), True, True)
    for trainer_class in (CFRExactDense, CFRExternalSamplingDense):
        trainer = trainer_class(spec)
        for _ in range(20):
            if isinstance(trainer, CFRExactDense):
                trainer.iterate()
            else:
                trainer.run_iteration(traversals_per_player=2)
        state = InfoSet(1, (1,), (0,))
        assert trainer.average_policy().action_probs(state)[EXACT] > .95
