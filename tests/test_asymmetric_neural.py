"""Neural deal distributions, posterior targets, checkpointing and O4 refits."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from liars_poker import CALL, EXACT, GameSpec, InfoSet
from liars_poker.algo.deep_cfr import DeepCFRTrainer
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import card_rank, generate_deck, possible_starting_hands
from liars_poker.env import resolve_terminal_winner
from liars_poker.serialization import load_policy, save_policy
from liars_poker.training.average_policy_refit import fit_one, freeze_input


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def trainer_for(spec, **overrides):
    options = dict(device="cpu", hidden_sizes=(8,), seed=23,
                   regret_buffer_capacity=16_384, strategy_buffer_capacity=16_384,
                   validation_buffer_capacity=32, regret_train_steps=1,
                   strategy_train_steps=1, batch_size=16, regret_batch_size=16,
                   traversal_backend="gpu_native", traversal_batch_size=4,
                   regret_target_mode="aggregate_then_clip", regret_accumulation_mode="cumulative",
                   regret_positive_weight=0, regret_record_weighting="unit", validation_fraction=0)
    options.update(overrides)
    return DeepCFRPlusTrainer(spec, **options)


def opponent_frequencies(spec, seat, own):
    remaining = list(generate_deck(spec))
    for card in own:
        remaining.remove(card)
    return Counter(tuple(sorted(hand)) for hand in combinations(remaining, spec.hand_size_for(1 - seat)))


def terminal_value(spec, seat, actor, own, opponent, claim, terminal):
    hands = (own, opponent) if seat == 0 else (opponent, own)
    history = (claim, terminal) if actor == 1 else (0, claim, terminal)
    winner = resolve_terminal_winner(spec, history, *hands)
    return 1.0 if winner == f"P{seat + 1}" else -1.0


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("backend", ["plus", "cfr", "batched", "br", "fsp"])
def test_tensor_dealers_match_physical_deal_distribution(sizes, backend):
    from liars_poker.algo.br_neural import NeuralBRTrainer
    from liars_poker.algo.neural_cfr_batched import BatchedDeepCFRTraverser
    from liars_poker.algo.neural_cfr_gpu import GPUDeepCFRTraverser
    from liars_poker.algo.neural_fsp_gpu import GPUFSPStrategyCollector

    spec = GameSpec(2, 2, sizes[0], suit_symmetry=True, hand_size_p2=sizes[1])
    sampler = SimpleNamespace(spec=spec, device=torch.device("cpu"), ranks=2,
                              deck_ranks=torch.tensor([0, 0, 1, 1]),
                              generator=torch.Generator().manual_seed(42))
    methods = {"plus": GPUDeepCFRPlusTraverser._sample_deals,
               "cfr": GPUDeepCFRTraverser._sample_deals,
               "batched": BatchedDeepCFRTraverser._sample_deals,
               "br": NeuralBRTrainer._sample_deals, "fsp": GPUFSPStrategyCollector._sample_hands}
    torch.manual_seed(42)
    first, second, *_ = methods[backend](sampler, 12_000)
    assert torch.all(first.sum(dim=1) == sizes[0])
    assert torch.all(second.sum(dim=1) == sizes[1])
    assert torch.all(first + second <= 2)
    observed = Counter(zip(first[:, 0].int().tolist(), second[:, 0].int().tolist()))
    expected = Counter()
    for own in possible_starting_hands(spec, 0):
        own_multiplicity = sum(tuple(sorted(hand)) == own
                               for hand in combinations(generate_deck(spec), sizes[0]))
        for opponent, multiplicity in opponent_frequencies(spec, 0, own).items():
            expected[(own.count(1), opponent.count(1))] += own_multiplicity * multiplicity
    assert set(observed) == set(expected)
    for key, count in expected.items():
        assert observed[key] / 12_000 == pytest.approx(count / expected.total(), abs=0.018)


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1)])
def test_recursive_dealers_and_symmetric_rng_compatibility(sizes):
    spec = GameSpec(4, 4, sizes[0], suit_symmetry=True, hand_size_p2=sizes[1])
    trainer = trainer_for(spec)
    for _ in range(40):
        for dealer in (DeepCFRPlusTrainer._deal, DeepCFRTrainer._deal):
            hands = dealer(trainer)
            assert tuple(map(len, hands)) == sizes
            assert not Counter(hands[0] + hands[1]) - Counter(generate_deck(spec))
    old = trainer_for(replace(spec, hand_size=2, hand_size_p2=None))
    explicit = trainer_for(replace(spec, hand_size=2, hand_size_p2=2))
    for _ in range(10):
        assert old._deal() == explicit._deal()
    for candidate in (old, explicit):
        torch.manual_seed(83)
        sampled = GPUDeepCFRPlusTraverser(candidate)._sample_deals(20)
        if candidate is old:
            reference = sampled
        else:
            for actual, expected in zip(sampled, reference):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
def test_rectangular_posteriors_and_both_terminal_actions(sizes):
    spec = GameSpec(3, 2, sizes[0], ("RankHigh", "Pair"), True, True, sizes[1])
    traversal = GPUDeepCFRPlusTraverser(trainer_for(spec, call_averaging=True))
    for seat in (0, 1):
        own_hands = possible_starting_hands(spec, seat)
        opponents = possible_starting_hands(spec, 1 - seat)
        assert traversal.opponent_prior_by_player[seat].shape == (len(own_hands), len(opponents))
        for own_index, own in enumerate(own_hands):
            frequencies = opponent_frequencies(spec, seat, own)
            posterior = traversal.opponent_prior_by_player[seat][own_index:own_index + 1]
            expected = [frequencies[opponent] / frequencies.total() for opponent in opponents]
            np.testing.assert_allclose(posterior.numpy()[0], expected, atol=1e-7)
            for claim in range(traversal.k):
                for actor in (0, 1):
                    for terminal, method in ((CALL, traversal._averaged_call_values),
                                             (EXACT, traversal._averaged_exact_values)):
                        if actor == 0 and claim == 0:
                            continue
                        expected_value = sum(count * terminal_value(spec, seat, actor, own, opponent, claim, terminal)
                                             for opponent, count in frequencies.items()) / frequencies.total()
                        actual = method(seat, actor, torch.tensor([claim]), torch.tensor([0]),
                                        traversal.hand_counts_by_player[seat][own_index:own_index + 1], posterior)
                        assert actual.item() == pytest.approx(expected_value, abs=1e-6)


@pytest.mark.parametrize("sizes", [(3, 5), (5, 3)])
def test_69_claim_three_vs_five_hand_queries(sizes):
    spec = GameSpec(6, 4, sizes[0], ("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
                    True, hand_size_p2=sizes[1])
    traversal = GPUDeepCFRPlusTraverser(trainer_for(spec, call_averaging=True))
    for seat in (0, 1):
        counts = traversal.hand_counts_by_player[seat]
        assert torch.all(counts.sum(dim=1) == sizes[seat])
        torch.testing.assert_close(traversal.opponent_prior_by_player[seat].sum(dim=1),
                                   torch.ones(len(counts)))
        histories = traversal.history.zeros(1) if seat == 0 else traversal.history.append(
            traversal.history.zeros(1), torch.tensor([0]))
        probabilities = traversal._all_hand_probabilities(seat, histories, torch.tensor([-1 if seat == 0 else 0]))
        assert probabilities.shape == (1, len(counts), 70)
        torch.testing.assert_close(probabilities.sum(dim=2), torch.ones((1, len(counts))))


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("cache_size", [0, 8])
def test_full_traversal_targets_condition_on_correct_opponent_domain(seat, sizes, cache_size):
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair"), True, True, sizes[1])
    trainer = trainer_for(spec, call_averaging=True, call_averaging_cache_size=cache_size)
    trainer.iteration = 1
    traversal = GPUDeepCFRPlusTraverser(trainer)
    own = possible_starting_hands(spec, seat)[0]
    frequencies = opponent_frequencies(spec, seat, own)
    dealt = sorted(frequencies)[-1]
    own_counts = torch.from_numpy(trainer.encoder.encode(own, ())[:spec.ranks])[None, :]
    opp_counts = torch.from_numpy(trainer.encoder.encode(dealt, ())[:spec.ranks])[None, :]
    first, second = (own_counts, opp_counts) if seat == 0 else (opp_counts, own_counts)
    traversal._sample_deals = lambda count: (first, second, first + second)

    def choice(hand, history):
        if not history:
            return sum(hand) % 2
        if sum(hand) % 3 == 0:
            return EXACT
        if sum(hand) % 3 == 1 or history[-1] == traversal.k - 1:
            return CALL
        return history[-1] + 1

    def strategy(actor, features, mask):
        probabilities = mask.float() / mask.sum(dim=1, keepdim=True)
        if actor != seat:
            probabilities.zero_()
            for index, feature in enumerate(features):
                hand = tuple(rank + 1 for rank, count in enumerate(feature[:spec.ranks])
                             for _ in range(int(count)))
                assert len(hand) == spec.hand_size_for(actor)
                history = tuple(torch.nonzero(feature[spec.ranks:]).flatten().tolist())
                probabilities[index, trainer.rules.action_column(choice(hand, history))] = 1
        return torch.zeros_like(probabilities), probabilities

    traversal._regrets_and_strategy = strategy
    expected_rows = {}

    def value(history, beliefs):
        actor = len(history) % 2

        def action_value(action, posterior):
            if action in (CALL, EXACT):
                return sum(probability * terminal_value(spec, seat, actor, own, opponent,
                                                       history[-1], action)
                           for opponent, probability in posterior.items())
            return value(history + (action,), posterior)

        if actor != seat:
            selected = choice(dealt, history)
            posterior = {hand: probability for hand, probability in beliefs.items()
                         if choice(hand, history) == selected}
            mass = sum(posterior.values())
            return action_value(selected, {hand: probability / mass for hand, probability in posterior.items()})
        actions = trainer.rules.legal_actions_from_last(history[-1] if history else None)
        values = [action_value(action, beliefs) for action in actions]
        mean = np.mean(values)
        targets = np.zeros(trainer.encoder.action_dim)
        for action, action_return in zip(actions, values):
            targets[trainer.rules.action_column(action)] = action_return - mean
        expected_rows[history] = targets
        return mean

    expected_root = value((), {hand: count / frequencies.total() for hand, count in frequencies.items()})
    result = traversal.run_traversals(seat, 1, profile=True)
    assert result["root_values"].item() == pytest.approx(expected_root, abs=1e-6)
    buffer = trainer.regret_buffers[seat]
    assert buffer.size == len(expected_rows)
    for index in range(buffer.size):
        history = tuple(np.flatnonzero(buffer.features[index, spec.ranks:].numpy()))
        np.testing.assert_allclose(buffer.targets[index].numpy(), expected_rows[history], atol=1e-6)


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1)])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_18_claim_training_o4_and_resume(tmp_path, sizes, allow_exact):
    spec = GameSpec(4, 4, sizes[0], ("RankHigh", "Pair", "TwoPair", "Trips"),
                    True, allow_exact, sizes[1])
    trainer = trainer_for(spec, call_averaging=True, strategy_replay_device="cpu")
    for _ in range(2):
        record = trainer.run_iteration(traversals_per_player=(4, 6), traversal_batch_sizes=(2, 3))
        assert np.isfinite(record["regret_loss"]).all()
        assert np.isfinite(record["strategy_loss"]).all()
    for pid in (0, 1):
        for buffer in (trainer.regret_buffers[pid], trainer.strategy_buffers[pid]):
            assert buffer.size > 0
            assert torch.all(buffer.features[:buffer.size, :spec.ranks].sum(dim=1) == sizes[pid])
    current = trainer.current_policy()
    average = trainer.average_policy()
    states = [InfoSet(pid, possible_starting_hands(spec, pid)[0], () if pid == 0 else (0,))
              for pid in (0, 1)]
    for infoset in states:
        assert current.action_probs(infoset) == pytest.approx(trainer.current_strategy(infoset))
    checkpoint = tmp_path / "latest.pt"
    trainer.save_checkpoint(checkpoint)
    resumed = DeepCFRPlusTrainer.load_checkpoint(checkpoint)
    assert resumed.spec == spec
    assert resumed.iteration == 2
    for infoset in states:
        assert resumed.average_policy().action_probs(infoset) == average.action_probs(infoset)
    assert np.isfinite(resumed.run_iteration(traversals_per_player=(2, 3))["regret_loss"]).all()
    save_policy(current, str(tmp_path / "current"))
    restored, restored_spec = load_policy(str(tmp_path / "current"))
    assert restored_spec == spec
    assert restored.action_probs(states[0]) == current.action_probs(states[0])
    frozen = tmp_path / "00002"
    frozen.mkdir()
    source = frozen / "FIT_INPUT.pt"
    freeze_input(trainer, source, {"measured_training_s": 1})
    fit_one(source, steps=2, batch_size=16, threads=1)
    fitted, fitted_spec = load_policy(str(frozen / "average_policy"))
    assert fitted_spec == spec
    for infoset in states:
        probabilities = fitted.action_probs(infoset)
        assert sum(probabilities.values()) == pytest.approx(1)
        assert np.isfinite(list(probabilities.values())).all()


@pytest.mark.parametrize("backend", ["recursive", "batched", "gpu_native"])
def test_deep_cfr_backend_iteration(backend):
    spec = GameSpec(2, 3, 2, ("RankHigh", "Pair"), True, hand_size_p2=1)
    trainer = DeepCFRTrainer(spec, hidden_sizes=(8,), traversal_backend=backend,
                             advantage_buffer_capacity=4096, strategy_buffer_capacity=4096,
                             validation_buffer_capacity=16, advantage_train_steps=1,
                             strategy_train_steps=1, batch_size=8, traversal_batch_size=2)
    record = trainer.run_iteration(traversals_per_player=3)
    assert np.isfinite(record["advantage_loss"]).all()
    for pid in (0, 1):
        buffer = trainer.advantage_buffers[pid]
        features = np.asarray(buffer.features[:buffer.size])
        assert np.all(features[:, :spec.ranks].sum(axis=1) == spec.hand_size_for(pid))


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_recursive_cfr_plus_keeps_each_players_rows(sizes, allow_exact):
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair"), True, allow_exact, sizes[1])
    trainer = trainer_for(spec, traversal_backend="recursive", regret_target_mode="clip_each_record",
                          regret_accumulation_mode="normalized")
    record = trainer.run_iteration(traversals_per_player=4)
    assert np.isfinite(record["regret_loss"]).all()
    for pid, buffer in enumerate(trainer.regret_buffers):
        assert buffer.size > 0
        assert np.all(buffer.features[:buffer.size, :spec.ranks].sum(axis=1) == sizes[pid])


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1)])
def test_sparse_expansion_and_recursive_q_keep_both_hands_in_seat_order(tmp_path, sizes):
    from liars_poker.algo.action_value_baseline import ActionValueFitter

    spec = GameSpec(4, 4, sizes[0], ("RankHigh", "Pair", "TwoPair", "Trips"),
                    True, hand_size_p2=sizes[1])
    baseline = ActionValueFitter(26, 19, device="cpu", hidden_size=8)
    baseline_path = tmp_path / "q.pt"
    baseline.save_inference(baseline_path)
    trainer = trainer_for(spec, traverser_action_full_first=True,
                          traverser_action_sample_schedule=(18, 2), traverser_action_priority_count=1,
                          traverser_action_baseline="learned", action_value_model_path=str(baseline_path),
                          opponent_action_value_baseline=True)
    trainer._action_value_records = []
    trainer.action_value_record_limit_per_layer = 8
    result = trainer.run_iteration(traversals_per_player=(4, 6))
    assert np.isfinite(result["regret_loss"]).all()
    assert 0 < result["action_sampling"]["claim_edge_fraction"] < 1
    assert trainer._action_value_records
    for features, actions, values in trainer._action_value_records:
        assert torch.all(features[:, :4].sum(dim=1) == sizes[0])
        assert torch.all(features[:, 4:8].sum(dim=1) == sizes[1])
        assert torch.isfinite(values).all()
        assert actions.min() >= 0
        assert actions.max() < trainer.encoder.action_dim


def test_public_runner_saves_and_resumes_only_the_same_ordered_game(tmp_path):
    from liars_poker.training.neural_runs import run_neural_cfr_plus

    spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, hand_size_p2=2)
    options = dict(hidden_sizes=(8,), traversal_backend="gpu_native", batch_size=8,
                   regret_batch_size=8, regret_buffer_capacity=4096, strategy_buffer_capacity=4096,
                   validation_buffer_capacity=16, regret_train_steps=1, strategy_train_steps=1,
                   regret_target_mode="aggregate_then_clip", regret_accumulation_mode="cumulative",
                   regret_positive_weight=0, device="cpu")
    first = run_neural_cfr_plus(spec, iterations=1, traversals_per_player=3,
                                trainer_kwargs=options, run_dir=tmp_path)
    assert first.trainer.iteration == 1
    with pytest.raises(ValueError, match="spec"):
        run_neural_cfr_plus(replace(spec, hand_size=2, hand_size_p2=1), iterations=1,
                           traversals_per_player=3, resume_from=tmp_path)
    resumed = run_neural_cfr_plus(spec, iterations=1, traversals_per_player=3, resume_from=tmp_path)
    assert resumed.trainer.iteration == 2


def test_training_loop_exact_evaluation_does_not_compile_dense():
    from liars_poker.training.deep_cfr_plus import deep_cfr_plus_loop

    spec = GameSpec(2, 2, 1, ("RankHigh",), True, True, 2)
    trainer = trainer_for(spec)
    _, logs, _ = deep_cfr_plus_loop(spec, 1, trainer=trainer, traversals_per_player=3, eval_every=1)
    result = logs["exploitability_series"][0]
    assert result["exploitability"] == pytest.approx(result["p_first"] + result["p_second"] - 1)
    assert np.isfinite(result["current_exploitability"])


@pytest.mark.parametrize("recipe_name", ["cfr_plus_30", "cfr_plus_69"])
def test_recipe_factories_use_the_saved_spec_instead_of_a_global(recipe_name):
    from liars_poker.training import cfr_plus_30, cfr_plus_69

    recipe = {"cfr_plus_30": cfr_plus_30, "cfr_plus_69": cfr_plus_69}[recipe_name]
    spec = replace(recipe.SPEC, hand_size=1, hand_size_p2=3, allow_exact=True)
    config = dict(spec=spec.to_dict(), device="cpu", seed=17, regret_train_steps=1,
                  strategy_train_steps=1, regret_batch_size=16, regret_buffer_capacity=4096,
                  strategy_buffer_capacity=4096, traversal_batch_size=4, action_schedule=[8, 8],
                  call_averaging=False, q_record_limit_per_layer=8)
    fake = SimpleNamespace(regret_buffers=[SimpleNamespace(require_no_overwrite=False)] * 2)
    with patch.object(recipe, "DeepCFRPlusTrainer", return_value=fake) as factory:
        assert recipe.make_trainer(config) is fake
    assert factory.call_args.args[0] == spec
    assert factory.call_args.kwargs["device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is required")
@pytest.mark.parametrize("sizes", [(1, 3), (3, 1)])
@pytest.mark.parametrize("allow_exact", [False, True])
def test_asymmetric_cuda_aggregate_and_posterior_traversal(sizes, allow_exact):
    spec = GameSpec(4, 4, sizes[0], ("RankHigh", "Pair", "TwoPair", "Trips"),
                    True, allow_exact, sizes[1])
    trainer = trainer_for(spec, device="cuda", call_averaging=True)
    for _ in range(2):
        row = trainer.run_iteration(traversals_per_player=(4, 6))
        assert np.isfinite(row["regret_loss"]).all()
        assert all(count > 0 for count in row["visited_infosets"])
