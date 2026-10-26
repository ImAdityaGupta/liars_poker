import hashlib
import json
import pickle
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
import torch

from liars_poker import CALL, EXACT, Env, GameSpec, InfoSet, RandomPolicy, TabularPolicy
from liars_poker.core import env_hash, generate_deck
from liars_poker.env import resolve_call_winner, resolve_terminal_winner, rules_for_spec
from liars_poker.infoset import NO_CLAIM
from liars_poker.policies.neural import NeuralPolicy, compile_neural_to_dense
from liars_poker.policies.tabular_dense import DenseTabularPolicy, _history_to_hid
from liars_poker.serialization import load_policy, save_policy


def small_spec(allow_exact=True):
    return GameSpec(3, 2, 1, ("RankHigh", "Pair"), True, allow_exact)


def test_legacy_spec_identity_and_pickle():
    spec = small_spec(False)
    legacy = {"ranks": 3, "suits": 2, "hand_size": 1,
              "claim_kinds": ["RankHigh", "Pair"], "suit_symmetry": True}
    encoded = json.dumps(legacy, sort_keys=True)
    assert spec.to_json() == encoded
    assert env_hash(spec) == hashlib.sha1(encoded.encode()).hexdigest()[:12]
    assert spec.to_short_str() == "r3_s2_h1_hp_ss"
    assert GameSpec.from_dict(legacy) == spec
    restored = GameSpec.__new__(GameSpec)
    restored.__setstate__([3, 2, 1, ("RankHigh", "Pair"), True])
    assert restored == spec
    for candidate in (spec, replace(spec, allow_exact=True)):
        assert pickle.loads(pickle.dumps(candidate)) == candidate
        assert GameSpec.from_dict(candidate.to_dict()) == candidate
    assert env_hash(spec) != env_hash(replace(spec, allow_exact=True))
    assert rules_for_spec(spec) is not rules_for_spec(replace(spec, allow_exact=True))


def test_claims_history_and_existing_columns_are_unchanged():
    original = rules_for_spec(small_spec(False))
    extended = rules_for_spec(small_spec())
    assert original.claims == extended.claims
    assert extended.action_count == original.action_count + 1
    for action in (CALL, *range(len(original.claims))):
        assert original.action_column(action) == extended.action_column(action)
        assert extended.column_action(extended.action_column(action)) == action
    assert extended.action_column(EXACT) == len(extended.claims) + 1
    assert extended.column_action(extended.action_column(EXACT)) == EXACT
    assert extended.legal_actions_from_last(None) == original.legal_actions_from_last(None)
    assert EXACT not in extended.legal_actions_from_last(None)
    for claim in range(len(original.claims)):
        assert extended.legal_actions_from_last(claim) == (CALL, EXACT) + tuple(
            action for action in original.legal_actions_from_last(claim) if action != CALL)
    assert InfoSet.last_claim_idx((0, 2, EXACT)) == 2
    assert InfoSet.last_claim_idx((0, 2, CALL)) == 2
    assert InfoSet.last_claim_idx(()) == NO_CLAIM
    assert _history_to_hid((0, 2), len(original.claims)) == 5
    for terminal in (CALL, EXACT):
        assert extended.legal_actions_for(InfoSet(0, (1,), (0, terminal))) == ()
        with pytest.raises(ValueError):
            _history_to_hid((0, terminal), len(original.claims))
    with pytest.raises(ValueError):
        original.action_column(EXACT)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("prefix", [(0,), (0, 1)])
@pytest.mark.parametrize("terminal", [CALL, EXACT])
def test_gameplay_terminal_outcomes_and_no_moves_after_end(fast, prefix, terminal):
    spec = GameSpec(3, 2, 1, ("RankHigh",), True, True)
    env = Env(spec)
    env.reset(hands=((1,), (2,)))
    step = env.step_fast if fast else env.step
    with pytest.raises(ValueError):
        step(EXACT)
    with pytest.raises(ValueError):
        step(CALL)
    for claim in prefix:
        step(claim)
    actor = len(prefix) % 2
    actor_wins = terminal == EXACT and prefix[-1] == 1
    expected = actor if actor_wins else 1 - actor
    step(terminal)
    assert env._winner == expected
    assert env._done
    assert env.legal_actions() == []
    assert env._history_tuple == prefix + (terminal,)
    assert env.observation_for("P1")["winner"] == ("P1" if expected == 0 else "P2")
    with pytest.raises(RuntimeError):
        step(terminal)


@pytest.mark.parametrize("kind,label,hands", [
    ("RankHigh", "RankHigh:3", ((1,), (3,))),
    ("Pair", "Pair:3", ((3,), (3,))),
    ("TwoPair", "TwoPair:3,1", ((1, 3), (1, 3))),
    ("Trips", "Trips:3", ((3, 3), (1, 3))),
    ("FullHouse", "FullHouse:3,1", ((1, 3, 3), (1, 2, 3))),
    ("Quads", "Quads:3", ((3, 3), (3, 3))),
])
def test_exact_all_claim_families(kind, label, hands):
    spec = GameSpec(3, 4, len(hands[0]), (kind,), True, True)
    rules = rules_for_spec(spec)
    claim = rules.parse_action(label)
    assert resolve_terminal_winner(spec, (claim, EXACT), *hands) == "P2"
    assert resolve_call_winner(spec, (claim, CALL), *hands) == "P1"


def test_exact_means_highest_enabled_claim_not_exact_multiplicity():
    spec = GameSpec(3, 4, 2, ("RankHigh", "Pair"), True, True)
    rules = rules_for_spec(spec)
    first_pair = rules.parse_action("Pair:1")
    assert resolve_terminal_winner(spec, (first_pair, EXACT), (1, 3), (1, 3)) == "P1"
    highest_pair = rules.parse_action("Pair:3")
    assert resolve_terminal_winner(spec, (highest_pair, EXACT), (3, 3), (1, 3)) == "P2"
    with_trips = replace(spec, claim_kinds=("RankHigh", "Pair", "Trips"))
    assert resolve_terminal_winner(with_trips, (highest_pair, EXACT), (3, 3), (1, 3)) == "P1"
    assert resolve_terminal_winner(spec, (highest_pair, EXACT), (1, 1), (1, 2)) == "P1"
    custom = replace(spec, claim_kinds=("Pair", "RankHigh"))
    claim = rules_for_spec(custom).parse_action("RankHigh:3")
    assert resolve_terminal_winner(custom, (claim, EXACT), (3, 3), (1, 3)) == "P2"


def test_disabled_and_invalid_terminal_actions():
    rules = rules_for_spec(small_spec())
    assert rules.parse_action(" exact ") == EXACT
    assert rules.render_action(EXACT) == "EXACT"
    with pytest.raises(ValueError):
        rules.parse_action("EXACT", rules.legal_actions_from_last(None))
    for history in ((EXACT,), (CALL,), (0, CALL, EXACT), (0,)):
        with pytest.raises(ValueError):
            resolve_terminal_winner(small_spec(), history, (1,), (2,))
    with pytest.raises(ValueError):
        resolve_terminal_winner(small_spec(False), (0, EXACT), (1,), (2,))
    with pytest.raises(ValueError):
        resolve_call_winner(small_spec(), (0, EXACT), (1,), (2,))
    with pytest.raises(ValueError):
        rules_for_spec(small_spec(False)).parse_action("EXACT")


@pytest.mark.parametrize("allow_exact", [False, True])
@pytest.mark.parametrize("factory", [RandomPolicy, TabularPolicy, DenseTabularPolicy, NeuralPolicy])
def test_playable_policy_roundtrip(tmp_path, allow_exact, factory):
    spec = small_spec(allow_exact)
    if factory is NeuralPolicy:
        policy = factory(spec, hidden_sizes=(8,))
    elif factory is DenseTabularPolicy:
        policy = factory(spec)
    else:
        policy = factory()
    policy.bind_rules(rules_for_spec(spec))
    states = [InfoSet(0, (1,), ()), InfoSet(1, (2,), (0,)), InfoSet(0, (3,), (0, 5))]
    if factory is TabularPolicy:
        policy.set(states[1], {EXACT if allow_exact else CALL: 1.0})
    save_policy(policy, str(tmp_path))
    restored, restored_spec = load_policy(str(tmp_path))
    assert restored_spec == spec
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["format_version"] == (2 if allow_exact else 1)
    for state in states:
        assert restored.action_probs(state) == policy.action_probs(state)
        assert set(restored.action_probs(state)) == set(rules_for_spec(spec).legal_actions_for(state))
    if factory is NeuralPolicy:
        dense = compile_neural_to_dense(restored)
        for state in states:
            np.testing.assert_allclose(list(dense.action_probs(state).values()),
                                       list(restored.action_probs(state).values()), atol=1e-7)


def test_fixed_spec_policies_cannot_silently_switch_games():
    for policy in (NeuralPolicy(small_spec(False), hidden_sizes=(8,)),
                   DenseTabularPolicy(small_spec(False))):
        with pytest.raises(ValueError, match="spec"):
            policy.bind_rules(rules_for_spec(small_spec()))


@pytest.mark.parametrize("allow_exact", [False, True])
def test_neural_policy_types_and_mixture_roundtrip(tmp_path, allow_exact):
    from liars_poker.policies.action_conditioned import (
        ActionConditionedPolicy, ActionConditionedQPolicy, ActionFeatureEncoder)
    from liars_poker.policies.neural_q import NeuralQPolicy
    from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
    from liars_poker.policies.commit_once import CommitOnceMixture

    spec = small_spec(allow_exact)
    policies = [NeuralQPolicy(spec, hidden_sizes=(8,)),
                NeuralRegretMatchingPolicy(spec, hidden_sizes=(8,))]
    for policy_class in (ActionConditionedPolicy, ActionConditionedQPolicy):
        policies.append(policy_class(spec, state_hidden_sizes=(8,),
                                     action_hidden_sizes=(4,), embedding_dim=4))
    policies.append(CommitOnceMixture([policies[0], policies[1]], [.25, .75]))
    states = [InfoSet(0, (1,), ()), InfoSet(1, (2,), (0,)), InfoSet(0, (3,), (0, 5))]
    for index, policy in enumerate(policies):
        policy.bind_rules(rules_for_spec(spec))
        save_policy(policy, str(tmp_path / str(index)))
        restored, restored_spec = load_policy(str(tmp_path / str(index)))
        assert restored_spec == spec
        for state in states:
            assert restored.prob_dist_at_infoset(state) == pytest.approx(policy.prob_dist_at_infoset(state))
            assert set(restored.prob_dist_at_infoset(state)) <= set(rules_for_spec(spec).legal_actions_for(state))
    features = ActionFeatureEncoder(spec).features
    if allow_exact:
        assert features[-1, -1] == 1
        assert features[0, -1] == 0
        assert features[-1, 0] == 0


def test_legacy_and_exact_features_only_add_terminal_output():
    from liars_poker.policies.neural import InfosetEncoder
    from liars_poker.policies.action_conditioned import ActionFeatureEncoder

    original, extended = small_spec(False), small_spec(True)
    for extra_features in (False, True):
        old_encoder = InfosetEncoder(original, claim_probability_features=extra_features)
        new_encoder = InfosetEncoder(extended, claim_probability_features=extra_features)
        assert old_encoder.input_dim == new_encoder.input_dim
        np.testing.assert_array_equal(old_encoder.encode((1,), (0, 2)),
                                      new_encoder.encode((1,), (0, 2)))
    np.testing.assert_array_equal(ActionFeatureEncoder(original).features,
                                  ActionFeatureEncoder(extended).features[:-1, :-1])
