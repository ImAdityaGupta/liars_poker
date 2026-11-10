"""Ordered game identity, dealing, and backwards-compatible policy storage."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import pickle

import pytest

from liars_poker import CALL, EXACT, Env, GameSpec, InfoSet, RandomPolicy, TabularPolicy
from liars_poker.core import env_hash, generate_deck, possible_starting_hands
from liars_poker.env import rules_for_spec, resolve_terminal_winner
from liars_poker.policies.commit_once import CommitOnceMixture
from liars_poker.policies.neural import InfosetEncoder, NeuralPolicy
from liars_poker.policies.neural_q import NeuralQPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.policies.action_conditioned import ActionConditionedPolicy, ActionConditionedQPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy
from liars_poker.serialization import load_policy, save_policy


def test_symmetric_identity_is_unchanged():
    legacy = dict(ranks=4, suits=4, hand_size=2,
                  claim_kinds=["RankHigh", "Pair", "TwoPair", "Trips"], suit_symmetry=True)
    spec = GameSpec.from_dict(legacy)
    explicit = replace(spec, hand_size_p2=2)
    assert explicit == spec
    assert hash(explicit) == hash(spec)
    assert explicit.hand_size_p2 is None
    assert spec.hand_sizes == (2, 2)
    assert spec.total_cards == 4
    assert explicit.to_dict() == legacy
    assert spec.to_json() == json.dumps(legacy, sort_keys=True)
    assert env_hash(spec) == hashlib.sha1(spec.to_json().encode()).hexdigest()[:12]
    assert spec.to_short_str() == "r4_s4_h2_hp2pt_ss"
    assert rules_for_spec(explicit) is rules_for_spec(spec)


@pytest.mark.parametrize("allow_exact", [False, True])
def test_ordered_identity_and_old_pickle_states(allow_exact):
    spec = GameSpec(4, 4, 1, ("RankHigh", "Pair"), True, allow_exact, 3)
    reversed_spec = replace(spec, hand_size=3, hand_size_p2=1)
    assert spec.hand_sizes == (1, 3)
    assert reversed_spec.hand_sizes == (3, 1)
    assert env_hash(spec) != env_hash(reversed_spec)
    assert "_h1-3_" in spec.to_short_str()
    assert GameSpec.from_dict(spec.to_dict()) == spec
    assert pickle.loads(pickle.dumps(spec)) == spec
    for length in (5, 6):
        legacy = GameSpec.__new__(GameSpec)
        legacy.__setstate__([4, 4, 2, ("RankHigh", "Pair"), True, allow_exact][:length])
        assert legacy.hand_sizes == (2, 2)
        assert legacy.allow_exact == (allow_exact if length == 6 else False)


@pytest.mark.parametrize("first,second", [(0, 2), (2, 0), (-1, 2), (2, -1), (True, 2),
                                          (2, False), (1.5, 2), (2, 1.5), (3, 4)])
def test_invalid_allocations_rejected(first, second):
    with pytest.raises(ValueError):
        GameSpec(3, 2, first, hand_size_p2=second)


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1), (2, 2)])
@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_dealing_sizes_blockers_and_explicit_deals(sizes, symmetry, fast):
    spec = GameSpec(3, 2, sizes[0], suit_symmetry=symmetry, hand_size_p2=sizes[1])
    env = Env(spec)
    reset = env.reset_fast if fast else env.reset
    deck = Counter(generate_deck(spec))
    for seed in range(40):
        reset(seed=seed)
        hands = env._p1_hand, env._p2_hand
        assert tuple(map(len, hands)) == sizes
        assert not Counter(hands[0] + hands[1]) - deck
        assert env._to_play == 0
        reset(hands=hands)
        assert (env._p1_hand, env._p2_hand) == hands
    with pytest.raises(ValueError, match="hand sizes"):
        reset(hands=((), ()))
    bad_card = next(iter(deck))
    with pytest.raises(ValueError, match="availability"):
        reset(hands=((bad_card,) * sizes[0], (bad_card,) * sizes[1]))
    with pytest.raises(ValueError, match="availability"):
        reset(hands=((-1,) * sizes[0], (-1,) * sizes[1]))


def test_hand_enumeration_requires_seat_only_for_asymmetric_games():
    spec = GameSpec(4, 4, 1, suit_symmetry=True, hand_size_p2=3)
    assert len(possible_starting_hands(spec, 0)) == 4
    assert len(possible_starting_hands(spec, 1)) == 20
    with pytest.raises(ValueError, match="player id"):
        possible_starting_hands(spec)
    with pytest.raises(ValueError, match="Player id"):
        possible_starting_hands(spec, 2)
    symmetric = replace(spec, hand_size_p2=1)
    assert possible_starting_hands(symmetric) == possible_starting_hands(symmetric, 1)


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1)])
def test_claim_ids_and_input_width_do_not_change(sizes):
    original = GameSpec(4, 4, 2, ("RankHigh", "Pair", "TwoPair", "Trips"), True)
    asymmetric = replace(original, hand_size=sizes[0], hand_size_p2=sizes[1])
    assert rules_for_spec(original).claims == rules_for_spec(asymmetric).claims
    assert InfosetEncoder(original).input_dim == InfosetEncoder(asymmetric).input_dim == 22
    encoder = InfosetEncoder(asymmetric)
    for pid in (0, 1):
        hand = possible_starting_hands(asymmetric, pid)[0]
        assert encoder.encode(hand, ())[:4].sum() == sizes[pid]


def test_claim_possibility_uses_combined_hands():
    spec = GameSpec(3, 4, 1, ("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
                    True, True, 4)
    rules = rules_for_spec(spec)
    full_house = rules.parse_action("FullHouse:3,1")
    assert rules._claim_possible(full_house)
    assert resolve_terminal_winner(spec, (full_house, EXACT), (3,), (1, 1, 3, 3)) == "P2"
    assert resolve_terminal_winner(spec, (full_house, CALL), (3,), (1, 1, 3, 3)) == "P1"
    smaller = replace(spec, hand_size_p2=3)
    assert not rules_for_spec(smaller)._claim_possible(full_house)


@pytest.mark.parametrize("allow_exact", [False, True])
@pytest.mark.parametrize("factory", [RandomPolicy, TabularPolicy, NeuralPolicy, NeuralQPolicy,
                                     NeuralRegretMatchingPolicy, ActionConditionedPolicy,
                                     ActionConditionedQPolicy])
def test_policy_roundtrip_preserves_ordered_spec(tmp_path, allow_exact, factory):
    spec = GameSpec(3, 2, 1, ("RankHigh", "Pair"), True, allow_exact, 2)
    neural = factory not in (RandomPolicy, TabularPolicy)
    if factory in (ActionConditionedPolicy, ActionConditionedQPolicy):
        policy = factory(spec, state_hidden_sizes=(8,), action_hidden_sizes=(4,), embedding_dim=4)
    else:
        policy = factory(spec, hidden_sizes=(8,)) if neural else factory()
    policy.bind_rules(rules_for_spec(spec))
    save_policy(policy, str(tmp_path))
    restored, restored_spec = load_policy(str(tmp_path))
    assert restored_spec == spec
    assert json.loads((tmp_path / "metadata.json").read_text())["format_version"] == 3
    for infoset in (InfoSet(0, (1,), ()), InfoSet(1, (2, 3), (0,))):
        assert restored.action_probs(infoset) == policy.action_probs(infoset)
    if neural:
        with pytest.raises(ValueError, match="spec"):
            restored.bind_rules(rules_for_spec(replace(spec, hand_size=2, hand_size_p2=1)))


def test_mixture_materializes_only_valid_hand_sizes():
    spec = GameSpec(2, 2, 1, ("RankHigh",), True, hand_size_p2=2)
    mixture = CommitOnceMixture([RandomPolicy(), RandomPolicy()], [0.4, 0.6])
    mixture.bind_rules(rules_for_spec(spec))
    tabular = mixture.to_tabular()
    assert tabular.probs
    for infoset in tabular.probs:
        assert len(infoset.hand) == spec.hand_size_for(infoset.pid)
        assert tabular.action_probs(infoset) == mixture.prob_dist_at_infoset(infoset)


def test_unsupported_dense_and_optional_feature_paths_fail_clearly():
    spec = GameSpec(3, 2, 1, suit_symmetry=True, hand_size_p2=2)
    with pytest.raises(ValueError, match="asymmetric"):
        DenseTabularPolicy(spec)
    with pytest.raises(ValueError, match="Claim-probability"):
        InfosetEncoder(spec, claim_probability_features=True)
