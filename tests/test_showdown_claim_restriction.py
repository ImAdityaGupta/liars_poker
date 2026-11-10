import numpy as np
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator
from scripts.analyze_showdown_claim_restriction import RestrictedEvaluator


def test_masks_and_unrestricted_attacker():
    torch.set_num_threads(1)
    p = NeuralPolicy(GameSpec(4, 4, 2, ('RankHigh', 'Pair', 'TwoPair', 'Trips'), True), hidden_sizes=(8,))
    e = RestrictedEvaluator(p)
    e.case, e.start_depth = 'nearest4', 2
    h = torch.zeros((2, e.k)); h[1, :2] = 1
    original = TensorD1Evaluator.probabilities(e, h, 0)
    projected = e.probabilities(h, 0)
    torch.testing.assert_close(original[0], projected[0])
    torch.testing.assert_close(projected.sum(-1), torch.ones_like(projected.sum(-1)))
    assert not projected[1, :, 7:].any()
    assert e.legal[2, 7:].any()  # removed defender actions still available to attacker
    assert all((mask <= e.legal).all() for mask in e.candidates.values())
    zero = torch.zeros_like(original)
    assert torch.isfinite(e.project(zero, h, e.case)).all()

    class Wrapper:
        spec = p.spec
        def probabilities_for_hid(self, hid):
            row = torch.tensor([[(hid >> i) & 1 for i in range(e.k)]], dtype=torch.float32)
            return e.probabilities(row, hid.bit_count() % 2)[0].numpy()
    reference = LimitedBestResponse(Wrapper(), depth=1)
    hid, seat = 3, 0
    hands = np.arange(reference.hand_counts[seat])
    belief = reference.blockers_by_player[seat] * reference._reach(hid, seat)[None]
    mass = belief.sum(1, keepdims=True)
    belief /= mass
    history = torch.tensor([[(hid >> i) & 1 for i in range(e.k)]] * len(hands), dtype=torch.float32)
    got = e.action_values(history, torch.tensor(hands), torch.tensor(belief), seat).numpy()
    actions = reference._actions(hid)
    expected = np.array([[reference._win(hid, int(hand), seat, seat, reference._reach(hid, seat))
        if action == CALL else reference._next_opponent(hid | (1 << action), int(hand), seat, 1, planning=True)
        for action in actions] for hand in hands])
    cols = [reference.rules.action_column(action) for action in actions]
    np.testing.assert_allclose(got[:, cols], expected / mass, atol=1e-6)


def test_unmodified_games_match_production():
    torch.set_num_threads(1)
    p = NeuralPolicy(GameSpec(3, 4, 2, ('RankHigh', 'Pair', 'Trips'), True), hidden_sizes=(8,))
    a, b = RestrictedEvaluator(p), TensorD1Evaluator(p)
    x = a.sample_scores(games=64, seed=17, trajectory_batch_size=32)
    y = b.sample_scores(games=64, seed=17, trajectory_batch_size=32)
    np.testing.assert_allclose(x, y, atol=2e-7)
    a.collect = True
    a.sample_scores(games=64, seed=17, trajectory_batch_size=32)
    assert a.coverage['0:0']['decisions'] == 64
    assert sum(r['decisions'] for r in a.coverage.values()) > 64
