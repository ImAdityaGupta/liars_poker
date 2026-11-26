import pytest
import torch
from tests.test_pbs_sog import toy
from tests.test_pbs_last_claim_game import enumeration
from scripts.pbs_last_claim_range import RangeLastClaimGame


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_range_game_matches_tree_values_derivatives_and_terminal_mass(actor):
    d, t, _, _ = toy()
    joint = d * d.new_tensor([[1., 4., 2.], [3., .2, 5.], [1., 2., 1.]])
    game = RangeLastClaimGame(d, t, joint, last=0, actor=actor)
    torch.manual_seed(213)
    p = torch.rand_like(game.uniform()) * game.legal[None, :, None]
    p /= p.sum(-1, keepdim=True)
    expected = d.new_tensor([[enumeration(p, t, i, j, 1, actor) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(game.evaluate(p)[actor, 1], expected)
    grad, mass, reach = game.derivatives(p)
    torch.testing.assert_close(reach[actor, 1], game.initial_joint)
    assert reach[:, :1].abs().max() == 0
    for seat, state, hand, action in [(actor, 1, 1, 0), (actor, 1, 0, 2), (1-actor, 2, 2, 3)]:
        plus, minus, eps = p.clone(), p.clone(), 1e-6
        plus[seat, state, hand, action] += eps
        minus[seat, state, hand, action] -= eps
        change = ((game.evaluate(plus)[actor, 1] - game.evaluate(minus)[actor, 1]) * game.initial_joint).sum() / (2*eps)
        torch.testing.assert_close(change, (1-2*seat) * grad[seat, state, hand, action], rtol=1e-8, atol=1e-9)
    diag = game.diagnostics(p)
    assert abs(diag['terminal_probability'] - 1) < 1e-12
    # Verify the reported node deviation is attainable in the tied policy.
    gains = (grad.masked_fill(~game.legal[None, :, None], -torch.inf).max(-1).values - (grad*p).sum(-1)).sum(-1)
    for seat in (0, 1):
        state = int(gains[seat].argmax())
        q = p.clone()
        best = grad[seat, state].masked_fill(~game.legal[state], -torch.inf).argmax(-1)
        q[seat, state].zero_().scatter_(1, best[:, None], 1.)
        change = ((game.evaluate(q)[actor, 1] - expected) * game.initial_joint).sum() * (1-2*seat)
        torch.testing.assert_close(change, gains[seat, state], rtol=1e-9, atol=1e-10)


def test_range_game_rejects_impossible_deals():
    d, t, _, _ = toy()
    with pytest.raises(AssertionError):
        RangeLastClaimGame(d, t, torch.ones_like(d), last=0, actor=0)
