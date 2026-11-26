import torch
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference, centered_advantages, tree_advantages


def test_linear_weighted_correction_telescopes():
    generator = torch.Generator().manual_seed(17)
    values = torch.randn(128, 13, generator=generator, dtype=torch.float64)
    previous = torch.zeros(13, dtype=torch.float64)
    total = torch.zeros_like(previous)
    for i, value in enumerate(values):
        total += (i + 1) * linear_cfr_avg_difference(value, previous, i)
        previous = value
    torch.testing.assert_close(total, (128 * 129 / 2) * values[-1], rtol=1e-12, atol=1e-10)


def test_stable_formula_reduces_float32_cancellation():
    generator = torch.Generator().manual_seed(31)
    previous = (torch.rand(10000, generator=generator) + .1) * 1e-6
    value = previous + torch.randn(10000, generator=generator) * 1e-12
    counter = 8191
    exact = value.double() + counter / 2 * (value.double() - previous.double())
    unstable = ((counter + 2) / 2) * value - (counter / 2) * previous
    stable = linear_cfr_avg_difference(value, previous, counter)
    old_error = (unstable.double() - exact).abs().mean()
    new_error = (stable.double() - exact).abs().mean()
    assert new_error < old_error / 100


def test_first_iteration_ignores_previous():
    value = torch.tensor([.2, -.7])
    previous = torch.tensor([5., -4.])
    torch.testing.assert_close(linear_cfr_avg_difference(value, previous, 0), value)


def test_equal_action_values_have_zero_regret_despite_probability_roundoff():
    q=torch.full((4,7,3),.1234567)
    p=torch.full_like(q,1/7)*(1+2*torch.finfo(q.dtype).eps)
    assert not bool(centered_advantages(q,p,1).any())


def test_regret_update_preserves_small_reach_and_ignores_illegal_actions():
    q=torch.tensor([[[0.],[1.],[.2]]],dtype=torch.float64)
    p=torch.tensor([[[0.],[.3],[.7]]],dtype=torch.float64)
    legal=torch.tensor([[[False],[True],[True]]])
    baseline=centered_advantages(q,p,1,legal)
    tiny=centered_advantages(q*1e-25,p,1,legal)
    torch.testing.assert_close(tiny/1e-25,baseline,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(baseline,torch.tensor([[[0.],[.56],[-.24]]],dtype=torch.float64))


def test_packed_and_dense_advantages_agree():
    from scripts.pbs18_core import game18
    from scripts.pbs_compact_runtime import SharedMassTree
    d,t,_=game18();tree=SharedMassTree(d,t,13,0,depth=2,shared_calls=True)
    g=torch.Generator().manual_seed(17)
    q=torch.randn(2,tree.e,tree.h,generator=g)
    p=tree.normalize_strategy(torch.rand(q.shape,generator=g))
    actual=tree_advantages(tree,q,p)
    for node in range(tree.n):
        ids=(tree.parent==node).nonzero().flatten()
        if len(ids):
            expect=centered_advantages(q[:,ids],p[:,ids],1)
            torch.testing.assert_close(actual[:,ids],expect,atol=1e-6,rtol=1e-5)


def test_cancelled_leaf_difference_uses_operand_scale_and_preserves_small_mass():
    value=torch.tensor([1e-12,1e-25],dtype=torch.float64)
    previous=torch.tensor([3e-12,1e-25],dtype=torch.float64)
    result=linear_cfr_avg_difference(value,previous,1,roundoff_zero=True)
    assert result[0]==0
    assert result[1]==value[1]
    scaled=linear_cfr_avg_difference(value*1e-12,previous*1e-12,1,roundoff_zero=True)
    torch.testing.assert_close(scaled/1e-12,result,atol=0,rtol=1e-14)
