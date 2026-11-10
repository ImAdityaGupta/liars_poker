import pytest
import torch
from scripts.pbs18_core import game18, normalize
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_two_action import TwoActionEngine
from scripts.pbs_leaf_refresh import RefreshEngine, RefreshSearch


def fixture(actor=0, last=8):
    torch.manual_seed(31415)
    d, t, c = (v.double() for v in game18())
    net = BoundedCompactValue(d, t, c, width=24).double().eval()
    tree = SharedMassTree(d, t, last, actor, depth=2)
    tree.uniform = tree.uniform.double()
    return tree, net


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_refresh_one_identical_and_reset(actor):
    tree, net = fixture(actor)
    old = TwoActionEngine(tree, net, 2, graph=False)
    new = RefreshEngine(tree, net, 2, graph=False, refresh=1)
    for _ in range(2):
        x, y = normalize(torch.rand_like(old.x)), normalize(torch.rand_like(old.y))
        draws = torch.tensor([7, 29])
        a, b = old.run(x, y, 32, draws, trace=True), new.run(x, y, 32, draws, trace=True)
        for key in ('trace', 'sampled_policy'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for av, bv in zip(a['values'], b['values']):
            torch.testing.assert_close(av, bv, rtol=0, atol=0)
    assert RefreshSearch(tree.d, tree.t, net, refresh=1).engine_type is TwoActionEngine


@pytest.mark.parametrize('actor', [0, 1])
@pytest.mark.parametrize('refresh', [4, 8])
@torch.no_grad()
def test_schedule_and_private_draws(actor, refresh):
    tree, net = fixture(actor)
    e = RefreshEngine(tree, net, 2, values=False, graph=False, refresh=refresh)
    calls = []
    hook = net.trunk.register_forward_hook(lambda *args: calls.append(1))
    x, y = normalize(torch.rand_like(e.x)), normalize(torch.rand_like(e.y))
    draws = torch.tensor([3, 17])
    result = e.run(x, y, 19, draws, trace=True)
    assert len(calls) == 2*((19-1)//refresh+1)
    trace = result['trace'].reshape(19, 2, tree.e, tree.h)
    torch.testing.assert_close(result['sampled_policy'], trace[draws-1, torch.arange(2)], rtol=0, atol=0)
    hook.remove()
    repeated = e.run(x, y, 19, draws, trace=True)
    torch.testing.assert_close(result['trace'], repeated['trace'], rtol=0, atol=0)


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_stale_logits_fresh_masses_bounds_and_zero_sum(actor):
    tree, net = fixture(actor)
    e = RefreshEngine(tree, net, 2, values=False, graph=False)
    shape = (len(e.leaf_last), tree.h)
    x, y = torch.rand(shape, dtype=torch.double), torch.rand(shape, dtype=torch.double)
    e.leaf_values((x, y), 0)
    cache = e.raw_cache[0].clone()
    e.refresh_now = False
    x = torch.rand_like(x); y = torch.rand_like(y)
    x[0].zero_(); y[1].zero_(); x[2] *= 1e-24; y[2] *= 1e-24
    v0, v1 = e.leaf_values((x, y), 0)
    torch.testing.assert_close(cache, e.raw_cache[0], rtol=0, atol=0)
    # Conditional bounds multiplied by CURRENT compatible opponent mass.
    assert bool((v0.abs() <= y@tree.d.T+1e-14).all())
    assert bool((v1.abs() <= x@tree.d+1e-14).all())
    torch.testing.assert_close((x*v0).sum(-1)+(y*v1).sum(-1), torch.zeros(len(x), dtype=x.dtype), atol=2e-14, rtol=0)
    assert v0[1].count_nonzero() == 0 and v1[0].count_nonzero() == 0
    scaled = e.leaf_values((x*.25, y*.125), 0)
    torch.testing.assert_close(scaled[0], v0*.125, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(scaled[1], v1*.25, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_exact_calls_never_cached(actor):
    tree, net = fixture(actor)
    e = RefreshEngine(tree, net, 2, values=False, graph=False)
    e.x.uniform_(); e.y.uniform_(); e.reset(); e.backup()
    e.refresh_now = False
    e.x.uniform_(); e.y.uniform_()
    q0, q1, _ = e.backup()
    x, y = (e.x, e.y) if actor == 0 else (e.y, e.x)
    torch.testing.assert_close(q0[:, 0], y@e.call.T)
    expected = -torch.einsum('nij,bni->bnj', e.u, x[:, None]*e.p0[:, 1:])
    torch.testing.assert_close(q1[:, :, 0], expected)


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_averaged_training_target_uses_linear_weights_and_fresh_final_backup(actor):
    tree, net = fixture(actor)
    engine = RefreshEngine(tree, net, 2, values=True, graph=False, refresh=4)
    x, y = normalize(torch.rand_like(engine.x)), normalize(torch.rand_like(engine.y))
    # Observe the actual alternating game backups entering the target sum.
    observed = []
    original = engine.backup
    def capture(need=None):
        result = original(need)
        if need is None:
            observed.append((float(engine.counter), tuple(v.clone() for v in result[2]), engine.refresh_now))
        return result
    engine.backup = capture
    output = engine.run(x, y, 11)
    assert [weight for weight, _, _ in observed] == list(range(12))
    assert observed[-1][2] is True
    for seat in (0, 1):
        expected = sum(weight*v[seat]/engine.root_mass[seat] for weight, v, _ in observed)/66
        torch.testing.assert_close(output['values'][seat], expected, rtol=1e-13, atol=1e-14)
