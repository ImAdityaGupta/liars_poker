import torch
from scripts.pbs18_core import game18, Tree
from scripts.pbs30_runtime import FastValue
from scripts.pbs55_runtime import TargetEngine, game55
from scripts.pbs_value_speed import CompactValue, FactoredLeafCache, CachedTargetEngine, CompactTargetEngine


def setup():
    torch.set_num_threads(1); torch.manual_seed(143)
    d, t, c = (v.double() for v in game18())
    net = FastValue(d, t, c, width=24).double().eval()
    return d, t, c, net


@torch.no_grad()
def test_factored_values_sparse_ranges_both_actors():
    d, t, c, net = setup()
    for actor in (0, 1):
        tree = Tree(d, t, 6, actor, depth=2)
        p = tree.normalize_strategy(torch.rand(3, tree.e, tree.h, dtype=d.dtype))
        x = torch.rand(3, tree.h, dtype=d.dtype); x[:, :4] = 0
        y = torch.rand_like(x); y[0] = 0
        r = tree.reaches(p, x, y)
        cache = FactoredLeafCache(tree, net, 3)
        for s in (0, 1): cache.update(r, s)
        ids = tree.boundary
        reference = net(tree.lasts[ids].expand(3, -1).reshape(-1),
                        r[0][:, ids].reshape(-1, tree.h), r[1][:, ids].reshape(-1, tree.h), actor)
        for a, b in zip(cache.predictions(), reference):
            torch.testing.assert_close(a.flatten(0, 1), b, rtol=1e-11, atol=1e-11)
        # An opponent update leaves own factors equal, even though posteriors change.
        for changed in (0, 1, 0):
            ix = (tree.actors[tree.parent] == changed).nonzero().flatten()
            p[:, ix] = tree.normalize_strategy(torch.rand_like(p))[:, ix]
            r = tree.reaches(p, x, y)
            cache.update(r, changed)
            ref_v, ref_q = tree.backup(p, r, model=net)
            got_v, got_q = tree.backup(p, r, leaf_values=cache.counterfactual(r))
            for a, b in zip(ref_v+ref_q, got_v+got_q):
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)


@torch.no_grad()
def test_cached_cfr_iterates_targets_and_reset():
    d, t, c, net = setup()
    for actor in (0, 1):
        tree = Tree(d, t, 8, actor, depth=2)
        tree.uniform = tree.uniform.to(d.dtype)
        x = torch.rand(2, tree.h, dtype=d.dtype); y = torch.rand_like(x)
        base = TargetEngine(tree, net, 2, True, False)
        cached = CachedTargetEngine(tree, net, 2, True, False)
        for n in range(2):
            x = x.roll(1, 1); y = y.roll(2, 1)
            ref = base.run(x, y, 64, torch.tensor([17, 64]), trace=True)
            got = cached.run(x, y, 64, torch.tensor([17, 64]), trace=True)
            torch.testing.assert_close(ref['trace'], got['trace'], rtol=1e-6, atol=1e-7)
            for a, b in zip(ref['values'], got['values']):
                torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-8)


@torch.no_grad()
def test_compact_summary_and_terminal_values():
    d, t, c = game55()
    net = CompactValue(d, t, c, width=16)
    assert net.input_size == 616
    x = torch.rand(4, 246); y = torch.rand_like(x)
    last = torch.tensor([0, 20, 40, 68]); actor = torch.tensor([0, 1, 0, 1])
    f, xx, yy, swap = net.features(last, x, y, actor)
    assert f.shape == (4, 616) and bool(torch.isfinite(f).all())
    m0, m1 = net.marginals(xx, yy)
    for i in range(4):
        expected = (m0[i, :, None]*net.hand_summary).sum(0)
        torch.testing.assert_close(f[i, 562:589], expected)
    original = FastValue(d, t, c, width=16)
    for a, b in zip(net(last, x, y, actor), original(last, x, y, actor)):
        torch.testing.assert_close(a[-1], b[-1])
    for a, b in zip(net(last[:3], x[:3], y[:3], actor[:3]),
                    net.nonterminal(last[:3], x[:3], y[:3], actor[:3])):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.no_grad()
def test_compact_boundary_engine_bitwise():
    torch.set_num_threads(1); torch.manual_seed(92)
    d, t, c = game18(); net = CompactValue(d, t, c, width=24).eval()
    for actor in (0, 1):
        tree = Tree(d, t, 8, actor, depth=2)
        x = torch.rand(3, len(d)); y = torch.rand_like(x)
        ref = TargetEngine(tree, net, 3, True, False).run(x, y, 64, trace=True)
        got = CompactTargetEngine(tree, net, 3, True, False).run(x, y, 64, trace=True)
        torch.testing.assert_close(ref['trace'], got['trace'], rtol=0, atol=0)
        for a, b in zip(ref['values'], got['values']):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
