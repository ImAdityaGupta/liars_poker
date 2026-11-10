import torch
from scripts.pbs18_core import game18, Tree
from scripts.pbs55_runtime import TargetEngine
from scripts.pbs_compact_runtime import SharedCompactValue, SharedMassTree, SharedCompactEngine


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(570211)
    d, t, c = (v.double() for v in game18())
    net = SharedCompactValue(d, t, c, width=24).double().eval()
    return d, t, net


@torch.no_grad()
def test_shared_mass_sparse_tiny_and_zero_factors():
    d, t, net = fixture()
    for actor in (0, 1):
        x = torch.rand(5, len(d), dtype=d.dtype)
        y = torch.rand_like(x)
        x[0] = 0
        y[1] = 0
        x[2] *= 1e-25
        y[3] *= 1e-25
        x[4, :5] = 0
        y[4, 5:] = 0
        last = torch.full((len(x),), 8, dtype=torch.long)
        pred = net.nonterminal(last, x, y, actor)
        ref = (pred[0]*(y @ d.T), pred[1]*(x @ d))
        got = net.counterfactual(last, x, y, actor)
        for a, b in zip(ref, got):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-40)


@torch.no_grad()
def test_single_seat_backup_bitwise():
    d, t, net = fixture()
    for actor in (0, 1):
        for shared_calls in (False, True):
            tree = SharedMassTree(d, t, 8, actor, depth=2, shared_calls=shared_calls)
            p = tree.normalize_strategy(torch.rand(3, tree.e, tree.h, dtype=d.dtype))
            x = torch.rand(3, tree.h, dtype=d.dtype)
            y = torch.rand_like(x)
            r = tree.reaches(p, x, y)
            vv, qq = tree.backup(p, r, model=net)
            for seat in (0, 1):
                v, q = tree.backup_seat(p, r, seat, model=net)
                torch.testing.assert_close(v, vv[seat], rtol=0, atol=0)
                torch.testing.assert_close(q, qq[seat], rtol=0, atol=0)


@torch.no_grad()
def test_cfr_trace_targets_reset_and_sampling():
    d, t, net = fixture()
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 8, actor, depth=2)
        tree.uniform = tree.uniform.to(d.dtype)
        ordinary = Tree(d, t, 8, actor, depth=2)
        ordinary.uniform = ordinary.uniform.to(d.dtype)
        for values in (False, True):
            old = TargetEngine(ordinary, net.nonterminal, 3, values, False)
            shared = SharedCompactEngine(tree, net, 3, values, False)
            for cycle in range(2):
                x = torch.rand(2, len(d), dtype=d.dtype)
                y = torch.rand_like(x)
                draws = torch.tensor([7, 39])
                a = old.run(x, y, 64, draws, trace=True)
                b = shared.run(x, y, 64, draws, trace=True)
                torch.testing.assert_close(a['trace'], b['trace'], rtol=1e-6, atol=1e-7)
                torch.testing.assert_close(a['sampled_policy'], b['sampled_policy'], rtol=1e-6, atol=1e-7)
                for u, v in zip(a['values'], b['values']):
                    torch.testing.assert_close(u, v, rtol=1e-6, atol=1e-8)


@torch.no_grad()
def test_shared_engine_no_neural_boundary():
    d, t, net = fixture()
    tree = SharedMassTree(d, t, 16, 1, depth=2)
    tree.uniform = tree.uniform.to(d.dtype)
    x = torch.rand(2, len(d), dtype=d.dtype)
    y = torch.rand_like(x)
    a = TargetEngine(tree, net, 2, True, False).run(x, y, 32, trace=True)
    b = SharedCompactEngine(tree, net, 2, True, False).run(x, y, 32, trace=True)
    torch.testing.assert_close(a['trace'], b['trace'], rtol=0, atol=0)
    for u, v in zip(a['values'], b['values']):
        torch.testing.assert_close(u, v, rtol=0, atol=0)
