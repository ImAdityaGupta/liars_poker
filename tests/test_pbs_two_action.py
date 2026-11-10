import pytest
import torch
from scripts.pbs18_core import game18
from scripts.pbs_compact_runtime import SharedCompactValue, SharedMassTree, SharedCompactEngine
from scripts.pbs_two_action import TwoActionEngine, hybrid_proposal


def fixture(last, actor, batch=3):
    torch.manual_seed(2711)
    d, t, c = (v.double() for v in game18())
    net = SharedCompactValue(d, t, c, width=24).double().eval()
    tree = SharedMassTree(d, t, last, actor, depth=2)
    tree.uniform = tree.uniform.double()
    return tree, net, TwoActionEngine(tree, net, batch, graph=False)


@pytest.mark.parametrize('actor', [0, 1])
@pytest.mark.parametrize('last', [-1, 8, 15, 16, 17])
@torch.no_grad()
def test_direct_backup(last, actor):
    tree, net, engine = fixture(last, actor)
    p = tree.normalize_strategy(torch.rand(3, tree.e, tree.h, dtype=torch.double))
    x, y = torch.rand_like(engine.x), torch.rand_like(engine.y)
    x[0, :3] = 0; y[1, :2] = 0
    x[2] *= 1e-24; y[2] *= 1e-24
    engine.x.copy_(x); engine.y.copy_(y)
    p0, p1 = engine.unpack(p); engine.p0.copy_(p0); engine.p1.copy_(p1)
    torch.testing.assert_close(engine.pack(p0, p1), p, rtol=0, atol=0)
    q0, q1, v = engine.backup()
    original, q = tree.backup(p, tree.reaches(p, x, y), model=net)
    for s in (0, 1): torch.testing.assert_close(v[s], original[s][:, 0], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(q0[:, engine.root_cols], q[actor][:, engine.root_edges], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(q1[:, engine.reply_i, engine.reply_j], q[1-actor][:, engine.reply_edges], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('actor', [0, 1])
@torch.no_grad()
def test_cfr_trace_and_reset(actor):
    tree, net, engine = fixture(8, actor)
    old = SharedCompactEngine(tree, net, 3, graph=False)
    for cycle in range(2):
        x, y = torch.rand(2, tree.h, dtype=torch.double), torch.rand(2, tree.h, dtype=torch.double)
        draws = torch.tensor([7, 29])
        a = old.run(x, y, 32, draws, trace=True)
        b = engine.run(x, y, 32, draws, trace=True)
        torch.testing.assert_close(a['trace'], b['trace'], rtol=1e-6, atol=2e-7)
        for av, bv in zip(a['values'], b['values']): torch.testing.assert_close(av, bv, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(b['sampled_policy'], b['trace'].reshape(32, 2, tree.e, tree.h)[draws-1, torch.arange(2)], rtol=0, atol=0)


@torch.no_grad()
def test_seed_uses_counterfactual_regrets_and_resets():
    tree, net, engine = fixture(8, 0)
    engine.x.uniform_(); engine.y.uniform_(); engine.reset()
    proposal = tree.normalize_strategy(torch.rand(3, tree.e, tree.h, dtype=torch.double))
    p0, p1 = engine.unpack(proposal); engine.p0.copy_(p0); engine.p1.copy_(p1)
    q0, q1, v = engine.backup()
    r0 = 15*(q0-v[0][:, None]); r1 = 15*(q1-(q1*p1).sum(2, keepdim=True))
    engine.reset(); engine.seed(proposal, 15, mode='deviation')
    torch.testing.assert_close(engine.reg0, r0.clamp_min(0)*engine.legal0)
    torch.testing.assert_close(engine.reg1, r1.clamp_min(0)*engine.legal1)
    assert engine.counter.item() == 0
    engine.reset(); torch.testing.assert_close(engine.p0, engine.uniform0.expand_as(engine.p0))
    assert engine.reg0.count_nonzero() == 0


@torch.no_grad()
def test_policy_mass_preserves_proposal_and_reach_scale():
    tree, net, engine = fixture(8, 1)
    engine.x.uniform_(); engine.y.uniform_(); engine.reset()
    proposal = tree.normalize_strategy(torch.rand(3, tree.e, tree.h, dtype=torch.double))
    engine.seed(proposal, 15)
    torch.testing.assert_close(engine.pack(engine.p0, engine.p1), proposal, rtol=1e-12, atol=1e-14)
    prior0, prior1 = engine.reg0.clone(), engine.reg1.clone()
    engine.x.mul_(.01); engine.reset(); engine.seed(proposal, 15)
    torch.testing.assert_close(engine.reg0, prior0*.01)
    torch.testing.assert_close(engine.reg1, prior1)


@torch.no_grad()
def test_proposal_uses_complete_histories_and_legal_rows():
    tree, net, engine = fixture(8, 0, 2)
    class Opponent:
        def __init__(self): self.queries = []
        def tensor_probabilities(self, histories, actor):
            self.queries.extend((h, actor) for h in histories)
            p = tree.d.new_zeros((len(histories), tree.h, tree.k+1))
            for i, h in enumerate(histories):
                assert h.bit_count()%2 == actor
                p[i, :, 0] = 1
                p[i, :, h.bit_length()+1:] = 2
            return p/p.sum(-1, keepdim=True)
    op = Opponent(); histories = [(1<<0)|(1<<8), (1<<3)|(1<<8)]
    p = hybrid_proposal(tree, histories, op)
    torch.testing.assert_close(tree.normalize_strategy(p), p)
    assert (histories[0], 0) in op.queries and (histories[1], 0) in op.queries
    assert (histories[0]|(1<<9), 1) in op.queries
    with pytest.raises(AssertionError): hybrid_proposal(tree, [1<<8], op)
