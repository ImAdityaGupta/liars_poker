import torch
from tests.test_pbs_sog import toy
from scripts.pbs_last_claim_batched import BatchedRangeGames, BatchedRangeLearner
from scripts.pbs_last_claim_fast import FastRangeGames
from scripts.pbs_sog_iterative_continuation import IterativeWorkspace, IterativeRangeContinuationService
from scripts.pbs_last_claim_fast import StableRangeLearner


@torch.no_grad()
def test_vectorized_derivatives_and_optimization_match_reference():
    d, t, x, y = toy()
    for start in (0, 1, 2):
        a = BatchedRangeGames(d, t, 2, start_state=start)
        b = FastRangeGames(d, t, 2, start_state=start)
        states = torch.tensor([start, min(start+1, 3)])
        args = (states, torch.tensor([0, 1]), torch.cat((x, y)), torch.cat((y, x)))
        a.configure(*args); b.configure(*args)
        p = a.uniform()*torch.rand_like(a.uniform())
        p /= p.sum(-1, keepdim=True)
        for aa, bb in zip(a.derivatives(p), b.derivatives(p)):
            torch.testing.assert_close(aa, bb, rtol=1e-11, atol=1e-12)
        la, lb = BatchedRangeLearner(a), BatchedRangeLearner(b)
        la.advance(40); lb.advance(40)
        torch.testing.assert_close(la.average(), lb.average(), rtol=1e-9, atol=1e-10)


@torch.no_grad()
def test_iterative_workspace_resets_and_preserves_independent_ranges():
    d, t, x, y = toy()
    g = BatchedRangeGames(d, t, 2, start_state=1)
    ref = g.initial_policy
    w = IterativeWorkspace(d, t, ref, 2, 1, graph=False, updates=32)
    states = torch.tensor([1, 2]); xx = torch.cat((x, y)); yy = torch.cat((y, x))
    for actor in (0, 1, 0):
        got = w.run(states, actor, xx, yy).clone()
        g.configure(states, torch.full_like(states, actor), xx, yy)
        reference = StableRangeLearner(g); reference.advance(32)
        torch.testing.assert_close(got, reference.matrices(), rtol=1e-9, atol=1e-10)
        assert torch.isfinite(got).all() and got.abs().max() <= 1+1e-10
    wlate = IterativeWorkspace(d, t, ref, 2, 2, graph=False, updates=32)
    late_states = torch.tensor([2, 3])
    late = wlate.run(late_states, 1, xx, yy).clone()
    g.configure(late_states, torch.ones_like(late_states), xx, yy)
    reference = StableRangeLearner(g); reference.advance(32)
    torch.testing.assert_close(late, reference.matrices(), rtol=1e-9, atol=1e-10)
    service = IterativeRangeContinuationService(d, t, ref, batch=2, updates=32, graph=False)
    result = torch.empty(3, len(d), len(d), dtype=d.dtype)
    xs = torch.cat((x, y, x.flip(-1))); ys = torch.cat((y, x, y.flip(-1)))
    states = torch.tensor([1, 2, 1])
    for actor in (0, 1):
        service.fill(result, states, actor, xs, ys)
        for n in range(3):
            one = BatchedRangeGames(d, t, 1, start_state=1)
            one.configure(states[n:n+1], torch.tensor([actor]), xs[n:n+1], ys[n:n+1])
            learner = StableRangeLearner(one); learner.advance(32)
            weighted = learner.matrices()[0]*d
            torch.testing.assert_close(result[n], weighted if actor==0 else -weighted.T,
                                       rtol=1e-9, atol=1e-10)
