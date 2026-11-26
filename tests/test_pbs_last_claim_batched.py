import pytest
import torch
from tests.test_pbs_sog import toy
from scripts.pbs_last_claim_range import RangeLastClaimGame
from scripts.pbs_last_claim_batched import BatchedRangeGames, BatchedRangeLearner
from scripts.run_pbs_last_claim_learning import Learner
from scripts.pbs_last_claim_batched import forward_occupancy,backward_belief_policy


@torch.no_grad()
def test_independent_batch_matches_separate_games_and_gradients():
    d,t,x,y = toy()
    g = BatchedRangeGames(d,t,3,start_state=1)
    states = torch.tensor([1,2,1]); actors = torch.tensor([0,1,1])
    xx = torch.cat((x,y,x.flip(-1))); yy = torch.cat((y,x,y.flip(-1)))
    g.configure(states,actors,xx,yy)
    p = torch.rand_like(g.uniform())*g.legal[None,None,:,None]
    p /= p.sum(-1,keepdim=True)
    values = g.evaluate(p); grad,mass,reach = g.derivatives(p,values)
    for b in range(3):
        one = RangeLastClaimGame(d,t,d*xx[b,:,None]*yy[b,None,:],last=int(states[b])-1,actor=int(actors[b]))
        torch.testing.assert_close(values[b,:,int(states[b]):],one.evaluate(p[b])[:,int(states[b]):])
        gg,mm,rr = one.derivatives(p[b])
        torch.testing.assert_close(grad[b],gg); torch.testing.assert_close(mass[b],mm)
        torch.testing.assert_close(reach[b],rr)
        assert abs(float((mass[b,:,1:]*p[b,:,1:,:,0]).sum())-1)<1e-12


@torch.no_grad()
def test_no_belief_pooling_and_average_matches_serial():
    d,t,x,y = toy(); g=BatchedRangeGames(d,t,2,start_state=1)
    xx=torch.cat((x,x.flip(-1))); yy=torch.cat((y,y.flip(-1)))
    g.configure(torch.tensor([1,1]),torch.tensor([0,0]),xx,yy)
    learner=BatchedRangeLearner(g)
    serial=[Learner(RangeLastClaimGame(d,t,d*xx[b,:,None]*yy[b,None,:],last=0,actor=0),'rm',1.) for b in (0,1)]
    for _ in range(20):
        learner.step()
        for one in serial: one.step()
    for b in (0,1):
        torch.testing.assert_close(learner.average()[b],serial[b].average(),rtol=1e-10,atol=1e-10)
    assert float((learner.average()[0]-learner.average()[1]).abs().max())>.01


def test_impossible_and_zero_reach_stays_finite_and_blocked():
    d,t,x,y=toy(); g=BatchedRangeGames(d,t,1,start_state=1)
    g.configure(torch.tensor([1]),torch.tensor([1]),x*0,y)
    assert torch.isfinite(g.joint).all()
    assert not g.joint[:,d==0].any()
    torch.testing.assert_close(g.joint[0],d/d.sum())
    with pytest.raises(AssertionError):g.configure(torch.tensor([0]),torch.tensor([0]),x,y)


@pytest.mark.parametrize('reference',[False,True])
@torch.no_grad()
def test_backward_pass_exact_payoffs_and_frozen_belief_best_actions(reference):
    d,t,x,y=toy();g=BatchedRangeGames(d,t,2,start_state=1)
    g.configure(torch.tensor([1,1]),torch.tensor([0,1]),torch.cat((x,y)),torch.cat((y,x)))
    ref=g.uniform() if reference else None
    p,v=backward_belief_policy(g,ref)
    torch.testing.assert_close(v[:,:,1:],g.evaluate(p)[:,:,1:],rtol=1e-10,atol=1e-10)
    assert (p.sum(-1)==1).all() and not (p*~g.legal[None,None,:,None]).any()
    occupancy=forward_occupancy(g,ref) if reference else g.joint[:,None,None].expand(-1,2,g.k+1,-1,-1)
    if reference:
        torch.testing.assert_close(occupancy,g.derivatives(ref)[2])
    for s in range(1,g.k+1):
        for seat in (0,1):
            b=occupancy[:,seat,s]
            dim=2 if seat==0 else 1
            b=torch.where(b.sum(dim,keepdim=True)>0,b,g.joint)
            chosen=((1-2*seat)*v[:,seat,s]*b).sum(dim)
            call=(g.call[s-1]*b).sum(dim)
            assert (chosen>=call-1e-10).all()
            for child in range(s+1,g.k+1):
                alternative=((1-2*seat)*v[:,1-seat,child]*b).sum(dim)
                assert (chosen>=alternative-1e-10).all()
