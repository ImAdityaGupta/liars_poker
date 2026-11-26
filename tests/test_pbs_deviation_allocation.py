from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tests.test_pbs_five_search import game
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_deviation_allocation import frontier_distributions, choose_expansions, opening_rows, summarize_opening


def independent_response(e, p, seat, hand):
    """Scalar public-tree recursion; no maximization over the hidden hand."""
    tr = e.tree
    opp = e.base[1-seat][0].cpu().numpy()
    deal = e.d.cpu().numpy()
    mass = opp * (deal[hand] if seat == 0 else deal[:, hand])
    t = e.truth.cpu().numpy()
    leaf_p = e.choice_average().cpu().numpy()
    boundary = {int(n):i for i,n in enumerate(tr.boundary.tolist())}
    matrices = {int(c):(ex.cpu().numpy(),learned.cpu().numpy()) for c,(ids,ex,learned) in
        zip(sorted(set(tr.lasts[tr.boundary].tolist())), e.choice_leaf.groups)}
    # Leaf matrices already include D; divide it out for the independently
    # propagated physical chance weights. Incompatible pairs have zero weight.
    def walk(node, weights):
        actor = int(tr.actors[node]); last = int(tr.lasts[node])
        if node in boundary:
            exact, learned = matrices[last]
            utilities = []
            for matrix in (exact, learned):
                u = np.divide(matrix, deal, out=np.zeros_like(matrix), where=deal>0)
                # Matrices use frontier actor hand x other hand.
                utilities.append(u[hand] if seat == actor else -u[:,hand])
            if actor == seat:
                return max(float(weights @ u) for u in utilities)
            mix = leaf_p[boundary[node]]
            return float(weights @ (mix[0]*utilities[0]+mix[1]*utilities[1]))
        values=[]
        for edge in range(int(tr.offsets[node]), int(tr.offsets[node]+tr.degrees[node])):
            col, loc = int(tr.column[edge]), int(tr.local[edge])
            w = weights if actor == seat else weights*p[actor][0,loc].cpu().numpy()
            if col == 0:
                true = t[hand,:,last] if seat == 0 else t[:,hand,last]
                payoff = (2*true-1)*(1 if actor == 1 else -1)*(1 if seat == 0 else -1)
                v=float(w@payoff)
            else:v=walk(int(tr.child[edge]), w)
            values.append(v)
        return max(values) if actor == seat else sum(values)
    return walk(0,mass)


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_responses_match_independent_cf_recursion_both_seats(actor,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y,net=game(device)
    tr=GSGTree(8,-1,actor,device,2,[3])
    e=FastExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    e.configure(x,y);e.advance(24)
    before=[z.clone() for z in (*e.reg,*e.sums,e.choice_sum)]
    scores,profiles,values=frontier_distributions(e,return_policies=True)
    p=e.average()
    for seat in (0,1):
        expected=d.new_tensor([independent_response(e,p,seat,h) for h in range(len(d))])
        torch.testing.assert_close(values[seat][0],expected,rtol=1e-11,atol=1e-11)
        q=profiles[seat]
        # Two independent GPU reductions of the same accumulator can differ
        # by one float64 ulp. Solver-state mutation is checked bitwise below.
        torch.testing.assert_close(q[1-seat],p[1-seat],rtol=1e-13,atol=1e-14)
        # Every response row is a behavioral probability distribution.
        r=e.reaches(q,x,y);mass=((r[0][:,tr.boundary]@d)*r[1][:,tr.boundary]).sum(-1)
        z=(x*(y@d.T)).sum()
        np.testing.assert_allclose(scores[seat+1],(mass/z)[0].cpu().numpy(),atol=1e-12)
    assert (scores.sum(1)<=1+1e-10).all()
    for old,new in zip(before,(*e.reg,*e.sums,e.choice_sum)):
        torch.testing.assert_close(old,new,rtol=0,atol=0)


def allocation_tree():
    # Different last claims, including an unexpandable maximum claim.
    return SimpleNamespace(boundary=torch.arange(4),masks=[3,9,17,33],
        lasts=torch.tensor([1,3,4,5]),k=6,device=torch.device('cpu'))


@pytest.mark.parametrize('power',[0.,.5])
def test_quota_budget_dedup_and_zero_cost(power):
    tr=allocation_tree()
    scores=np.array([[.2,.1,.08,1.],[.1,.3,.02,1.],[.1,.2,.4,1.]])
    masks,cost,detail=choose_expansions(tr,scores,23,cost_power=power)
    assert len(masks)==len(set(masks)) and 33 not in masks and cost<=23
    assert cost==sum(x['edges'] for x in detail['selection'])
    assert sum(detail['edges_by_bucket'])==cost
    assert all(a<=b for a,b in zip(detail['edges_by_bucket'][:3],detail['edge_quota']))
    assert choose_expansions(tr,scores,0,cost_power=power)[1]==0
    with pytest.raises(ValueError):choose_expansions(tr,scores*np.nan,10)


@torch.no_grad()
def test_root_logging_matches_actual_average_and_does_not_change_solver():
    d,t,x,y,net=game()
    e=FastExplicitChoiceEngine(GSGTree(8,-1,0,'cpu',2),d,t,net=net,graph=False)
    e.configure(x,y);e.advance(16)
    sums=e.sums[0].clone()
    average,current,weights=opening_rows(e)
    local=torch.where(e.tree.parents[0]==0)[0]
    np.testing.assert_allclose(average,e.average()[0][0,local].T.numpy(),atol=1e-12)
    np.testing.assert_allclose(current,e.p[0][0,local].T.numpy(),atol=1e-12)
    np.testing.assert_allclose(weights,(d.sum(1)/d.sum()).numpy())
    result=summarize_opening(average,weights,['high']*4+['pair']*4)
    assert abs(sum(result['categories'].values())-100)<1e-10
    torch.testing.assert_close(sums,e.sums[0],rtol=0,atol=0)
