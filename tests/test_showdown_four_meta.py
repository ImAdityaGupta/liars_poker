import numpy as np
import pytest
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from scripts.showdown_four_meta_core import Game,D1Oracle,FourCFR,public_histories,exact_call_values,rollout


def game():
    torch.set_num_threads(1);torch.manual_seed(7)
    spec=GameSpec(3,4,1,('RankHigh','Pair'),True,False,2)
    p=NeuralPolicy(spec,hidden_sizes=(8,))
    with torch.no_grad():
        for m in (p.model_p1,p.model_p2):
            m.net[-1].weight.normal_(0,.2);m.net[-1].bias.normal_(0,.2)
    return Game(p)


def test_pair_distribution_and_colex_layout():
    g=game()
    assert abs(float(g.weights.sum())-1)<1e-12
    h=torch.tensor(public_histories(g.k),dtype=torch.long)
    np.testing.assert_array_equal(g.hid(h),np.arange(len(h)))
    class Store:options=2
    s=FourCFR(g,Store(),0)
    for d,l in enumerate(s.layouts):
        hs=public_histories(g.k,d) if d else np.empty((1,0),np.int16)
        claims=torch.tensor(hs).repeat_interleave(l.h,0)
        hands=torch.arange(l.h).repeat(len(hs))
        idx,legal=s.indices(claims,hands)
        x=torch.cat((g.hands[d%2][hands],g.history(claims)),1)
        expected,mask=l.indices(x)
        torch.testing.assert_close(idx,expected);torch.testing.assert_close(legal,mask)


@pytest.mark.parametrize('seat',[0,1])
def test_d1_all_hand_oracle_matches_independent_reference(seat):
    g=game();o=D1Oracle(g.policy,seat);ref=BatchedLimitedBestResponse(g.policy)
    histories=[]
    for hid in range(1<<g.k):
        if hid.bit_count()%2==seat and hid.bit_count()>=2:
            histories.append(hid)
    histories=histories[::max(1,len(histories)//12)]
    h=torch.tensor([[(hid>>i)&1 for i in range(g.k)] for hid in histories],dtype=torch.float32)
    choices=o.rows(h).numpy()
    for i,hid in enumerate(histories):
        hands=np.arange(len(g.hands[seat]))
        actions,v=ref._depth_one_values_for_hands(hid,hands,seat)
        # Compare value of chosen action, allowing exact-value ties.
        mapping={ref.rules.action_column(a):j for j,a in enumerate(actions)}
        chosen=np.array([mapping[int(c)] for c in choices[i]])
        np.testing.assert_allclose(v[np.arange(len(hands)),chosen],v.max(1),atol=2e-6)
    torch.testing.assert_close(o.rows(h),torch.tensor(choices))


def test_terminal_columns_and_call_menu_orientation():
    g=game();public=g.public[g.public[:,-1]==g.k-1]
    v=rollout(g,public,replicas=3,trajectory_batch=31)
    for target in (0,1):
        exact=exact_call_values(g,public,target)
        np.testing.assert_array_equal(v,exact)
    # Enumerate P1 action and immediate P2 CALL for an earlier cut.
    h=g.public[:1];p=g.probabilities(g.history(torch.tensor(h)),0)[0].numpy()
    out=exact_call_values(g,h,0)[0]
    truth=(g.truth[0].numpy()*2-1)
    expected=[]
    for x,y in g.pairs.numpy():expected.append(-p[x,0]*truth[x,y,h[0,-1]]+np.dot(p[x,1:],truth[x,y]))
    np.testing.assert_allclose(out,expected,atol=1e-6)


def test_regret_aggregation_and_chance_weighted_updates():
    g=game()
    class Store:
        options=2
        def lookup(self,public,pair,last):
            v=g.terminal(last,pair,0)
            return torch.stack((v,-v),1)
    for target in (0,1):
        s=FourCFR(g,Store(),target)
        for _ in range(4):s.update(64,microbatch=16,parent_batch=32)
        for x in s.regret+[s.menu]:assert torch.isfinite(x).all() and (x>=0).all()
        assert s.average[target].sum()>0
        # Root infosets average only within own private hand, not deal pairs.
        assert len(s.regret[0])==len(g.hands[0])*g.k


def test_nonterminal_rollout_matches_exact_frozen_suffix():
    g=game();h=tuple(g.public[0]);pairs=g.pairs
    def value(history):
        actor=len(history)%2;last=history[-1]
        p=g.probabilities(g.history(torch.tensor([history])),actor)[0]
        v=p[pairs[:,actor],0]*g.terminal(torch.full((len(pairs),),last),pairs,actor)
        for claim in range(last+1,g.k):v+=p[pairs[:,actor],claim+1]*value((*history,claim))
        return v
    expected=value(h).numpy()
    actual=rollout(g,np.array([h]),replicas=2048,seed=91,trajectory_batch=131072)[0]
    np.testing.assert_allclose(actual,expected,atol=.055)
