from itertools import combinations
from math import comb
import numpy as np
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from scripts.showdown_four_meta_core import Game,public_histories
from scripts.showdown_inner_backward import EarlyAverage,best_response


def setup():
    torch.set_num_threads(1);torch.manual_seed(31)
    g=Game(NeuralPolicy(GameSpec(3,4,1,('RankHigh','Pair'),True,False,2),hidden_sizes=(8,)))
    leaf=torch.rand((comb(g.k,4),len(g.pairs),2))*2-1
    return g,leaf


def independent(avg,leaf,seat,response=True):
    g=avg.g;opp=1-seat;n=len(g.hands[opp]);pairs=g.pair_index.numpy()
    probs={}
    for d in range(4):
        for h in combinations(range(g.k),d):
            probs[h]=avg.probs(torch.tensor([h],dtype=torch.long))[0].numpy()
    ids={tuple(h):i for i,h in enumerate(public_histories(g.k,4))}
    menu=avg.menu_probs(torch.arange(len(leaf))).numpy()
    truth=g.truth[0].numpy()*2-1
    joint=np.zeros(pairs.shape);joint[g.pairs[:,0],g.pairs[:,1]]=g.weights.numpy()
    def go(h,x,r):
        if len(h)==4:
            v=np.zeros((n,avg.options));hid=ids[h]
            for y in range(n):
                a,b=(x,y) if seat==0 else (y,x)
                if pairs[a,b]>=0:v[y]=leaf[hid,pairs[a,b]].numpy()*(1 if seat==0 else -1)
            if seat==avg.owner:
                q=(r[:,None]*v).sum(0)
                return q.max() if response else np.dot(q,menu[hid,x])
            return (r[:,None]*v*menu[hid]).sum()
        actor=len(h)%2;values=[];p=probs[h]
        if h:
            t=truth[x,:,h[-1]] if seat==0 else truth[:,x,h[-1]]
            call=t*(1 if actor==1 else -1)*(1 if seat==0 else -1)
            values.append(float(np.dot(r*(p[:,0] if actor==opp else 1),call)))
        for c in range(h[-1]+1 if h else 0,g.k):
            values.append(go(h+(c,),x,r*(p[:,c+1] if actor==opp else 1)))
        if actor!=seat:return sum(values)
        if response:return max(values)
        legal=([0] if h else [])+list(range((h[-1]+2) if h else 1,g.k+1))
        return np.dot(values,p[x,legal])
    return sum(go((),x,joint[x] if seat==0 else joint[:,x]) for x in range(len(g.hands[seat])))


def test_both_seats_private_menus_and_batching():
    g,leaf=setup()
    for owner in (0,1):
        avg=EarlyAverage(g,2,owner)
        for t in avg.tables:t.uniform_(0,1)
        avg.menu.uniform_(0,1)
        for seat in (0,1):
            result=best_response(avg,lambda lo,hi,m:leaf[lo:hi,:,m],seat,batch=7)
            assert abs(result['utility']-independent(avg,leaf,seat))<2e-7
            other=best_response(avg,lambda lo,hi,m:leaf[lo:hi,:,m],seat,batch=23)
            assert abs(result['utility']-other['utility'])<1e-12
            for d in result['actions']:assert torch.equal(result['actions'][d],other['actions'][d])
        # Seeding an average must preserve every reachable behavioral early row.
        previous=[avg.probs(h).clone() for h in avg.hist[:4]]
        menu_before=avg.menu_probs(torch.arange(len(leaf))).clone()
        avg.realize(batch=7)
        for h,p in zip(avg.hist[:4],previous):
            torch.testing.assert_close(avg.probs(h),p,atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(avg.menu_probs(torch.arange(len(leaf))),menu_before,atol=2e-7,rtol=2e-6)


def test_realization_average_and_fictitious_play():
    g,leaf=setup();avg=EarlyAverage(g,2,1);getter=lambda lo,hi,m:leaf[lo:hi,:,m]
    history=[];gaps=[]
    for i in range(80):
        br=[best_response(avg,getter,s,batch=32) for s in (0,1)]
        gaps.append(sum(b['utility'] for b in br))
        assert gaps[-1]>-1e-6
        for s in (0,1):avg.add(s,br[s]['actions'],br[s]['menu_actions'],batch=32)
        history.append(br)
    assert gaps[-1]<gaps[0]*.3
    # Product of averaged behavioral probabilities equals the average of pure
    # realization probabilities, including the private continuation decision.
    for seat in (0,1):
        h=avg.hist[4];expected=torch.zeros((len(h),len(g.hands[seat])))
        menu=torch.zeros_like(avg.menu) if seat==1 else None
        for br in history:
            own=torch.ones_like(expected)
            for d in range(seat,4,2):
                ix=g.hid(h[:,:d]) if d else torch.zeros(len(h),dtype=torch.long)
                own*=br[seat]['actions'][d][ix]==h[:,d,None]+1
            expected+=own/len(history)
            if menu is not None:menu.scatter_add_(2,br[seat]['menu_actions'][:,:,None].long(),own[:,:,None]/len(history))
        torch.testing.assert_close(avg.reach(h,seat),expected.double(),atol=1e-7,rtol=1e-6)
        if menu is not None:torch.testing.assert_close(avg.reach(h,seat)[:,:,None]*avg.menu_probs(torch.arange(len(h))),menu.double(),atol=1e-7,rtol=1e-6)


def test_full_cfr_evaluates_old_policy_and_converges():
    g,leaf=setup();getter=lambda lo,hi,m:leaf[lo:hi,:,m]
    for owner in (0,1):
        current=EarlyAverage(g,2,owner)
        for t in current.tables:t.uniform_(0,.01)
        current.menu.uniform_(0,.01)
        for seat in (0,1):
            expected=independent(current,leaf,seat,response=False)
            got=best_response(current,getter,seat,batch=13,cfr=True)
            assert abs(got['utility']-expected)<2e-7
    current=EarlyAverage(g,2,1);average=EarlyAverage(g,2,1)
    initial=sum(best_response(current,getter,s)['utility'] for s in (0,1))
    for i in range(1,61):
        for seat in (0,1):
            current.accumulate(average,seat,i,batch=32)
            best_response(current,getter,seat,batch=32,cfr=True)
    final=sum(best_response(average,getter,s)['utility'] for s in (0,1))
    assert 0<=final<initial*.1


def test_existing_cfr_regret_layout_and_policy_are_preserved():
    from types import SimpleNamespace
    from scripts.showdown_four_meta_core import FourCFR
    from scripts.run_showdown_exact_inner_cfr import restore_regrets
    g,_=setup();old=FourCFR(g,SimpleNamespace(options=2),0)
    for t in old.regret:t.uniform_(0,1)
    old.menu.uniform_(0,1)
    new=EarlyAverage(g,2,1)
    restore_regrets(new,dict(regret=old.regret,menu=old.menu))
    for depth,h in enumerate(new.hist[:4]):
        n=len(g.hands[depth%2]);claims=h.repeat_interleave(n,0);hands=torch.arange(n).repeat(len(h))
        idx,legal=old.indices(claims,hands)
        expected=old.probs(depth,idx,legal).reshape(len(h),n,g.k+1)
        torch.testing.assert_close(new.probs(h),expected)
    ids=torch.arange(len(new.hist[4]))
    expected=old.strategy(old.menu).reshape_as(new.menu)
    torch.testing.assert_close(new.menu_probs(ids),expected)
