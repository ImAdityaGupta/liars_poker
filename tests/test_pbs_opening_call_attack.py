import numpy as np
import pytest
import torch
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack,hybrid_realization_mean,behavioral_realization_mean
from scripts.pbs_opening_control import prefix_call_value,residual_score


def example():
    torch.set_num_threads(1);torch.manual_seed(4117)
    d=torch.rand(3,3);d/=d.sum()
    t=(torch.rand(3,3,6)>.5).float()
    tr=Tree(d,t,-1,0,depth=4,shared_calls=True)
    p=tr.normalize_strategy(torch.rand(5,tr.e,3)**3)
    weights=torch.arange(1,6).double()/15
    reach=tr.reaches(p,torch.ones(5,3),torch.ones(5,3))
    own=torch.where((tr.actors[tr.parent]==0)[None,:,None],reach[0][:,tr.parent],reach[1][:,tr.parent])
    mean=(weights[:,None,None]*own.double()*p.double()).sum(0)
    return tr,p,weights,mean


def enumerate_hidden(tr,p,weights,seat,one=False):
    d=tr.d.double();d/=d.sum();truth=tr.t.double()
    if seat==1:d=d.T;truth=truth.transpose(0,1)
    final_depth=(seat+1) if one else (seat+3)
    def visit(node,depth,w,hand):
        actor=int(tr.actors[node]);last=int(tr.lasts[node])
        if actor!=seat and depth>=final_depth:
            return float((w*(1-truth[:,hand,last])[None]).sum())
        off=int(tr.offsets[node]);deg=int(tr.degrees[node]);values=[]
        for edge in range(off,off+deg):
            col=int(tr.column[edge]);z=w*p[:,edge].double() if actor==seat else w
            if col==0:
                payoff=truth[:,hand,last] if actor==seat else 1-truth[:,hand,last]
                value=float((z*payoff[None]).sum())
            else:value=visit(int(tr.child[edge]),depth+1,z,hand)
            values.append(value)
        return sum(values) if actor==seat else max(values)
    return sum(visit(0,0,weights[:,None]*d[:,hand][None],hand) for hand in range(tr.h))


@pytest.mark.parametrize('seat',[0,1])
@pytest.mark.parametrize('one',[False,True])
def test_opening_attack_matches_full_hidden_iterate_recursion(seat,one):
    tr,p,w,mean=example()
    result=OpeningCallAttack(tr,mean,seat).solve(one_decision=one)
    exact=enumerate_hidden(tr,p,w,seat,one)
    assert result['attacker_win_percent']==pytest.approx(100*exact,abs=3e-6)


def test_two_decisions_can_only_strengthen_restricted_attacker():
    tr,_,_,mean=example()
    for seat in (0,1):
        one=OpeningCallAttack(tr,mean.numpy(),seat).solve(True)
        two=OpeningCallAttack(tr,mean.numpy(),seat).solve(False)
        assert two['attacker_win_percent']>=one['attacker_win_percent']-1e-8


def test_reach_weighted_behavioral_average_preserves_hidden_mixture_value():
    tr,p,w,mean=example()
    average=tr.normalize_strategy(mean.float()[None])[0]
    restored=behavioral_realization_mean(tr,average.numpy(),chunk=7)
    edges=torch.cat([tr.levels[i]['edges'] for i in range(4)])
    torch.testing.assert_close(restored[edges].double(),mean[edges],atol=2e-7,rtol=3e-6)
    for seat in (0,1):
        a=OpeningCallAttack(tr,mean,seat).solve()
        b=OpeningCallAttack(tr,restored,seat).solve()
        assert a['attacker_win_percent']==pytest.approx(b['attacker_win_percent'],abs=3e-6)


def test_hybrid_unpack_matches_published_prefix_model_with_zero_rows():
    from liars_poker.core import GameSpec,possible_starting_hands
    from liars_poker.env import rules_for_spec
    from liars_poker.training.hybrid_prefix import HybridPrefix,PrefixModel
    spec=GameSpec(3,4,2,('RankHigh','Pair','Trips'),True)
    hands=possible_starting_hands(spec);h=len(hands);k=len(rules_for_spec(spec).claims)
    counts=torch.tensor([[hand.count(r) for r in range(1,4)] for hand in hands],dtype=torch.float32)
    d=torch.rand(h,h);d/=d.sum();t=(torch.rand(h,h,k)>.5).float()
    tr=Tree(d,t,-1,0,depth=4,shared_calls=True)
    prefix=HybridPrefix(spec,'cpu')
    for a in prefix.average:a.uniform_(0,1);a[:len(a)//9]=0
    mean=hybrid_realization_mean(tr,prefix.average,spec,counts,chunk=7)
    p=torch.zeros(1,tr.e,h)
    for depth in range(4):
        model=PrefixModel(torch.nn.Identity(),spec,depth%2,prefix.average)
        for node in tr.levels[depth]['nodes'].tolist():
            bits=torch.tensor([(tr.masks[node]>>j)&1 for j in range(k)]).expand(h,-1)
            values=model(torch.cat((counts,bits),1)).softmax(1)
            off=int(tr.offsets[node]);degree=int(tr.degrees[node]);edges=torch.arange(off,off+degree)
            p[0,edges]=values[:,tr.column[edges]].T
    reach=tr.reaches(p,torch.ones(1,h),torch.ones(1,h))
    own=torch.where((tr.actors[tr.parent]==0)[None,:,None],reach[0][:,tr.parent],reach[1][:,tr.parent])
    target=(own*p)[0]
    edges=torch.cat([tr.levels[i]['edges'] for i in range(4)])
    torch.testing.assert_close(mean[edges],target[edges],atol=2e-7,rtol=2e-6)


@pytest.mark.parametrize('seat',[0,1])
def test_prefix_control_exact_mean_with_fixed_legal_attacker(seat):
    tr,p,weights,mean=example();fixed={}
    for depth in range(3):
        if depth%2==seat:continue
        for node in tr.levels[depth]['nodes'].tolist():
            off=int(tr.offsets[node]);degree=int(tr.degrees[node])
            fixed[int(tr.masks[node])]=tr.column[off+torch.randint(degree,(tr.h,))]
    engine=OpeningCallAttack(tr,mean,seat)
    expected=engine.solve(fixed=fixed)['defender_win_percent']/100
    expected_alive=engine.surviving_prefix_mass()
    d=tr.d.double()/tr.d.double().sum();truth=tr.t.double()
    def branch(node,ply,joint,policy,alive_only=False):
        off=int(tr.offsets[node]);degree=int(tr.degrees[node]);hist=int(tr.masks[node])
        last=int(tr.lasts[node]);columns=tr.column[off:off+degree]
        if ply==3:
            if last==tr.k-1:
                if alive_only:return 0.
                return float((joint*(truth[:,:,last] if seat==0 else 1-truth[:,:,last])).sum())
            if alive_only:return 1.
            state=dict(done=False,history=hist,joint=joint[None],policy=policy[off:off+degree])
            return prefix_call_value(state,truth,seat)
        action=(policy[off:off+degree].double() if ply%2==seat else
                (columns[:,None]==fixed[hist][None]).double())
        total=0.
        for i,col in enumerate(columns.tolist()):
            weighted=joint*(action[i][:,None] if ply%2==0 else action[i][None])
            mass=float(weighted.sum())
            if mass<1e-20:continue
            normalized=weighted/mass
            if col==0:
                if alive_only:continue
                payoff=truth[:,:,last] if ply%2!=seat else 1-truth[:,:,last]
                score=float((normalized*payoff).sum())
                state=dict(done=True,score=score,controls=[.7,-.2])
                assert prefix_call_value(state,truth,seat)==score
                assert residual_score(state,state,truth,seat,expected,0)==pytest.approx(expected)
            else:score=branch(int(tr.child[off+i]),ply+1,normalized,policy,alive_only)
            total+=mass*score
        return total
    integrated=sum(float(w)*branch(0,0,d,pi) for w,pi in zip(weights,p))
    assert integrated==pytest.approx(expected,abs=4e-8)
    integrated_alive=sum(float(w)*branch(0,0,d,pi,True) for w,pi in zip(weights,p))
    assert integrated_alive==pytest.approx(expected_alive,abs=4e-8)


def test_highest_true_claim_certifies_win_and_bound_improves_call():
    tr,p,w,mean=example()
    exact=OpeningCallAttack(tr,mean,0).solve()['attacker_win_percent']
    engine=OpeningCallAttack(tr,mean,0)
    bound=engine.safe_last_raise_bound()['attacker_win_lower_bound_percent']
    assert bound>=exact-1e-7
    assert 0<=bound<=100
    # Exhaust every possible suffix truth pattern: if r is highest true,
    # either the defender CALLs r (loses), or raises to false (gets CALLed).
    for bits in range(1,1<<tr.k):
        highest=bits.bit_length()-1
        assert bits>>highest&1
        assert all(not(bits>>r&1) for r in range(highest+1,tr.k))
    # Independent full hidden-draw/hand recursion with the attacker's saved
    # choices and a maximally informed defender at the unknown fifth action.
    d=tr.d.double()/tr.d.double().sum();truth=tr.t.double()
    def visit(node,depth,weight,hand):
        last=int(tr.lasts[node]);off=int(tr.offsets[node]);degree=int(tr.degrees[node])
        if depth==3:
            row=node-int(tr.levels[3]['nodes'][0]);choice=int(engine.choices[3][row,hand])
            payoff=(1-truth[:,hand,last]) if choice==0 else truth[:,hand,choice-1]*(~truth[:,hand,choice:].bool().any(1))
            return float((weight*payoff[None]).sum())
        if depth==1:
            row=node-int(tr.levels[1]['nodes'][0]);choice=int(engine.choices[1][row,hand])
            if choice==0:return float((weight*(1-truth[:,hand,last])[None]).sum())
            edge=off+int((tr.column[off:off+degree]==choice).nonzero()[0])
            return visit(int(tr.child[edge]),depth+1,weight,hand)
        value=0.
        for edge in range(off,off+degree):
            z=weight*p[:,edge].double();col=int(tr.column[edge])
            value+=float((z*truth[:,hand,last][None]).sum()) if col==0 else visit(int(tr.child[edge]),depth+1,z,hand)
        return value
    independently=sum(visit(0,0,w[:,None]*d[:,hand][None],hand) for hand in range(tr.h))
    assert bound==pytest.approx(100*independently,abs=3e-6)


def test_optimistic_tail_bound_preserves_defender_information_sets():
    tr,p,w,mean=example()
    engine=OpeningCallAttack(tr,mean,0)
    loose=engine.safe_last_raise_bound()['defender_win_upper_bound_percent']
    first,second=engine.choices[1].clone(),engine.choices[3].clone()
    result=engine.optimistic_defender_tail_bound()['defender_win_upper_bound_percent']
    assert result<=loose+3e-6
    truth=tr.t.double();d=tr.d.double()/tr.d.double().sum()
    def visit(node,depth,joint):
        last=int(tr.lasts[node])
        if depth==4:
            values=[(joint*(1-truth[:,:,last])[None]).sum(2)]
            values.extend((joint*truth[:,:,c][None]).sum(2) for c in range(last+1,tr.k))
            # P1 may know its private opening draw, but never P2's hand.
            return float(torch.stack(values).max(0).values.sum())
        off=int(tr.offsets[node]);degree=int(tr.degrees[node]);total=0.
        for edge in range(off,off+degree):
            col=int(tr.column[edge])
            if depth%2==0:
                z=joint*p[:,edge,:,None].double()
            else:
                row=node-int(tr.levels[depth]['nodes'][0])
                choice=(first if depth==1 else second)[row]
                z=joint*(choice==col)[None,None]
            if col==0:
                payoff=1-truth[:,:,last] if depth%2==0 else truth[:,:,last]
                total+=float((z*payoff[None]).sum())
            else:
                total+=visit(int(tr.child[edge]),depth+1,z)
        return total
    exact=visit(0,0,w[:,None,None]*d[None])
    assert result==pytest.approx(100*exact,abs=4e-6)
