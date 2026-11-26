from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts.pbs_rectangular_search import PublicTree
from scripts.pbs_cached_opening_attack import CachedOpeningAttack
from scripts.pbs_continuation_opening_attack import ContinuationOpeningAttack, rollout_vectors


def fixture(seat, k=6, allow_unknown=False, handoff=False):
    torch.manual_seed(781);torch.set_num_threads(1)
    tree=PublicTree(k,-1,0,'cpu',base_depth=4)
    d=torch.rand(3,3,dtype=torch.float64);d[0,2]=0;d/=d.sum()
    t=(torch.rand(3,3,k)>.5).double()
    p=[tree.normalize(torch.rand(1,len(tree.seat_edges[s]),3)**2,s) for s in (0,1)]
    plan=SimpleNamespace(history=0,index=dict(zip(tree.masks,range(tree.n))),degrees=tree.degrees,
        columns=tree.column,local=tree.local,p=p,actors=tree.actors)
    engine=ContinuationOpeningAttack(plan,d,t,seat,dtype=torch.float64,chunk=13,allow_unknown=allow_unknown,handoff=handoff)
    return tree,d,t,plan,engine


@pytest.mark.parametrize('seat',[0,1])
def test_unpatched_matches_exact_old_and_fixed_reference(seat):
    tr,d,t,p,e=fixture(seat);prior=d.clone()
    expected=CachedOpeningAttack(p,d,t,seat,dtype=torch.float64).solve()['attacker_win']
    got=e.backward()
    assert got==pytest.approx(expected,abs=1e-10)
    assert e.backward(fixed_actions=e.actions,call_reference=True)==pytest.approx(got,abs=1e-10)
    mass,own=e.distribution();assert 0<=mass.sum()<=1
    assert torch.equal(d,prior)


@pytest.mark.parametrize('seat',[0,1])
@pytest.mark.parametrize('allow_unknown',[False,True])
@pytest.mark.parametrize('handoff',[False,True])
def test_sparse_patch_is_counterfactual_and_no_hidden_hand_max(seat,allow_unknown,handoff):
    tr,d,t,p,e=fixture(seat,allow_unknown=allow_unknown,handoff=handoff)
    for n in e.boundary.tolist()[::2]:e.patch(e.masks[n],torch.rand(3,dtype=torch.float64))
    got=e.backward();deal=d if seat==0 else d.T;tt=t if seat==0 else t.transpose(0,1)
    def rec(node,reach,hand,follow=False,reference=False):
        actor=int(tr.actors[node]);last=int(tr.lasts[node]);off=int(tr.offsets[node]);deg=int(tr.degrees[node])
        if deg==0:
            if node in e.patches and not reference:return float(e.patches[node][hand])
            return float((deal[:,hand]*reach*(tt[:,hand,last] if actor==seat else 1-tt[:,hand,last])).sum())
        vals=[]
        for edge in range(off,off+deg):
            col=int(tr.column[edge]);child=int(tr.child[edge])
            if actor!=seat and col and not e.allowed[child]:continue
            if follow and actor!=seat and col!=e.actions[node,hand]:continue
            rr=reach*e.p[int(tr.local[edge])] if actor==seat else reach
            v=float((deal[:,hand]*rr*(tt[:,hand,last] if actor==seat else 1-tt[:,hand,last])).sum()) if col==0 else rec(child,rr,hand,follow,reference)
            vals.append(v)
        if actor!=seat and e.stop[node] and (not follow or e.actions[node,hand]==e.stop_column):
            v=e.stop_call[e.stop_index[node],hand] if reference else e.stop_values[e.stop_index[node],hand]
            vals.append(float(v))
        return sum(vals) if actor==seat or follow else max(vals)
    exact=sum(rec(0,torch.ones(3),h) for h in range(3))
    played=sum(rec(0,torch.ones(3),h,True) for h in range(3))
    reference=sum(rec(0,torch.ones(3),h,True,True) for h in range(3))
    assert got==pytest.approx(exact,abs=1e-10)
    assert got==pytest.approx(played,abs=1e-10)
    assert e.backward(fixed_actions=e.actions,call_reference=True)==pytest.approx(reference,abs=1e-10)
    mass,own=e.distribution()
    # Exact reference decomposition: terminals + frontier CALL values.
    assert mass.sum()<=1+1e-10
    for i in np.flatnonzero(mass):
        j=e.joint(int(e.boundary[i]),own[i]);assert j.sum()==pytest.approx(1.)
        assert j[0,2]==0
    # Conditional-frontier scoring reconstructs the same full-game expectation.
    correction=0.
    for i in np.flatnonzero(mass):
        node=int(e.boundary[i]);actor=int(tr.actors[node]);last=int(tr.lasts[node])
        if node not in e.patches:continue
        j=e.joint(node,own[i]);win=t[:,:,last] if actor==1 else 1-t[:,:,last]
        if 1-seat==1:win=1-win
        base=float((j*win).sum())
        actual=float((e.patches[node]*own[i]).sum())/mass[i]
        correction+=mass[i]*(actual-base)
    assert reference+correction==pytest.approx(played,abs=1e-10)


class ToyPolicy:
    def __init__(self,seat,k):self.seat,self.k=seat,k
    def tensor_probabilities(self,hs,actor):
        assert actor==self.seat
        rows=[]
        for h in hs:
            last=h.bit_length()-1;p=torch.zeros(3,self.k+1,dtype=torch.float64)
            for x in range(3):
                cols=[0]+list(range(last+2,self.k+1))
                # Pure decisions for one seat; stochastic, hand-dependent other.
                if actor==0:p[x,cols[(x+h)%len(cols)]]=1
                else:
                    p[x,cols]=torch.arange(1,len(cols)+1).double().roll(x)
                    p[x]/=p[x].sum()
            rows.append(p)
        return torch.stack(rows)


@pytest.mark.parametrize('attacker',[0,1])
def test_public_rollout_vectors_unbiased_against_exhaustive_tree(attacker):
    torch.set_num_threads(1);torch.manual_seed(78)
    k=5;d=torch.rand(3,3,dtype=torch.float64);d[1,0]=0;d/=d.sum()
    t=(torch.rand(3,3,k)>.4).double();players=[ToyPolicy(s,k) for s in (0,1)]
    history=1
    def rec(h,j):
        actor=h.bit_count()%2;last=h.bit_length()-1;p=players[actor].tensor_probabilities([h],actor)[0]
        total=torch.zeros(3,dtype=torch.float64)
        for a in [0]+list(range(last+2,k+1)):
            w=j*(p[:,a,None] if actor==0 else p[None,:,a])
            if a:
                total+=rec(h|(1<<(a-1)),w)
            else:
                win=t[:,:,last] if actor==1 else 1-t[:,:,last]
                if attacker:win=1-win
                total+=(w*win).sum(1 if attacker==0 else 0)
        return total
    exact=rec(history,d)
    samples=rollout_vectors(d,t,players,history,d,attacker,np.random.default_rng(909),4096,batch=256)
    error=(samples.mean(0)-exact).abs();se=samples.std(0)/len(samples)**.5
    assert torch.all(error < 6*se+1e-10),(samples.mean(0),exact,se)
    assert torch.isfinite(samples).all()


@pytest.mark.parametrize('attacker',[0,1])
def test_control_removes_forced_terminal_variance(attacker):
    d=torch.arange(1,10,dtype=torch.float64).reshape(3,3);d/=d.sum()
    t=torch.zeros(3,3,3,dtype=torch.float64);t[0,:,2]=1
    p=[ToyPolicy(s,3) for s in (0,1)]
    samples=rollout_vectors(d,t,p,1<<2,d,attacker,np.random.default_rng(1),16)
    win=t[:,:,2] if attacker==0 else 1-t[:,:,2]
    exact=(d*win).sum(1 if attacker==0 else 0)
    torch.testing.assert_close(samples,exact[None].expand_as(samples),atol=1e-12,rtol=0)


@pytest.mark.parametrize('attacker',[0,1])
def test_certain_call_skips_hypothetical_solves(attacker):
    class MustNotQuery:
        exact_d1_call_ties=True
        def tensor_probabilities(self,*args):raise AssertionError('Unnecessary defender solve')
    d=torch.ones(3,3,dtype=torch.float64)/9;t=torch.zeros(3,3,4)
    history=3 if attacker==0 else 1
    players=[MustNotQuery(),MustNotQuery()]
    result=rollout_vectors(d,t,players,history,d,attacker,np.random.default_rng(1),8)
    torch.testing.assert_close(result,d.sum(1 if attacker==0 else 0)[None].expand_as(result))
