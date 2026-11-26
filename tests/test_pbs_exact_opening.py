from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts.pbs_exact_opening import ExactOpening, residual_scores
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_minraise_d1 import MinRaiseD1
from scripts.pbs_sog_evaluation import play

torch.set_num_threads(2)


class Toy:
    def __init__(self,seat,depth=99,device='cpu'):
        self.seat,self.depth=seat,depth
        self.d=torch.tensor([[2.,1.,0.],[1.,2.,1.],[0.,1.,2.]],device=device,dtype=torch.float64)
        self.t=torch.tensor([[[0,0,1,1],[0,1,1,0],[1,1,0,0]],
                             [[0,1,1,0],[1,0,1,1],[0,1,0,1]],
                             [[1,1,0,0],[0,1,0,1],[0,0,1,1]]],device=device,dtype=torch.float64)
        self.k=4;self.h=3;self.search=SimpleNamespace(d=self.d,t=self.t)

    def covers(self,h):return h.bit_count()<self.depth or h.bit_length()==self.k

    def rows(self,histories):
        assert all(self.covers(h) for h in histories)
        p=self.d.new_zeros(len(histories),self.h,self.k+1)
        for i,h in enumerate(histories):
            legal=([0] if h else [])+list(range(h.bit_length()+1,self.k+1))
            for hand in range(self.h):
                w=torch.arange(1,len(legal)+1,device=self.d.device,dtype=self.d.dtype)
                if hand%2:w=w.flip(0)
                p[i,hand,legal]=w/w.sum()
        return p

    def tensor_probabilities(self,histories,actor):
        assert actor==self.seat
        return self.rows(histories)


def enumerate_reference(target,turns):
    attack=MinRaiseD1(target,turns)
    def walk(h,joint):
        actor=h.bit_count()%2
        policy=target if actor==target.seat else attack
        p=policy.tensor_probabilities([h],actor)[0]
        marg=joint.sum(1 if actor==0 else 0)
        masses=(p*marg[:,None]).sum(0)
        result=0.
        for a in torch.where(masses>0)[0].tolist():
            newjoint=joint*(p[:,a,None] if actor==0 else p[None,:,a])
            newjoint/=newjoint.sum()
            if a:
                value=walk(h|(1<<(a-1)),newjoint)
            else:
                truth=target.t[:,:,h.bit_length()-1]
                p1=truth if actor==1 else 1-truth
                value=float((newjoint*(p1 if target.seat==0 else 1-p1)).sum())
            result+=float(masses[a]/masses.sum())*value
        return result
    return walk(0,target.d/target.d.sum())


@pytest.mark.parametrize('seat',[0,1])
@pytest.mark.parametrize('turns',[0,1,2])
def test_exact_integration_matches_exhaustive_actual_d1(seat,turns):
    target=Toy(seat)
    reference=enumerate_reference(target,turns)
    exact=ExactOpening(target,target.d,target.t,seat,turns,batch=2)
    got=exact.integrate()
    assert got['tail_mass']==0
    assert got['win_contribution']==pytest.approx(reference,abs=1e-12)
    assert got['terminal_mass']==pytest.approx(1,abs=1e-12)


@pytest.mark.parametrize('seat',[0,1])
def test_batched_d1_matches_legacy_values_and_ties(seat):
    t=Toy(seat);exact=ExactOpening(t,t.d,t.t,seat)
    old=StableActualD1(t)
    histories=[h for h in range(16) if h.bit_count()%2!=seat]
    old.tensor_probabilities(histories,1-seat)
    for last in range(-1,4):
        hs=[h for h in histories if h.bit_length()-1==last]
        if not hs:continue
        reaches=torch.as_tensor(np.stack([old.attack.population.reaches[h] for h in hs]),dtype=t.d.dtype)
        p,q=exact.d1(hs,reaches)
        torch.testing.assert_close(q,torch.as_tensor(np.stack([old.attack.q[h] for h in hs])),rtol=1e-12,atol=1e-12)
        assert np.array_equal(p.argmax(-1).numpy(),np.stack([old.attack.cache[h] for h in hs]))


@pytest.mark.parametrize('seat',[0,1])
def test_stops_before_d1_hypothetical_reply_outside_opening(seat):
    target=Toy(seat,depth=2)
    exact=ExactOpening(target,target.d,target.t,seat,prefix=1)
    result=exact.integrate()
    assert result['tail_mass']>0
    assert all(not exact.safe(r.history) for r in exact.frontier)
    assert all(r.history.bit_count()<=2 for r in exact.frontier)
    # Exact partial contribution plus exact continuations recovers full game.
    full=enumerate_reference(Toy(seat),1)
    assert result['bounds'][0]<=full<=result['bounds'][1]


def test_residual_selection_uses_boundary_before_terminal_call():
    records=[dict(actions=[1,2,0],score=.3,controlled=.9),
             dict(actions=[1,0],score=.8,controlled=.2)]
    assert residual_scores(records,{3})==[.3]


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_batched_integration_parity():
    cpu=Toy(1);gpu=Toy(1,device='cuda')
    a=ExactOpening(cpu,cpu.d,cpu.t,1,batch=1).integrate()
    b=ExactOpening(gpu,gpu.d,gpu.t,1,batch=8).integrate()
    assert a['win_contribution']==pytest.approx(b['win_contribution'],abs=1e-12)


@pytest.mark.parametrize('seat',[0,1])
def test_opening_control_replay_reproduces_saved_estimator(seat):
    from scripts.replay_pbs_opening_controls import replay
    class FloatToy(Toy):
        def rows(self, histories):return super().rows(histories).float()
    class Controls:
        def __init__(self,d):
            self.original_d=d
            self.generator=torch.Generator().manual_seed(0)
        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            return torch.rand(len(histories),actual.shape[1],1,generator=self.generator,dtype=torch.float64)
    t=FloatToy(seat);exact=ExactOpening(t,t.d,t.t,seat)
    a=StableActualD1(t);players=[a,a];players[seat]=t
    control=Controls(t.d)
    for seed in range(8):
        control.generator.manual_seed(seed+70000000)
        row=play(t.d,t.t,players,np.random.default_rng(seed),control=control,tracked=seat)
        row.update(seed=seed,index=seed)
        got=replay(row,t,exact,set(),control,{})
        assert not got['tail'] and abs(got['replay_error'])<2e-8


@pytest.mark.parametrize('seat',[0,1])
def test_frontier_baselines_match_explicit_pair_calculation(seat):
    from scripts.pbs_exact_opening import Position,frontier_baselines
    t=Toy(seat)
    x=torch.tensor([.2,.3,.5],dtype=torch.float64)
    y=torch.tensor([.7,.2,.1],dtype=torch.float64)
    matrix=.3*(1-2*t.t.permute(2,0,1))
    positions=[Position(h,1.,x,y,x if seat==0 else y) for h in (1,3)]
    got=frontier_baselines(positions,t.d,t.t,matrix,seat)
    for i,r in enumerate(positions):
        actor=r.history.bit_count()%2;last=r.history.bit_length()-1
        joint=t.d*x[:,None]*y[None,:];joint/=joint.sum()
        if actor==1:joint=joint.T
        call=1-2*t.t[:,:,last]
        pick=(joint*matrix[last]).sum(-1)>(joint*call).sum(-1)
        for k,payoff in enumerate((call,torch.where(pick[:,None],matrix[last],call))):
            expected=.5+.5*(1 if actor==seat else -1)*float((joint*payoff).sum())
            assert got[i,k]==pytest.approx(expected,abs=1e-12)
