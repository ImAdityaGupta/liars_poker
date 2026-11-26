from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts.pbs_minraise_d1 import MinRaiseD1, path_details
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_evaluation import play


def target(seat):
    d = torch.tensor([[1., 2.], [2., 1.]], dtype=torch.float64)/6
    t = torch.tensor([[[0., 1., 0., 1.], [1., 1., 0., 1.]],
                      [[1., 1., 0., 1.], [0., 1., 1., 1.]]], dtype=d.dtype)
    def probabilities(histories, actor):
        assert actor == seat
        out = d.new_zeros(len(histories), 2, 5)
        for i, h in enumerate(histories):
            legal = ([0] if h else []) + list(range(h.bit_length()+1, 5))
            # Hand-dependent, mixed, normalized target.
            for hand in range(2):
                weights = torch.arange(1, len(legal)+1, dtype=d.dtype)
                if hand: weights = weights.flip(0)
                out[i, hand, legal] = weights/weights.sum()
        return out
    return SimpleNamespace(seat=seat, search=SimpleNamespace(d=d,t=t),
                           tensor_probabilities=probabilities)


@pytest.mark.parametrize('seat', [0, 1])
def test_zero_prefix_is_identical_to_d1_including_whole_trajectory(seat):
    p = target(seat)
    old, new = StableActualD1(p), MinRaiseD1(p, 0)
    histories = [h for h in range(16) if h.bit_count()%2 != seat]
    torch.testing.assert_close(old.tensor_probabilities(histories, 1-seat),
                               new.tensor_probabilities(histories, 1-seat), rtol=0, atol=0)
    for seed in range(8):
        a, b = [old, old], [new, new]
        a[seat] = b[seat] = p
        assert play(p.search.d,p.search.t,a,np.random.default_rng(seed),tracked=seat) == \
               play(p.search.d,p.search.t,b,np.random.default_rng(seed),tracked=seat)


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('turns', [1, 2])
def test_prefix_counts_own_decisions_then_matches_d1(seat, turns):
    p = target(seat)
    attack = MinRaiseD1(p, turns)
    histories = [h for h in range(16) if h.bit_count()%2 != seat]
    got = attack.tensor_probabilities(histories, 1-seat)
    for i, h in enumerate(histories):
        if h.bit_count()//2 < turns:
            a = h.bit_length()+1 if h.bit_length()<4 else 0
            assert torch.all(got[i,:,a] == 1)
            assert torch.all(got[i].sum(-1) == 1)
            assert torch.equal(got[i,0],got[i,1])
        else:
            torch.testing.assert_close(got[i],attack.base.tensor_probabilities([h],1-seat)[0])


def test_no_responder_queries_during_forced_prefix():
    class Forbidden:
        def tensor_probabilities(self,*args):
            raise AssertionError('Unnecessary D1 construction')
    for seat, histories in [(0,[1,8]), (1,[0,3])]:
        a = MinRaiseD1(target(seat),2,base=Forbidden())
        a.tensor_probabilities(histories,1-seat)


def test_path_count_excludes_hypothetical_queries():
    opening = SimpleNamespace(covers=lambda h: h.bit_count()<4)
    assert path_details([1,2,3,4,5,0],0,opening,2) == dict(
        outside_opening=True,outside_opening_decisions=1,
        forced_raises=2,forced_calls=0,prefix_completed=True)
    assert not path_details([1,0],0,opening,2)['prefix_completed']


def test_invalid_prefix():
    with pytest.raises(ValueError): MinRaiseD1(target(0),-1)
