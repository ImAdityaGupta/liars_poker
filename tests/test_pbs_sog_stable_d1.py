from types import SimpleNamespace
import numpy as np
import torch
from scripts.pbs_sog_evaluation import ActualD1
from scripts.pbs_sog_stable_d1 import StableActualD1


def test_roundoff_cannot_outbid_a_certain_winning_call():
    # Latest claim0 is false; raising claim1 is true. Either immediate CALL or
    # the opponent's reply CALL wins. Slightly oversized float rows must not
    # manufacture a strictly better raise.
    d=torch.ones(2,2,dtype=torch.float64)/4
    t=torch.zeros(2,2,2,dtype=d.dtype);t[:,:,1]=1
    def probs(histories,actor):
        out=torch.zeros(len(histories),2,3,dtype=d.dtype)
        for i,h in enumerate(histories):
            if h==0:out[i,:,1]=1.
            else:out[i,:,0]=1.+1e-7
        return out
    target=SimpleNamespace(seat=0,search=SimpleNamespace(d=d,t=t),tensor_probabilities=probs)
    old=ActualD1(target);new=StableActualD1(target)
    np.testing.assert_array_equal(old.attack.choices([1]),[[2,2]])
    np.testing.assert_array_equal(new.attack.choices([1]),[[0,0]])
    assert new.attack.q[1].max()<=1


def test_normalization_is_used_for_all_prefix_likelihoods():
    d=torch.ones(2,2,dtype=torch.float64)/4;t=torch.zeros(2,2,4,dtype=d.dtype)
    def probs(histories,actor):
        out=torch.zeros(len(histories),2,5,dtype=d.dtype)
        for i,h in enumerate(histories):
            last=h.bit_length()-1;legal=[0] if last>=0 else []
            legal+=list(range(last+2,5));out[i,:,legal]=1/len(legal)
            out[i,0]*=1+1e-7;out[i,1]*=1-1e-7
        return out
    target=SimpleNamespace(seat=0,search=SimpleNamespace(d=d,t=t),tensor_probabilities=probs)
    pop=StableActualD1(target).attack.population;pop.query([7])
    np.testing.assert_allclose(pop.reaches[7],np.full(2,1/12),rtol=1e-14,atol=1e-14)
