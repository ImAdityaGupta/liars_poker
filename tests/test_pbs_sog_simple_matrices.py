import torch
from tests.test_pbs_sog import toy
from scripts.prepare_pbs_sog_simple_matrices import prior_raise_matrices


def test_prior_raise_is_legal_own_hand_choice_and_has_exact_showdown_values():
    d,t,x,y=toy();u,choice=prior_raise_matrices(d,t)
    for last in range(t.shape[-1]-1):
        for hand in range(len(d)):
            c=int(choice[last,hand]);assert c>last
            torch.testing.assert_close(u[last,hand],2*t[hand,:,c]-1)
            v=(d[hand]*u[last,hand]).sum()
            for alternative in range(last+1,t.shape[-1]):
                assert v>=(d[hand]*(2*t[hand,:,alternative]-1)).sum()-1e-12
