import torch
from scripts.pbs_last_claim_game import LastClaimGame
from scripts.prepare_pbs_sog_markov_matrices import symmetric_continuation


def test_full_game_matrix_is_symmetric_and_keeps_exact_final_call():
    d=torch.tensor([[.1,.2],[.2,.5]],dtype=torch.float64)
    t=torch.tensor([[[0.,1.,0.],[1.,1.,0.]],[[1.,1.,0.],[1.,1.,1.]]],dtype=torch.float64)
    game=LastClaimGame(d,t);p=game.uniform()
    p[0,1,0]=torch.tensor([.1,0.,.3,.6],dtype=d.dtype)
    p[1,1,0]=torch.tensor([.6,0.,.2,.2],dtype=d.dtype)
    v,shared=symmetric_continuation(game,p)
    torch.testing.assert_close(v[-1],game.call[-1])
    torch.testing.assert_close(shared[0],shared[1])
    # At the penultimate claim, the only raise is followed by a forced CALL.
    expected=shared[0,2,:,0,None]*game.call[1]-shared[0,2,:,3,None]*game.call[2]
    torch.testing.assert_close(v[1],expected)
