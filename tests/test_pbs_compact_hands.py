import torch
from tests.test_pbs_block_response_service import small_search
from scripts.pbs_compact_hands import compact_game,lift_policy,gap_bound_percent
from scripts.pbs_call_depth import CallTree
from scripts.pbs_terminal_memory import solve_terminal_reference,terminal_certificate


def test_discarded_chance_mass_bounds_full_game_best_response_gap():
    s=small_search();x=torch.tensor([[.00001,.29999,.7]]);y=torch.tensor([[.8,.19999,.00001]])
    d,t,a,b,m=compact_game(s.d,s.t,x,y,budget=.001)
    assert len(d)==2 and m['discarded_mass']<=.001
    small=CallTree(d,t,2,0,depth=8);full=CallTree(s.d,s.t,2,0,depth=8)
    p,cert=solve_terminal_reference(small,a,b,64)
    lifted=lift_policy(full,small,p,m);score=terminal_certificate(full,lifted,x,y)
    assert float(score['gap_percent'])<=float(gap_bound_percent(cert['gap_percent'],m['discarded_mass']))+1e-5
    for key in ('p1_win','p2_win'):
        assert float(score[key])>=float(cert[key])*(1-m['discarded_mass'])-1e-5
