from scripts.pbs_sog_closed_tails import close_extensions
from scripts.pbs_rectangular_search import topology_spec


def test_closing_tails_removes_all_short_frontiers_and_keeps_other_leaves():
    for k,last,tail in [(8,-1,2),(8,0,4),(9,2,6),(69,-1,4)]:
        before=topology_spec(k,last,0,2,())
        ex=close_extensions(k,last,0,2,(),tail)
        after=topology_spec(k,last,0,2,ex)
        assert set(before[0])<=set(after[0])
        for node in after[6]:assert k-after[1][node]-1>tail
        old_long={before[0][n] for n in before[6] if k-before[1][n]-1>tail}
        assert {after[0][n] for n in after[6]}==old_long


def test_closing_entire_tail_equals_full_terminal_tree():
    k=7;ex=close_extensions(k,-1,0,2,(),8)
    got=topology_spec(k,-1,0,2,ex);want=topology_spec(k,-1,0,8,())
    assert got==want
