import pytest
from scripts.pbs_frozen_matrix_report import matrices
from scripts.pbs_frozen_matches import iterate_draw


def test_seat_matrix_transpose_uses_other_seat_not_complement():
    b,s=matrices([dict(left='A',right='B',scored_per_seat=100,balanced=52,
        ci95=[51,53],scores=[dict(win_percent=60,ci95=[58,62]),
                            dict(win_percent=44,ci95=[42,46])])])
    assert b['A','B']['win']==52 and b['B','A']['win']==48
    assert s['A','B']['win']==60 and s['B','A']['win']==56
    assert s['B','A']['ci']==[54,58]


def test_private_iterate_draw_has_linear_mass():
    draws=[iterate_draw((i+.5)/600,3) for i in range(600)]
    assert [draws.count(t) for t in (1,2,3)]==[100,200,300]
    assert iterate_draw(0.,4096)==1
    assert iterate_draw(1.-1e-15,4096)==4096
