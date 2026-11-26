import math
import pytest
from scripts.run_pbs_recursive_matches import summarize, validate_score


@pytest.mark.parametrize('value', [0., 1., 1.0000000000000002, -2e-16])
def test_raw_score_allows_only_roundoff_without_clipping(value):
    score = dict(score=value, controls=[-5., 2.])
    validate_score(score)
    assert score['score'] == value


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1e-6, 1+1e-6])
def test_raw_score_still_rejects_invalid_values(value):
    with pytest.raises(ValueError, match='Invalid raw'):
        validate_score(dict(score=value, controls=[0., 0.]))


def test_raw_score_rejects_nonfinite_control():
    with pytest.raises(ValueError, match='Nonfinite'):
        validate_score(dict(score=.5, controls=[float('nan')]))


def row(tag,seat,game,value,control=0.,reused=False):
    return dict(variant=tag,seat=seat,game=game,score=value,controls=[1000.,control],
                reused=reused,wall_seconds=5.,suffix_solves=1)


def test_matched_statistics_use_only_common_games_and_selected_control():
    rows=[row('N006',0,2,.4,.1,True),row('N006',0,7,.7,0.,True),
          row('CG246',0,7,.6,.2),row('CG246',0,3,.1,0.),
          row('CG46',0,7,.8,.1),row('CG46',0,2,.6,0.)]
    z=summarize(rows,64)
    assert z['p1']['individual']['CG246']['win_percent']==pytest.approx(45.)
    pair=z['paired_comparisons']['p1']['CG246 - N006']
    assert pair['n']==1 and pair['gain_pp']==pytest.approx(10.) and pair['ci95'] is None
    pair=z['paired_comparisons']['p1']['CG46 - N006']
    assert pair['n']==2 and pair['gain_pp']==pytest.approx(15.)
    assert z['p1']['individual']['N006']['new_seconds']==0
    assert z['completed']==6 and z['total']==384 and not z['complete']


def test_equal_seat_mean_is_not_pooled_when_counts_differ():
    rows=[row('CG46',0,0,.2),row('CG46',0,1,.4),
          row('CG46',1,0,.6),row('CG46',1,1,.8),row('CG46',1,2,1.)]
    z=summarize(rows,64)['balanced']['CG46']
    assert z['win_percent']==pytest.approx(55.)
    expected=100*1.96*.5*math.sqrt(.1**2+(.2/math.sqrt(3))**2)
    assert z['ci95']==pytest.approx([55-expected,55+expected])
