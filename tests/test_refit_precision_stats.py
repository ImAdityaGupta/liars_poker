import math
import pytest
from scripts.refit_precision_stats import estimate,combine,overlay,METHOD


def test_conditional_residual_and_sum_uncertainty():
    s=estimate(dict(tail_mass=.25,win_contribution=.4),.1,[-.2,.2],100)
    assert s['win_percent']==pytest.approx(50)
    assert s['half_pp']==pytest.approx(1.96*.25*.2*100)
    assert s['tail_n']==2 and s['n']==100
    gap=combine(dict(P1=s,P2=s))
    assert gap['gap']==pytest.approx(0)
    assert gap['gap_ci'][1]==pytest.approx(math.sqrt(2)*s['half_pp'])


def test_missing_tail_does_not_claim_certainty():
    assert estimate(dict(tail_mass=.2,win_contribution=.4),.1,[],100) is None
    assert estimate(dict(tail_mass=.2,win_contribution=.4),.1,[0.],100) is None
    s=estimate(dict(tail_mass=0.,win_contribution=.4),0.,[],100)
    assert s['ci95']==[40.,40.]


def test_overlay_is_preselected_not_variance_selected():
    ordinary=dict(n=100,win_percent=50,ci95=[49,51])
    # Deliberately wider: method selection must not cherry-pick refit variance.
    exact=dict(n=64,tail_n=9,win_percent=49,ci95=[45,53])
    panel=dict(prefix=0,opening_updates=4096,scores=dict(P1=ordinary,P2=ordinary),gap=0,gap_ci=[-2,2])
    precision=dict(prefix=0,opening_updates=4096,scores=dict(P1=exact,P2=exact),gap=2,gap_ci=[-6,10],utc='now')
    result=overlay(panel,precision)
    assert result['estimator']==METHOD and result['scores']['P1']['n']==64
    assert result['standard_scores']['P1']['n']==100
    assert panel['scores']['P1']['n']==100
    assert overlay(dict(panel,prefix=1),precision)==dict(panel,prefix=1)
    assert overlay(dict(panel,opening_updates=8192),precision)==dict(panel,opening_updates=8192)
