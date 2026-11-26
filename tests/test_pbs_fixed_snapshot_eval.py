import pytest
import numpy as np
pytest.importorskip('fcntl',reason='The evaluation driver runs on the Linux VM')
from scripts.run_pbs_fixed_snapshot_eval import paired_difference


def test_paired_controlled_difference_cancels_shared_variation():
    x=np.array([.1,.8,.3,.7]);z=np.array([[.5],[-.1],[.3],[-.4]])
    a={'scores':[x+.025,x-.015],'controls':[z+0.1,z-0.2]}
    b={'scores':[x,x],'controls':[z,z]}
    r=paired_difference(a,b,[0],[[.5],[.25]])
    # Per-seat differences are +7.5pp and -6.5pp; balanced +0.5pp.
    assert r['balanced_difference_pp']==pytest.approx(.5)
    assert r['balanced_ci95_pp']==pytest.approx([.5,.5],abs=1e-12)


def test_paired_ci_uses_trajectories_and_separate_seats():
    a={'scores':[[.4,.5,.6,.7],[.5,.4,.3,.2]],'controls':[[],[]]}
    b={'scores':[[.5]*4,[.5]*4],'controls':[[],[]]}
    r=paired_difference(a,b,[],[[0],[0]])
    expected=1.96*np.std([-.1,0,.1,.2],ddof=1)/np.sqrt(4)*100/np.sqrt(2)
    assert r['balanced_difference_pp']==pytest.approx(-5)
    assert r['balanced_ci95_pp']==pytest.approx([-5-expected,-5+expected])
    assert r['seats'][0]['pairs']==4
