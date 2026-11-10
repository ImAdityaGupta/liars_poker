import copy
import numpy as np
import pytest
from scripts.pbs_paired_statistics import paired_difference


def record(scores, updates=1024):
    return dict(seed=123, games_per_seat=4, opponent='fixed', updates=updates,
                scores=scores, controls=np.zeros((2, 4, 2)).tolist())


def test_identical_policy_gives_zero_paired_uncertainty():
    r = record([[.1, .3, .7, .9], [.9, .8, .1, .2]])
    result = paired_difference(r, r, [[0., 0.], [0., 0.]])
    assert result['balanced_delta_pp'] == 0
    assert result['balanced_ci95'] == [0, 0]


def test_balanced_difference_uses_independent_seats_and_paired_samples():
    base = record([[.4]*4, [.5]*4])
    candidate = record([[.5, .6, .3, .4], [.4, .7, .5, .6]], 2048)
    result = paired_difference(candidate, base, [[0., 0.], [0., 0.]])
    delta = 100*(np.array(candidate['scores'])-np.array(base['scores']))
    expected_mean = delta.mean()
    expected_se = np.sqrt((delta.var(axis=1, ddof=1)/4).sum())/2
    assert result['balanced_delta_pp'] == pytest.approx(expected_mean)
    assert result['balanced_ci95'] == pytest.approx([expected_mean-1.96*expected_se, expected_mean+1.96*expected_se])


def test_controls_are_applied_before_paired_difference():
    base = record([[.5]*4]*2)
    candidate = copy.deepcopy(base)
    candidate['controls'] = np.ones((2, 4, 2)).tolist()
    result = paired_difference(candidate, base, [[.1, .2], [-.1, .4]])
    assert result['balanced_delta_pp'] == pytest.approx(30.)
    assert result['balanced_ci95'] == pytest.approx([30., 30.])


def test_rejects_unmatched_streams():
    r = record([[.5]*4]*2)
    other = copy.deepcopy(r)
    other['seed'] += 1
    with pytest.raises(ValueError, match='seed'):
        paired_difference(other, r, [[0., 0.], [0., 0.]])
