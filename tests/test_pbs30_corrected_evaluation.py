import math
import pytest
from scripts.run_pbs30_corrected_evaluation import summarize_blocks


def block(seat, index, scores):
    values = [[], []]
    values[seat] = scores
    return dict(seat=seat, index=index, result=dict(scores=values, seconds=3.))


def test_pooling_variable_block_sizes_and_resume_order():
    job = dict(round=61, label='corrected_d1', opponent='d1', particles=64, games=4)
    blocks = [block(0, 0, [.1]), block(1, 0, [.3, .5]), block(0, 1, [.3, .5, .7])]
    result = summarize_blocks(job, blocks)
    assert result['seats'][0]['games'] == 4
    assert result['seats'][0]['win_percent'] == pytest.approx(40.)
    assert result['gap_percent'] == pytest.approx(20.)
    assert not result['complete']
    assert summarize_blocks(job, list(reversed(blocks)))['gap_percent'] == pytest.approx(20.)
    expected_radius = 196*math.sqrt(sum(s['standard_error']**2 for s in result['seats']))
    assert result['gap_ci95'] == pytest.approx([20-expected_radius, 20+expected_radius])
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_blocks(job, blocks+[blocks[0]])


def test_partial_seat_has_no_fabricated_gap():
    job = dict(round=1, label='test', opponent='d1', particles=64, games=2)
    result = summarize_blocks(job, [block(1, 0, [.2, .4])])
    assert result['gap_percent'] is None
    assert result['seats'][0] is None
    assert not result['complete']
