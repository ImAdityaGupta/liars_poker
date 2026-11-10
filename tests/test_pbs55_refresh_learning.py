import pytest
from scripts.pbs55_refresh_learning_support import evaluation_record, next_episodes, quick_due


def record(seed, value, updates=4096):
    return dict(seed=seed, updates=updates, opponent='fixed', games_per_seat=4,
                scores=[[value]*4, [value]*4], controls=[[[0,0]]*4, [[0,0]]*4])


def test_pair_against_matching_reference_streams_only():
    base = [record(123, .4, 4096), record(234, .5, 4096)]
    result = evaluation_record([record(234, .6, 4096)], base, [[0,0],[0,0]], 51, 'quick1', 2700, 1000)
    assert result['balanced_win_percent'] == pytest.approx(60)
    assert result['paired_vs_start']['balanced_delta_pp'] == pytest.approx(10)
    assert result['paired_vs_start']['games_per_seat'] == 4


def test_schedule_resumes_without_repeating_quick_checks():
    assert quick_due(2600, []) is None
    assert quick_due(2800, []) == 1
    assert quick_due(2800, [1]) is None
    assert quick_due(5500, [1]) == 2
    assert quick_due(10000, [1,2]) is None


def test_collection_adjustment_has_bounded_growth_and_shrink():
    assert next_episodes(512, 720) == 256
    assert next_episodes(512, 90) == 1024
    assert next_episodes(1536, 90) == 1536
    assert next_episodes(128, 10000) == 128
