import copy
import numpy as np
import pytest
from scripts.pbs_budget_precision import merge_pools, pool_seeds, summarize_pools
from scripts.pbs_paired_statistics import paired_difference


def record(seed, value, updates=128):
    return dict(seed=seed, updates=updates, opponent='fixed', games_per_seat=4,
                scores=[[value]*4, [value]*4], controls=np.zeros((2, 4, 2)).tolist())


def test_pooled_ci_includes_between_pool_variation():
    pools = [record(123, .1), record(234, .9)]
    merged = merge_pools(pools)
    assert merged['games_per_seat'] == 8
    result = summarize_pools({128:pools}, [[0, 0], [0, 0]])['evaluations'][0]
    seat = result['seats'][0]
    assert seat['win_percent'] == pytest.approx(50)
    expected = np.array([.1]*4 + [.9]*4).var(ddof=1)
    assert seat['variance'] == pytest.approx(expected)
    assert seat['standard_error'] == pytest.approx((expected/8)**.5)


def test_pairs_use_only_common_pools_when_progress_is_unequal():
    r = summarize_pools({128:[record(123, .4), record(234, .8)],
                         256:[record(123, .5, 256)]}, [[0, 0], [0, 0]])
    assert [e['games_per_seat'] for e in r['evaluations']] == [8, 4]
    pair = r['paired'][0]
    assert pair['games_per_seat'] == 4
    assert pair['balanced_delta_pp'] == pytest.approx(10)
    assert pair['balanced_ci95'] == pytest.approx([10, 10])


def test_duplicate_and_cross_seat_seed_collisions_are_rejected():
    with pytest.raises(ValueError, match='streams'):
        merge_pools([record(123, .1), record(123, .2)])
    with pytest.raises(ValueError, match='streams'):
        merge_pools([record(123, .1), record(123+1_000_003, .2)])
    seeds = pool_seeds(2026110749, 4)
    assert seeds[0] == 2026110749
    assert len({seed+s*1_000_003 for seed in seeds for s in (0, 1)}) == 8


def test_pair_rejects_different_later_pools_with_same_first_seed():
    a = merge_pools([record(123, .4), record(234, .5)])
    b = merge_pools([record(123, .4), record(345, .5)])
    with pytest.raises(ValueError, match='stream blocks'):
        paired_difference(a, b, [[0, 0], [0, 0]])


def test_merge_keeps_raw_data_order_and_controls_without_clipping():
    a, b = record(123, .4), record(234, .8)
    b['controls'][0] = [[.1, .2]]*4
    originals = copy.deepcopy([a, b])
    merged = merge_pools([b, a])
    assert merged['scores'][0] == [.4]*4 + [.8]*4
    assert merged['controls'][0] == [[0, 0]]*4 + [[.1, .2]]*4
    assert [a, b] == originals
