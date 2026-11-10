"""Merge independent public-trajectory pools and retain cross-budget pairing."""
import math
from scripts.pbs_match_controls import summarize_controlled
from scripts.pbs_paired_statistics import paired_difference


def pool_seeds(base, count):
    # The evaluator adds 1,000,003 for seat two. Using that same increment for
    # pools would accidentally share streams between seats and pools.
    seeds = [base + 10_000_019 * i for i in range(count)]
    streams = [seed + seat * 1_000_003 for seed in seeds for seat in (0, 1)]
    assert len(set(streams)) == len(streams)
    return seeds


def merge_pools(records):
    records = sorted(records, key=lambda r: r['seed'])
    if not records:
        raise ValueError('No completed pools')
    first = records[0]
    streams = [r['seed'] + seat * 1_000_003 for r in records for seat in (0, 1)]
    if len(set(streams)) != len(streams):
        raise ValueError('Duplicate or overlapping pool/seat streams')
    for r in records:
        if any(r[key] != first[key] for key in ('updates', 'opponent')):
            raise ValueError('Mismatched policy pools')
        for seat in (0, 1):
            if len(r['scores'][seat]) != r['games_per_seat'] or len(r['controls'][seat]) != r['games_per_seat']:
                raise ValueError('Incomplete pool observations')
    return dict(seed=first['seed'], updates=first['updates'], opponent=first['opponent'],
                games_per_seat=sum(r['games_per_seat'] for r in records),
                stream_blocks=[dict(seed=r['seed'], games_per_seat=r['games_per_seat']) for r in records],
                scores=[sum((r['scores'][s] for r in records), []) for s in (0, 1)],
                controls=[sum((r['controls'][s] for r in records), []) for s in (0, 1)],
                **{key:sum(r.get(key, 0) for r in records) for key in
                   ('seconds', 'solve_seconds', 'opening_seconds', 'search_queries')})


def summarize_pools(records_by_budget, coefficients):
    """Absolute estimates use all pools; paired estimates use matched pools only."""
    budgets = sorted(u for u, rows in records_by_budget.items() if rows)
    evaluations, paired = [], []
    for updates in budgets:
        merged = merge_pools(records_by_budget[updates])
        seats = [summarize_controlled(merged['scores'][s], merged['controls'][s], coefficients[s]) for s in (0, 1)]
        mean = sum(s['win_percent'] for s in seats) / 2
        radius = 98 * math.sqrt(sum(s['standard_error'] ** 2 for s in seats))
        evaluations.append(dict(updates=updates, seats=seats, games_per_seat=merged['games_per_seat'],
            balanced_win_percent=mean, balanced_ci95=[mean-radius, mean+radius],
            **{key:merged[key] for key in ('seconds', 'solve_seconds', 'opening_seconds', 'search_queries')}))
        for earlier in budgets:
            if earlier == updates:
                break
            current = {r['seed']:r for r in records_by_budget[updates]}
            base = {r['seed']:r for r in records_by_budget[earlier]}
            common = sorted(set(current) & set(base))
            if common:
                p = paired_difference(merge_pools([current[s] for s in common]),
                                      merge_pools([base[s] for s in common]), coefficients)
                p['games_per_seat'] = p['seats'][0]['games']
                paired.append(p)
    return dict(evaluations=evaluations, paired=paired)
