"""Paired trajectory comparisons, with fixed independent-pilot controls."""
import math
import numpy as np


def paired_difference(candidate, baseline, coefficients):
    """Return candidate minus baseline; preserve pairing within each seat."""
    for key in ('seed', 'games_per_seat', 'opponent'):
        if candidate[key] != baseline[key]:
            raise ValueError(f'Unmatched evaluation {key}')
    if candidate.get('stream_blocks') != baseline.get('stream_blocks'):
        raise ValueError('Unmatched stream blocks')
    seats = []
    for seat in (0, 1):
        values = []
        for record in (candidate, baseline):
            raw = np.asarray(record['scores'][seat], dtype=np.float64)
            controls = np.asarray(record['controls'][seat], dtype=np.float64)
            if raw.shape != (record['games_per_seat'],) or controls.shape != (len(raw), len(coefficients[seat])):
                raise ValueError('Unexpected trajectory/control shape')
            values.append(raw + controls @ np.asarray(coefficients[seat]))
        delta = values[0] - values[1]
        if len(delta) < 2 or not np.isfinite(delta).all():
            raise ValueError('Need at least two finite paired observations')
        mean = 100 * float(delta.mean())
        se = 100 * float(delta.std(ddof=1)) / math.sqrt(len(delta))
        seats.append(dict(games=len(delta), delta_pp=mean, standard_error_pp=se,
                          ci95=[mean - 1.96 * se, mean + 1.96 * se]))
    mean = sum(s['delta_pp'] for s in seats) / 2
    se = math.sqrt(sum(s['standard_error_pp'] ** 2 for s in seats)) / 2
    return dict(candidate_updates=candidate['updates'], baseline_updates=baseline['updates'],
                seats=seats, balanced_delta_pp=mean, balanced_standard_error_pp=se,
                balanced_ci95=[mean - 1.96 * se, mean + 1.96 * se],
                method='paired common uniforms; independent seats; fixed pilot control coefficients')
