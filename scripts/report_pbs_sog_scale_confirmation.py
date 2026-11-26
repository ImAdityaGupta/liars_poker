"""Summarize the larger-data cycle and matched, normalized-D1 confirmations."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
s = json.loads((LAB / 'summary.json').read_text(encoding='utf-8'))
TAGS = {
    'initial': ('matrix_choice_4000_211101_explicit_stableD1', -1),
    'larger_data_cycle': ('matrix_cycles_mixed_large', 2),
    'hybrid152': ('hybrid152_calibration_stableD1', -1),
}


def panel(tag, cycle):
    result = [r for r in s['evaluations'][tag]
              if r['opponent'] == 'D1' and r['round'] == cycle][-1]
    scores = result['scores']
    gap = 100 - sum(scores[seat]['win_percent'] for seat in ('P1', 'P2'))
    half = math.hypot(*[(scores[seat]['ci95'][1] - scores[seat]['ci95'][0]) / 2
                        for seat in ('P1', 'P2')])
    return dict(scores=scores, gap_pp=gap, gap_ci95_pp=[gap-half, gap+half],
                evaluation_seconds=result['seconds'])


def paired_change(candidate, reference):
    """Positive means the candidate has a smaller own-D1 gap.

    Each candidate faces its own attacker. Common random numbers pair public
    trajectory indices; the seat streams are independently seeded. This is a
    difference in attack metrics, not a head-to-head score.
    """
    changes = {}
    for seat in (0, 1):
        def values(name):
            tag, cycle = TAGS[name]
            return {r['index']: r['controlled'] for r in s['trajectories'][tag]
                    if r['seat'] == seat and r.get('round', -1) == cycle}
        a, b = values(candidate), values(reference)
        keys = sorted(a.keys() & b.keys())
        x = 100 * np.array([a[k] - b[k] for k in keys])
        se = float(x.std(ddof=1) / math.sqrt(len(x)))
        mean = float(x.mean())
        changes[f'P{seat+1}'] = dict(n=len(x), change_pp=mean, se_pp=se,
                                     ci95_pp=[mean-1.96*se, mean+1.96*se])
    mean = sum(row['change_pp'] for row in changes.values())
    se = math.hypot(*(row['se_pp'] for row in changes.values()))
    return dict(seats=changes, gap_reduction_pp=mean,
                gap_reduction_ci95_pp=[mean-1.96*se, mean+1.96*se])


events = s['studies']['matrix_cycles_mixed_large']
keep = {'cycle_start', 'collect', 'data_composition', 'fit', 'cycle_complete',
        'evaluation_complete', 'complete'}
learning = [r for r in events if r['stage'] in keep
            and (r['stage'] != 'collect' or r['game'] == r['games'])]
out = dict(source_utc=s['utc'], panels={name: panel(*args) for name, args in TAGS.items()},
           paired_vs_initial=paired_change('larger_data_cycle', 'initial'),
           paired_vs_hybrid=paired_change('larger_data_cycle', 'hybrid152'),
           learning=learning)
(LAB / 'scale_confirmation.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
