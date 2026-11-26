"""Read-only review of saved coherent-model learning and evaluation logs."""
import collections
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
s = json.loads((LAB / 'summary.json').read_text(encoding='utf-8'))


def paired(tag, cycle, reference='hybrid152_calibration_stableD1'):
    # Run configuration fixes the same independent per-seat/index RNG streams.
    # This compares each policy against its OWN D1; it is not a match result.
    seats = []
    for seat in (0, 1):
        a = {r['index']: r['controlled'] for r in s['trajectories'][tag]
             if r['seat'] == seat and r.get('round', -1) == cycle}
        b = {r['index']: r['controlled'] for r in s['trajectories'][reference]
             if r['seat'] == seat and r.get('round', -1) == -1}
        ids = sorted(a.keys() & b.keys())
        delta = 100 * np.array([a[i] - b[i] for i in ids])
        seats.append(dict(n=len(ids), change_pp=float(delta.mean()),
                          se_pp=float(delta.std(ddof=1) / math.sqrt(len(ids)))))
    mean = sum(x['change_pp'] for x in seats)
    half = 1.96 * math.hypot(*(x['se_pp'] for x in seats))
    return dict(gap_reduction_pp=mean, ci95_pp=[mean-half, mean+half], seats=seats)


cycles = []
for tag in ('matrix_cycles_mixed_large', 'matrix_cycles_repeat'):
    events = s['studies'][tag]
    by_cycle = collections.defaultdict(list)
    for r in events:
        if 'cycle' in r:
            by_cycle[r['cycle']].append(r)
    for cycle, rows in sorted(by_cycle.items()):
        complete = [r for r in rows if r['stage'] == 'cycle_complete']
        if not complete:
            continue
        fit = {r['step']: r for r in rows if r['stage'] == 'fit'}
        composition = next(r for r in rows if r['stage'] == 'data_composition')
        collection = [r for r in rows if r['stage'] == 'collect'][-1]
        labels = [r['details'] for r in rows if r['stage'] == 'labels' and 'details' in r]
        scored = [r for r in s['evaluations'][tag] if r['round'] == cycle and r['opponent'] == 'D1']
        last_fit = fit[max(fit)]
        row = dict(cycle=cycle+1, games=collection['games'], candidate_pbs=composition['queries'],
                   labels=composition['labels'], replay=complete[-1]['replay'],
                   histories=composition['distinct_histories'], plies=composition['plies'],
                   sources=composition['sources'], original_rmse=last_fit['original_valid'],
                   fresh_rmse=last_fit['fresh_valid'], train_rmse=last_fit['train'],
                   fit_curve={k: {f: v[f] for f in ('train','valid','original_valid','fresh_valid')}
                              for k,v in fit.items()},
                   collection_min=collection['seconds']/60,
                   label_min=composition['label_seconds']/60, fit_min=last_fit['seconds']/60)
        if labels:
            n = sum(r['batch'] for r in labels)
            row['teachers'] = dict(
                fraction_at_max=sum(r['batch'] for r in labels if r['updates'] == 256)/n,
                weighted_local_gap=sum(r['batch'] * r['local_gap'] for r in labels)/n,
                maximum_local_gap=max(r['max_local_gap'] for r in labels),
                fraction_in_batches_missing_gap=sum(r['batch'] for r in labels if r['max_local_gap']>.01)/n,
                padded_fraction=1-n/sum(r['compiled_batch'] for r in labels),
                zero_sum_error=max(r['zero_sum_error'] for r in labels))
        if scored:
            e = scored[-1]
            row['p1'] = e['scores']['P1']['win_percent']
            row['p2'] = e['scores']['P2']['win_percent']
            row['gap'] = 100-row['p1']-row['p2']
            half = math.hypot(*[(e['scores'][p]['ci95'][1]-e['scores'][p]['ci95'][0])/2 for p in ('P1','P2')])
            row['gap_ci95'] = [row['gap']-half,row['gap']+half]
            row['eval_min'] = e['seconds']/60
            row['paired_vs_hybrid'] = paired(tag,cycle)
            row['paired_vs_initial'] = paired(tag,cycle,'matrix_choice_4000_211101_explicit_stableD1')
        cycles.append(row)

out = dict(source_utc=s['utc'], cycles=cycles)
(LAB/'progress_review_20261122.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('cycle games candidates replay gap original fresh train collect/label/fit/eval minutes')
for r in cycles:
    print(r['cycle'],r['games'],r['candidate_pbs'],r['replay'],round(r.get('gap',float('nan')),3),
          *[round(r[k],4) for k in ('original_rmse','fresh_rmse','train_rmse')],
          *[round(r.get(k,0),2) for k in ('collection_min','label_min','fit_min','eval_min')])
for r in cycles[-5:]:
    print(json.dumps({k:r[k] for k in ('cycle','plies','teachers','paired_vs_hybrid','paired_vs_initial') if k in r}))
for r in (cycles[0],cycles[-1]):
    print(json.dumps({'cycle':r['cycle'],'fit_curve':r['fit_curve']}))
