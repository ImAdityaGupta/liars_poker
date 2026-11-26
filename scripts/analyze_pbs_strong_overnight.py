"""Review compact dashboard exports; no model loads, matches or remote work."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def difference(new, old):
    delta = new['balanced_win_percent'] - old['balanced_win_percent']
    half = np.hypot(*[(e['balanced_ci95'][1] - e['balanced_ci95'][0]) / 2
                      for e in (new, old)])
    return dict(delta_pp=delta, ci95_pp=[delta-half, delta+half])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a', required=True)
    p.add_argument('--b', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--figure', required=True)
    a = p.parse_args()
    runs = dict(A=read(a.a), B=read(a.b))
    colors = dict(A='#1976b8', B='#d87516')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    stats = {}
    for arm, data in runs.items():
        es, ts = data['evaluations'], data['training']
        x = [e['training_seconds']/3600 for e in es]
        y = [e['balanced_win_percent'] for e in es]
        errors = np.array([[e['balanced_win_percent']-e['balanced_ci95'][0],
                            e['balanced_ci95'][1]-e['balanced_win_percent']] for e in es]).T
        axes[0, 0].errorbar(x, y, yerr=errors, marker='o', capsize=3,
                          color=colors[arm], label=arm, linewidth=1.5)
        for e, xx, yy in zip(es, x, y):
            if e['round'] in (1, 5, 11, 19, 21):
                axes[0, 0].annotate(f"{arm}{e['round']}", (xx, yy), xytext=(4, 6),
                                    textcoords='offset points', fontsize=8)
        axes[0, 1].plot([t['training_seconds']/3600 for t in ts],
                        [t['fit']['rmse']['all'] for t in ts],
                        'o-', color=colors[arm], label=f'{arm}: reported held-out RMSE')
        ob = data['opening_behaviour']
        # Earlier exact opening marginals, from the 13 November saved-table report.
        old_round, old_high = (11, 54.635) if arm == 'A' else (5, 65.833)
        ox = [old_round] + [v['model_round'] for v in ob]
        oy = [old_high] + [v['category_percent']['RankHigh'] for v in ob]
        axes[1, 0].plot(ox, oy, 'o-', color=colors[arm], label=arm)
        recent = ts[-3:]
        components = [np.median([t['collection']['seconds']/60 for t in recent]),
                      np.median([t['teacher']['seconds']/60 for t in recent]),
                      np.median([t['teacher']['old_refresh']['seconds']/60 for t in recent]),
                      np.median([t['fit']['seconds']/60 for t in recent])]
        base = 0
        for i, (label, value, color) in enumerate(zip(
                ('Trajectory collection', 'Extra query labels', 'Old-label refresh', 'Fitting'),
                components, ('#1976b8', '#55af90', '#e9b44c', '#984b91'))):
            axes[1, 1].barh(arm, value, left=base, color=color, label=label if arm == 'A' else None)
            if value > 8:
                axes[1, 1].text(base+value/2, arm, f'{value:.0f}m', ha='center', va='center', color='white')
            base += value
        previous = next(e for e in es if e['round'] == (15 if arm == 'A' else 9))
        reference = next(e for e in es if e['round'] == (11 if arm == 'A' else 5))
        stats[arm] = dict(latest_evaluation=es[-1], latest_training=ts[-1],
                          change_since_pre_overnight=difference(es[-1], previous),
                          change_since_earlier_reference=difference(es[-1], reference),
                          median_component_minutes=components,
                          median_round_minutes=float(np.median([
                              t['collection']['seconds']/60+t['teacher']['seconds']/60+
                              t['teacher']['old_refresh']['seconds']/60+t['fit']['seconds']/60
                              for t in recent])),
                          evaluation_share=data['active']['evaluation_seconds']/(
                              data['active']['training_seconds']+data['active']['evaluation_seconds']))
    axes[0, 0].axhline(50, color='gray', linestyle='--', linewidth=1)
    axes[0, 0].set(title='Fixed-opponent strength: modest edge, recent plateau',
                   xlabel='Measured training time (hours; excludes evaluation / diagnostics)',
                   ylabel='Seat-balanced wins vs hybrid152k (%)')
    axes[0, 1].set(title='Network still learns its supplied targets',
                   xlabel='Measured training time (hours)', ylabel='Weighted held-out RMSE (signed utility)')
    axes[1, 0].axhline(60.467, color='gray', linestyle='--', linewidth=1, label='Hybrid152k')
    axes[1, 0].set(title='Opening mix keeps changing', xlabel='Frozen network round',
                   ylabel='Exact deal-weighted high-card openings (%)')
    axes[1, 1].set(title='Recent median training components (last 3 rounds)',
                   xlabel='Minutes per round; evaluation excluded')
    for ax in axes.flat:
        ax.minorticks_on()
        ax.grid(which='major', alpha=.23)
        ax.grid(which='minor', alpha=.08)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    fig.suptitle('5v5 stronger-target runs | 14 November overnight review', fontsize=17)
    fig.supxlabel('Score bars: nominal 95% sampling CIs, 128 trajectories/seat. RMSE sets and targets change each round.\n'
                  'Opening probabilities use all 4,096 iterates, not sampled match actions.', fontsize=9)
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure, dpi=170)
    plt.close(fig)
    Path(a.out).write_text(json.dumps(stats, indent=2), encoding='utf-8')
    for arm, s in stats.items():
        print(arm, json.dumps({k: v for k, v in s.items() if not k.startswith('latest')}))


if __name__ == '__main__':
    main()
