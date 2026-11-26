"""Plot the finite, matched-PBS target budget comparison; no GPU work."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, PercentFormatter


def main(a):
    result = json.loads(Path(a.summary).read_text())
    budgets = [512, 1024, 2048, 4096]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                        'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    series = [('All 256 PBSs', result['overall'], '#172b4d', 2.6)]
    names = [('early', 'Early (34 PBSs)', '#d97706'),
             ('middle', 'Middle (45 PBSs)', '#16a085'),
             ('depth3', 'Late, 3-ply region (85 PBSs)', '#4263eb'),
             ('depth4', 'Latest region (92 PBSs)', '#aa4499')]
    for key, name, color in names:
        data = result['strata']['region'][key]
        name = name.split(' (')[0]+f" ({data['rows']} PBSs)"
        series.append((name, data, color, 1.5))
    for name, data, color, width in series:
        axes[0].plot(budgets, [data['budgets'][str(b)]['prediction_rmse'] for b in budgets],
                     'o-', label=name, color=color, lw=width, ms=4)
        axes[1].plot(budgets[:-1], [data['differences'][f'{b}-4096']['target_rmse'] for b in budgets[:-1]],
                     'o-', color=color, lw=width, ms=4)
        axes[2].plot(budgets[:-1], [data['differences'][f'{b}-4096']['root_tv'] for b in budgets[:-1]],
                     'o-', color=color, lw=width, ms=4)
    titles = ['Network error against each target budget',
              'Target change versus 4,096 updates',
              'Root action mixture change versus 4,096']
    labels = ['Weighted RMSE (utility units)', 'Weighted RMSE (utility units)',
              'Posterior-weighted total variation']
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], fontsize=11, pad=12)
        ax.set_xlabel('Local CFR-AVG updates'); ax.set_ylabel(labels[i])
        ax.set_xscale('log', base=2); ax.set_xticks(budgets if i == 0 else budgets[:-1])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(alpha=.25); ax.set_ylim(bottom=0)
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8, loc='best', frameon=False)
    fig.suptitle(f"Frozen A round {result['round']}: target and action sensitivity to search budget",
                 fontsize=15, x=.05, ha='left')
    fig.text(.05, .02,
             'Same network, beliefs, depth and refresh throughout. Deliberately spread held-out panel; '
             '4,096 updates is a reference, not an oracle or exploitability score.', fontsize=9, color='#455468')
    fig.tight_layout(rect=(.025, .055, 1, .91))
    destination = Path(a.out); destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor='white'); plt.close(fig)
    print(destination)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--summary', required=True); p.add_argument('--out', required=True)
    main(p.parse_args())
