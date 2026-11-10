"""Render the frozen-round49 compute curve from saved evaluation results."""
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--precision', action='store_true')
args = p.parse_args()
kind = 'precision' if args.precision else 'extended'
report = json.loads((root / f'docs/data/pbs55_search_budget_round49_{kind}_20261107.json').read_text(encoding='utf-8-sig'))
rows = sorted(report['evaluations'], key=lambda r: r['updates'])
x = np.array([r['updates'] for r in rows])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

def curve(ax, values, intervals, label, color):
    y = np.array(values)
    ci = np.array(intervals)
    ax.errorbar(x, y, yerr=np.stack([y-ci[:, 0], ci[:, 1]-y]),
                fmt='o-', capsize=4, linewidth=2, markersize=5, color=color, label=label)

curve(axes[0], [r['balanced_win_percent'] for r in rows],
      [r['balanced_ci95'] for r in rows], 'Balanced', '#4054b2')
axes[0].set_title('Average across seats')
for seat, color in ((0, '#167c80'), (1, '#c66b28')):
    curve(axes[1], [r['seats'][seat]['win_percent'] for r in rows],
          [r['seats'][seat]['ci95'] for r in rows], f'P{seat+1}', color)
axes[1].set_title('Separate seats')
axes[1].legend(frameon=False)
for ax in axes:
    ax.set_xscale('log', base=2)
    ax.set_xticks(x, [f'{v:,}' for v in x])
    ax.set_xlabel('CFR+ updates per local solve')
    ax.set_ylabel('Win rate vs hybrid74k (%)')
    ax.axhline(50, color='#777777', linestyle='--', linewidth=1)
    ax.grid(axis='both', alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
counts = {r['seats'][0]['games'] for r in rows}
assert len(counts) == 1
fig.suptitle(f'Round 49: search-budget curve\n{counts.pop()} trajectories per seat; 95% sampling intervals', fontsize=13)
suffix = '_precision' if args.precision else ''
path = root / f'docs/figures/pbs55_round49_search_budget{suffix}_20261107.png'
fig.savefig(path, dpi=170)
plt.close(fig)
print(path)
