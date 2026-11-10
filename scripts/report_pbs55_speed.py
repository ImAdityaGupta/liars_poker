"""Small local figures from saved GPU measurements; no training or remote work."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
data = json.loads((root/'docs/data/pbs55_speed_20261107.json').read_text(encoding='utf-8-sig'))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
colors = ['#667085', '#d79a29', '#1b998b']
cached = [r for r in data['cache_parity'] if r['actor'] == 0]
compact = [r for r in data['compact_boundary'] if r['actor'] == 0]
times = [[r['baseline']['seconds'] for r in cached], [r['cached']['seconds'] for r in cached],
         [r['optimized']['seconds'] for r in compact]]
x = np.arange(3); width = .25
for i, (name, values) in enumerate(zip(['Original wide', 'Wide + range cache', 'Compact 616'], times)):
    bars = axes[0].bar(x+(i-1)*width, values, width, label=name, color=colors[i])
    axes[0].bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
axes[0].set(xticks=x, xticklabels=['Early (index 8)', 'Middle (32)', 'Late (56)'],
            ylabel='Seconds: 8 roots × 512 CFR+ updates', title='Complete local solves, same batch size')
axes[0].set_ylim(0, 18); axes[0].legend(fontsize=8)
fits = {r['model']: r['heldout'] for r in data['fits']}
scores = [data['original_audit'], fits['wide_fresh'], fits['compact616']]
labels = ['All hands', 'Reach weighted', 'Early', 'Middle', 'Late']; keys = ['all', 'reachable', 'early', 'middle', 'late']
x = np.arange(len(keys))
for i, (name, score) in enumerate(zip(['Original trained wide', 'Fresh wide, 8k fit', 'Fresh compact, 8k fit'], scores)):
    axes[1].bar(x+(i-1)*width, [score[k] for k in keys], width, color=colors[i], label=name)
axes[1].set(xticks=x, xticklabels=labels, ylabel='RMSE in signed utility',
            title='Same held-out bootstrap targets; not oracle values')
axes[1].tick_params(axis='x', labelrotation=20); axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_axisbelow(True); ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('5v5 PBS speed screen · frozen round 59 · RTX 5090', fontsize=14)
fig.savefig(root/'docs/figures/pbs55_speed_20261107.png', dpi=180)
plt.close(fig)
