"""Plot saved timing metadata; no game simulation or GPU work."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'artifacts/cfr69_q_four_claim_pilot_20261024/overview.json').read_text())
reports = data['reports']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': '#f8fafc',
                     'axes.facecolor': '#f8fafc'})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={'width_ratios': [1, 1.35]})
labels = ['4 workers', '8 workers', '16 workers']
keys = ['long_4_32', 'long_8_32', 'long_16_32']
times = [reports[k]['full_column_hours'] for k in keys]
bars = axes[0].bar(labels, times, color=['#94a3b8', '#0284c7', '#94a3b8'], width=.65)
axes[0].bar_label(bars, labels=[f'{x:.2f} h' for x in times], padding=5)
axes[0].set(ylabel='Projected hours for 864,501 histories', ylim=(0,4), title='More workers stopped helping')
axes[0].text(.02, .96, '24 workers: GPU out of memory', transform=axes[0].transAxes,
             va='top', color='#9f1239', fontsize=9)
variants = [('Standard FP32, 16 rollouts', 'long_8_32'),
            ('4 rollouts (less precision)', 'long_8_32_r4'),
            ('TF32 (changes some actions)', 'long_8_32_tf32'),
            ('Shared draws across hand pairs', 'shared_d1_4096'),
            ('Terminal special case', 'terminal_4096')]
v = [reports[k]['full_column_hours'] for _, k in variants]
bars = axes[1].barh([l for l, _ in variants], v,
                    color=['#0284c7', '#cbd5e1', '#cbd5e1', '#cbd5e1', '#cbd5e1'], height=.65)
axes[1].bar_label(bars, labels=[f'{x:.2f} h' for x in v], padding=4)
axes[1].invert_yaxis()
axes[1].set(xlabel='Projected hours per responder column', xlim=(0,3.6), title='Keep quality unless the saving justifies it')
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis='y' if ax is axes[0] else 'x', alpha=.15)
fig.suptitle('Four-action P2: continuation cost on one RTX 5090', fontsize=15, weight='bold', y=1.02)
fig.text(.01, -.02, 'Measured on 4,096 stratified histories, every compatible hand pair. Projections, not full-column runs.\n'
         'Q09 first reply + B thereafter; full receding D1 opponent. 16 rollouts unless labelled otherwise.',
         color='#475569', fontsize=9)
fig.tight_layout()
dest = ROOT / 'docs/figures/cfr69_p2_four_action_cost_20261024.png'
fig.savefig(dest, dpi=180, bbox_inches='tight')
print(dest)
