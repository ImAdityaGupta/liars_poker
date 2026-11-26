"""Plot the finite saved-PBS model screen without loading training replay."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'artifacts/pbs55_saved_models_20261110/results.json').read_text())
models = data['models']
names = [
    ('vector_mlp_both', 'MLP: factors + marginals'),
    ('vector_mlp_factors_only', 'MLP: remove marginals'),
    ('vector_mlp_marginals_only', 'MLP: remove factors'),
    ('ridge_plus_vector_mlp', 'Linear + MLP residual'),
    ('tree_depth6', 'Boosted trees: depth 6'),
    ('scalar_mlp', 'Shared scalar MLP'),
    ('tree_depth4', 'Boosted trees: depth 4'),
    ('ridge', 'Linear regression'),
]
colors = ['#176b87', '#279d95', '#90b24b', '#9b6da8', '#cb7d39', '#8e7796', '#b59064', '#7e8c95']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={'width_ratios': [1.1, 1]})
ax = axes[0]
values = [models[key]['test']['rmse'] for key, _ in names]
bars = ax.barh(range(len(names)), values, color=colors, height=.66)
ax.set_yticks(range(len(names)), [label for _, label in names])
ax.invert_yaxis()
ax.bar_label(bars, fmt='%.4f', padding=4, fontsize=9)
ax.set_xlim(0, .305)
ax.xaxis.set_major_locator(MultipleLocator(.05))
ax.xaxis.set_minor_locator(AutoMinorLocator(5))
ax.grid(axis='x', which='major', alpha=.23)
ax.grid(axis='x', which='minor', alpha=.08)
ax.set_axisbelow(True)
ax.set_xlabel('Held-out weighted RMSE (lower is better)')
ax.set_title('Same 2,048 test positions; one seed', loc='left', fontweight='bold')
ax = axes[1]
for (key, label), color in zip(names[:4], colors[:4]):
    curve = models[key]['fit']['curve']
    ax.plot([p['step'] for p in curve], [p['rmse'] for p in curve], label=label,
            color=color, linewidth=1.8)
ax.set_ylim(.12, .195)
ax.set_xlim(0, 8200)
ax.xaxis.set_major_locator(MultipleLocator(2000))
ax.xaxis.set_minor_locator(AutoMinorLocator(4))
ax.yaxis.set_major_locator(MultipleLocator(.02))
ax.yaxis.set_minor_locator(AutoMinorLocator(4))
ax.grid(which='major', alpha=.23)
ax.grid(which='minor', alpha=.08)
ax.set_xlabel('Fitting updates')
ax.set_ylabel('Validation weighted RMSE')
ax.set_title('Fitting curves: not converged endpoints', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=9, loc='upper right')
fig.suptitle('Saved B30 labels: input removal and model-family screen', x=.03, ha='left', fontsize=16, fontweight='bold')
fig.text(.03, .025, 'No new games or search targets. RMSE uses equal PBS/seat weights and 90% posterior + 10% coverage over hands.\n'
         'Scalar models train on sampled hand rows; vector MLPs use all hands. This measures target fitting, not policy strength.',
         color='#52636f', fontsize=9)
fig.tight_layout(rect=[0, .10, 1, .93])
path = ROOT / 'docs/figures/pbs55_saved_models_20261110.png'
fig.savefig(path, dpi=180, facecolor='white')
print(path)
