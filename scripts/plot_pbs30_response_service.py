"""Small, local plotting-only report from downloaded benchmark JSON."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    source = Path('docs/data/pbs30_response_service_20261104')
    data = json.loads((source/'v5'/'panel_summary.json').read_text())
    final = json.loads((source/'v7'/'panel_summary.json').read_text())
    rows = [r for r in data['results'] if r['label'] == 'legacy128'] + final['results']
    with np.load(source/'v5'/'conditional64_q.npz') as a, np.load(source/'v7'/'conditional64_q.npz') as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    labels = dict(exact512='Full opening sum\n512 states', legacy128='Previous D1\n128 prior samples',
                  conditional32='Integrated D1\n32 conditional', conditional64='Integrated D1\n64 conditional')
    colors = {'exact512': '#718096', 'legacy128': '#d97736', 'conditional32': '#559fc2', 'conditional64': '#177d72'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.facecolor': '#fafbfc', 'axes.facecolor': '#fafbfc'})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
    x = np.arange(len(rows))
    axes[0].bar(x, [r['seconds'] for r in rows], color=[colors[r['label']] for r in rows], width=.65)
    axes[0].set_xticks(x, [labels[r['label']] for r in rows], fontsize=8)
    axes[0].set_ylabel('Seconds for complete query panel')
    axes[0].set_title('Construction cost')
    for i, r in enumerate(rows):
        axes[0].text(i, r['seconds'], f"{r['seconds']:.1f}s", ha='center', va='bottom', fontsize=9)
    claims = [s['claim'] for s in rows[0]['stats']]
    for r in rows:
        stats = r['stats']
        axes[1].plot(range(len(claims)), [max(1e-8, s['weighted_rmse']) for s in stats], 'o-',
                     color=colors[r['label']], label=labels[r['label']].replace('\n', ': '))
        axes[2].plot(range(len(claims)), [100*s['reference_objective_loss'] for s in stats], 'o-',
                     color=colors[r['label']])
    axes[1].set_yscale('log')
    axes[1].set_title('All-action value error')
    axes[1].set_ylabel('Hand-weighted RMSE; numerical zero at 1e−8')
    axes[1].legend(fontsize=8, loc='best')
    axes[2].set_title('Cost of selected action errors')
    axes[2].set_ylabel('D1 objective loss (percentage points)')
    for ax in axes[1:]:
        ax.set_xticks(range(len(claims)), [f'Claim {c}' for c in claims])
        ax.set_xlabel('Observed P1 opening (zero-based index)')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', which='major', color='#d8dfe5', linewidth=.8)
        ax.grid(axis='y', which='minor', color='#e8edf1', linewidth=.45)
    fig.suptitle('PBS30 D1 queries: one reproducible numerical target, exact reference at the opening', fontsize=13)
    dest = Path('docs/figures/pbs30_integrated_d1_20261104.png')
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    print(dest)


if __name__ == '__main__':
    main()
