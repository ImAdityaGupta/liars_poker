"""Plot the finite round comparison from its small downloaded JSON evidence."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def main():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root/'docs/data/pbs55_round_speed_20261107.json').read_text(encoding='utf-8-sig'))
    colors = {'wide': '#667085', 'compact_shared': '#158a84'}
    labels = {'wide': 'Original wide', 'compact_shared': 'Compact + shared work'}
    totals = {}
    for name in colors:
        rows = [r for r in data['rounds'] if r['variant'] == name]
        totals[name] = dict(rounds=len(rows),
            seconds=sum(r['training_seconds']+r['save_seconds'] for r in rows),
            collection_seconds=sum(r['collection']['seconds'] for r in rows),
            fitting_seconds=sum(r['fit']['seconds'] for r in rows),
            targets=sum(r['collection']['targets'] for r in rows),
            episodes=sum(r['collection']['episodes'] for r in rows))
    complete = all(t['rounds'] == data['config']['rounds'] for t in totals.values())
    ratio = totals['wide']['seconds']/totals['compact_shared']['seconds'] if complete else None
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
    for j, name in enumerate(colors):
        rows = [r for r in data['rounds'] if r['variant'] == name]
        x = np.array([r['round'] for r in rows])+(j-.5)*.35
        collect = np.array([r['collection']['seconds'] for r in rows])/60
        fit = np.array([r['fit']['seconds'] for r in rows])/60
        total = np.array([r['training_seconds']+r['save_seconds'] for r in rows])/60
        axes[0].bar(x, collect, .32, color=colors[name], label=labels[name])
        axes[0].bar(x, fit, .32, bottom=collect, color=colors[name], hatch='///', edgecolor='white')
        axes[0].bar(x, np.maximum(0, total-collect-fit), .32, bottom=collect+fit, color='#cbd5e1')
        for xx, yy in zip(x, total):
            axes[0].text(xx, yy+.07, f'{yy:.2f}', ha='center', va='bottom', fontsize=9)
        axes[1].plot([r['round'] for r in rows],
            [r['collection']['targets']/r['collection']['seconds'] for r in rows],
            '-o', color=colors[name], label=labels[name])
    axes[0].set(xlabel='Training round', ylabel='Minutes including fitting and saving',
        title='Complete rounds: 128 trajectories, 512 search updates')
    axes[1].set(xlabel='Training round', ylabel='PBS targets / collection second',
        title='Useful target throughput; trajectories can differ')
    for ax in axes:
        ax.xaxis.set_major_locator(MultipleLocator(1)); ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.22); ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=9)
    note = '' if ratio is None else f' | measured total speedup {ratio:.2f}x'
    fig.suptitle('5v5 PBS complete-round comparison'+note, fontsize=14)
    fig.savefig(root/'docs/figures/pbs55_round_speed_20261107.png', dpi=180)
    plt.close(fig)
    if data.get('evaluations'):
        fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
        for j, row in enumerate(data['evaluations']):
            y = np.arange(2)+(j-.5)*.17
            means = np.array([s['win_percent'] for s in row['seats']])
            bounds = np.array([s['ci95'] for s in row['seats']])
            ax.errorbar(means, y, xerr=np.vstack((means-bounds[:, 0], bounds[:, 1]-means)),
                fmt='o', capsize=4, color=colors[row['variant']], label=labels[row['variant']])
            for xx, yy in zip(means, y): ax.annotate(f'{xx:.2f}%', (xx, yy), xytext=(0, 9),
                textcoords='offset points', ha='center', fontsize=9)
        ax.set(yticks=[0, 1], yticklabels=['P1', 'P2'], xlabel='Win rate against frozen 74k (%)',
            ylim=(-.5, 1.5), title='Short quality screen: 256 trajectories per seat, 95% CIs')
        ax.xaxis.set_major_locator(MultipleLocator(1)); ax.xaxis.set_minor_locator(MultipleLocator(.25))
        ax.grid(axis='x', which='major', alpha=.3); ax.grid(axis='x', which='minor', alpha=.1)
        ax.spines[['top', 'right']].set_visible(False); ax.legend(loc='upper right')
        fig.savefig(root/'docs/figures/pbs55_round_speed_quality_20261107.png', dpi=180)
        plt.close(fig)
    print(json.dumps({'totals': totals, 'speedup': ratio,
        'evaluations': data.get('evaluations'), 'paired_quality': data.get('paired_quality')}, indent=2))


if __name__ == '__main__': main()
