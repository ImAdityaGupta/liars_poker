"""Document the production averaging boundary from saved dashboard telemetry."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, PercentFormatter

root = Path(__file__).resolve().parents[1]
data = json.loads((root / 'docs/data/pbs_six_average_reset_20261130.json').read_text(encoding='utf-8-sig'))
rows = data['history']
reset = data['reset_after']
last = rows[-1]['update']
fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), layout='constrained')
for column, (key, title) in enumerate([('RankHigh', 'High-card openings'), ('Pair', 'Pair openings')]):
    for row, left in enumerate([100, reset - 120]):
        ax = axes[row, column]
        ax.plot([r['update'] for r in rows], [r['current'][key] for r in rows],
                color='#98a2b3', lw=1.1, label='Current iterate (regrets retained)')
        for mask, color, label in [(lambda u: u <= reset, '#2563eb', 'Old linear average'),
                                   (lambda u: u > reset, '#d97706', 'New linear average')]:
            subset = [r for r in rows if mask(r['update'])]
            ax.plot([r['update'] for r in subset], [r['average'][key] for r in subset],
                    color=color, lw=2, label=label)
        ax.axvline(reset + .5, color='#7c3aed', ls='--', lw=1.5)
        ax.axvspan(reset + .5, last, color='#fef3c7', alpha=.5)
        if row:
            visible = [r[k][key] for r in rows if r['update'] >= left for k in ('current', 'average')]
            lo, hi = min(visible), max(visible)
            pad = max((hi-lo)*.15, .1)
            ax.set_ylim(lo-pad, hi+pad)
            ax.text(.03, .95, 'Reset after 2,262\n2,263: weight 1; 2,264: weight 2',
                    transform=ax.transAxes, va='top', fontsize=9,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
        ax.set(title=title + (' — reset detail' if row else ''), xlim=(left, last),
               xlabel='Completed CFR+ updates (global counter)', ylabel='Opening probability (%)')
        ax.grid(alpha=.25)
        ax.grid(which='minor', alpha=.1)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_major_formatter(PercentFormatter(100))
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
fig.suptitle(f'Averages restarted; regrets preserved — through update {last:,}\n'
             'Blue and orange are separate averaging windows, not one continuous policy average.', fontsize=13)
for ext in ('png', 'svg'):
    fig.savefig(root / f'docs/figures/pbs_six_average_reset_20261130.{ext}', dpi=160)
print(json.dumps({'latest_update': last, 'new_average_updates': last-reset, 'utc': data['utc']}))
