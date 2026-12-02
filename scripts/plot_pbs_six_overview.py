"""Refresh the overview from the same saved live telemetry as the rank plots."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, PercentFormatter

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'docs/data/pbs_six_average_reset_20261130.json').read_text(encoding='utf-8-sig'))
rows=data['history']; reset=data['reset_after']
x=np.array([r['update'] for r in rows])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
def average(ax,values,**kwargs):
    values=np.asarray(values)
    for mask in (x<=reset,x>reset):
        ax.plot(x[mask],values[mask],**kwargs)
        kwargs.pop('label',None)
for key,color,label in [('RankHigh','#2563eb','High card'),('Pair','#ea580c','Pair')]:
    average(axes[0,0],[r['average'][key] for r in rows],label=label+' average',color=color,lw=2)
    axes[0,0].plot(x,[r['current'][key] for r in rows],label=label+' current',color=color,lw=.7,alpha=.4)
axes[0,0].set(title='Opening categories: average and current',ylabel='Opening probability (%)',ylim=(0,100))
for inds,color,label in [(range(5),'#7c3aed','High cards 1–5'),([5],'#059669','High card 6')]:
    average(axes[0,1],[sum(r['claims']['average'][i] for i in inds) for r in rows],color=color,label=label+' average')
    axes[0,1].plot(x,[sum(r['claims']['current'][i] for i in inds) for r in rows],color=color,alpha=.35,lw=.7,label=label+' current')
axes[0,1].set(title='Which high-card openings remain?',ylabel='Opening probability (%)',ylim=(0,25))
for key in ('TwoPair','Trips','FullHouse','Quads'):
    average(axes[1,0],[r['average'][key] for r in rows],label=key)
axes[1,0].set(title='Rare categories: played average',ylabel='Opening probability (%)',ylim=(0,2))
axes[1,1].plot(x,[r['seconds'] for r in rows],color='#334155',lw=.8)
axes[1,1].set(title='Full-update time (checkpoint saves excluded)',ylabel='Seconds per full update',ylim=(20,35))
for ax in axes.flat:
    ax.set(xlabel='Completed CFR+ updates',xlim=(100,x[-1]))
    ax.axvline(reset+.5,color='#9333ea',ls=':',lw=1.5)
    ax.axvspan(reset+.5,x[-1],color='#fef3c7',alpha=.35)
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12)
    ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
for ax in (axes[0,0],axes[0,1],axes[1,0]):
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.legend(fontsize=8)
fig.suptitle(f'Uniform six plies + 10M selected edges — through update {x[-1]:,}\n'
              'Purple boundary: averages restart after 2,262; full-tree averaging adds update cost.',fontsize=13)
for ext in ('png','svg'):
    fig.savefig(root/f'docs/figures/pbs_fixed_six_review_20261130.{ext}',dpi=160)
print(f'Overview refreshed through {x[-1]}')
