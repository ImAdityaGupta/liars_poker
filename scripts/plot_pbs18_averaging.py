"""Exact fixed-tree continuation and cold-start comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'docs/data/pbs18_averaging_continuation_20261125.json').read_text())
fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
for arm,color,label in [('historical','#2563eb','Continue: average including all earlier iterations'),
                        ('fresh_window','#059669','Same continued solve: average of new iterations only')]:
    rows=[r for r in data['rows'] if r['arm']==arm and r['new_updates']>0]
    ax.plot([r['new_updates'] for r in rows],[r['gap_percent'] for r in rows],marker='o',color=color,label=label)
row=next(r for r in data['rows'] if r['arm']=='cold512')
ax.scatter([512],[row['gap_percent']],s=85,marker='D',color='#dc2626',label='Cold start: 512 updates on the identical final tree',zorder=5)
ax.annotate(f"Cold 512: {row['gap_percent']:.4g}%",(512,row['gap_percent']),xytext=(12,10),
            textcoords='offset points',color='#dc2626')
ax.set_xscale('log',base=2);ax.set_yscale('log')
xs=data['manifest']['checkpoints'];ax.set_xticks(xs,labels=[f'{x:,}' for x in xs])
ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
ax.yaxis.set_minor_locator(LogLocator(base=10,subs=range(2,10)));ax.yaxis.set_minor_formatter(NullFormatter())
ax.grid(which='major',alpha=.35);ax.grid(which='minor',alpha=.13)
ax.set(xlabel='Additional CFR+ updates on the fixed 45,710-edge tree',ylabel='Exact whole-game gap (%)',
       title='18 claims: retained regrets, two averages, and a cold start')
ax.legend(loc='lower left',fontsize=8,framealpha=1)
ax.spines[['right','top']].set_visible(False)
fig.savefig(root/'docs/figures/pbs18_averaging_continuation_20261125.png',dpi=170)
print('docs/figures/pbs18_averaging_continuation_20261125.png')
