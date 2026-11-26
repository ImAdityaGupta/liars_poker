"""Small static research figure from saved exact-evaluation JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/pbs18_persistent_20261125.json').read_text())
extra=json.loads((ROOT/'docs/data/pbs18_persistent_frozen_20261125.json').read_text())
data['rows'] += [r for r in extra['rows'] if r['arm']=='uniform4']
extension=json.loads((ROOT/'docs/data/pbs18_persistent_extension_20261125.json').read_text())
colors={'persistent':'#2563eb','reset_average':'#059669','legacy_reset':'#dc2626','fixed_final_tree':'#7c3aed','uniform4':'#b45309'}
names={'persistent':'Keep historical average','reset_average':'Restart average, keep regrets',
       'legacy_reset':'Also reset frontier regrets','fixed_final_tree':'Same final tree, cold start','uniform4':'Uniform four-ply, cold start'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(13.5,5.3),layout='constrained')
for arm in colors:
    rows=[r for r in data['rows'] if r['arm']==arm and (r['phase'].startswith('final') or arm in ('fixed_final_tree','uniform4'))]
    axes[0].plot([r['edge_updates']/1e6 for r in rows],[r['gap_percent'] for r in rows],marker='o',ms=4,
                 color=colors[arm],label=names[arm])
for arm in ('persistent','reset_average'):
    rows=[r for r in extension['rows'] if r['arm']==arm]
    axes[1].plot([r['edges'] for r in rows],[r['gap_percent'] for r in rows],marker='o',color=colors[arm],label=names[arm])
    for r in rows[1:]:
        axes[1].annotate(f"{r['gap_percent']:.4g}%",(r['edges'],r['gap_percent']),xytext=(5,7),textcoords='offset points',fontsize=9,color=colors[arm])
axes[0].set(xlabel='Cumulative public-edge updates (millions)',ylabel='Exact whole-game gap (%)',
            title='Same ~5,714-edge budget: averaging and initialization')
axes[1].set(xlabel='Expanded public edges',ylabel='Exact whole-game gap (%)',
            title='Reload checkpoint, grow, and continue training')
for ax in axes:
    ax.set_xscale('log');ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=range(2,10)));ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major',alpha=.35);ax.grid(which='minor',alpha=.12)
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
axes[1].set_xticks([5714,11428,22856,45712],labels=['5.7k','11.4k','22.9k','45.7k'])
axes[0].legend(fontsize=8,loc='center left',framealpha=1);axes[1].legend(fontsize=8,loc='lower left',framealpha=1)
fig.suptitle('18-claim persistent CFR+: exact best responses, no sampling error',fontsize=14)
fig.savefig(ROOT/'docs/figures/pbs18_persistent_20261125.png',dpi=170)
print('docs/figures/pbs18_persistent_20261125.png')
