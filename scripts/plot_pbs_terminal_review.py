"""Static figure from measured terminal timings and saved replay metadata."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter
import numpy as np

root=Path('artifacts/pbs_numerical_review_20261114')
rows=[]
for p in root.rglob('terminal_results.json'):rows.extend(json.loads(p.read_text()).get('records',[]))
remaining=sorted({r['remaining'] for r in rows})
best=[min(r['projected_512_seconds_per_root'] for r in rows if r['remaining']==n) for n in remaining]
single=[next(r['projected_512_seconds_per_root'] for r in rows if r['remaining']==n and r['batch']==1) for n in remaining]
coverage=json.loads((root/'final/ply_coverage.json').read_text())
plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'width_ratios':[1.08,1]})
ax=axes[0]
ax.plot(remaining,single,'o--',color='#e69538',label='One PBS at a time',linewidth=2)
ax.plot(remaining,best,'o-',color='#168c86',label='Best measured batch: per PBS',linewidth=2.5)
ax.set(yscale='log',xlabel='Legal raises remaining',ylabel='Seconds per PBS for 512 CFR+ updates',
       title='Complete terminal solving on RTX 5090',xticks=remaining,ylim=(.001,20))
ax.yaxis.set_major_locator(FixedLocator([.001,.01,.1,1,10]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
ax.grid(True,which='major',alpha=.25);ax.grid(True,which='minor',alpha=.10)
ax.legend(loc='upper left',fontsize=9)
for x,y in zip(remaining,best):ax.annotate(f'{y:.3g}s',(x,y),xytext=(0,-17),textcoords='offset points',ha='center',fontsize=9)
ax=axes[1];labels=['1–4','5–8','9–12','13+'];x=np.arange(4);w=.36
for name,offset,color,title in [('ordinary',-w/2,'#168c86','Ordinary labels'),('query',w/2,'#625acb','Extra query labels')]:
    counts=[r['rows'] for r in coverage[name] if r['ply'][0]>0]
    values=np.array(counts)/sum(counts)*100
    bars=ax.bar(x+offset,values,w,label=title,color=color)
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.2f}%',ha='center',fontsize=9)
ax.set(xticks=x,xticklabels=labels,xlabel='Public ply (both seats combined)',ylabel='Share of retained non-opening labels (%)',
       ylim=(0,100),title='Extra queries mostly supervise later searches')
ax.set_yticks(np.arange(0,101,20));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=9)
fig.suptitle('PBS audit: solve cost and supervision allocation are different axes',fontsize=15,fontweight='bold',y=1.01)
fig.text(.02,.005,'512-update costs mostly projected from 64-update timings; excludes setup/scoring. Replay shares are not game visitation probabilities.',fontsize=9,color='#555555')
fig.tight_layout(rect=(0,.055,1,.97))
path=Path('docs/figures/pbs55_terminal_and_supervision_20261114.png');fig.savefig(path,dpi=170,bbox_inches='tight')
print(path)
