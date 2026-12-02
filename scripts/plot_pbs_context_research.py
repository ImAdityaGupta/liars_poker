"""Small local report plot; no training, GPU work or remote artifact loads."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/pbs_context_research_20261126.json').read_text(encoding='utf8'))
fits=data.get('matched_bayesian',{})
fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
colors={'dense':'#1d6b98','game':'#c25432'}
for ax,key,title in zip(axs,('frontier','range_panel','fresh'),('Original frontier histories','Controlled range panel','Broader fresh histories')):
    for kind,label in [('dense','One M'),('game','Two-sided game')]:
        found=[v['curves'] for n,v in fits.items() if n.startswith(kind+'_aux0_')]
        if not found:continue
        steps=sorted(set.intersection(*[{r['step'] for r in curve} for curve in found]))
        values=np.array([[next(r['metrics'][key]['weighted_rmse'] for r in curve if r['step']==step) for step in steps] for curve in found])
        ax.plot(steps,values.mean(0),'o-',color=colors[kind],label=f'{label} ({len(found)} seeds)',markersize=4)
        ax.fill_between(steps,values.min(0),values.max(0),color=colors[kind],alpha=.15)
    ax.set_title(title,fontsize=11);ax.set_xlabel('Fitting updates');ax.set_ylabel('Held-out posterior RMSE')
    ax.set_xticks([0,2000,4000,6000,8000]);ax.ticklabel_format(axis='x',style='plain')
    ax.minorticks_on();ax.grid(alpha=.25);ax.grid(which='minor',alpha=.1);ax.set_axisbelow(True)
axs[0].legend(fontsize=8,loc='lower right')
fig.suptitle('Matched loss and data: prediction accuracy, not playing strength',fontsize=13)
fig.text(.5,-.035,'Shading: min–max across fitting seeds on the same held-out histories. All checkpoints shown; lower is better.',ha='center',fontsize=9)
for ext in ('png','svg'):
    fig.savefig(ROOT/f'docs/figures/pbs_context_matched_20261126.{ext}',dpi=180,bbox_inches='tight')
