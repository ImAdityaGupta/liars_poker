"""Small local figure and derived statistics for the saved-artifact recipe audit."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
a=json.loads((root/'docs/data/pbs30_recipe_audit_20261104.json').read_text())
train=a['training'];total=train['collection_seconds']+train['fit_seconds']
fig,axes=plt.subplots(1,3,figsize=(15,4.4),gridspec_kw={'width_ratios':[1.9,1,1.3]})
fig.patch.set_facecolor('white')
ax=axes[0];x=np.arange(30);y=[train['by_last'][str(k)] for k in x]
blocks=[(0,5,'High card','#c7d2fe'),(5,10,'Pair','#bae6fd'),(10,20,'Two pair','#a7f3d0'),
        (20,25,'Trips','#fde68a'),(25,30,'Quads','#fecaca')]
for lo,hi,label,color in blocks:
    ax.bar(x[lo:hi]+1,y[lo:hi],color=color,edgecolor='white',width=.9,label=label)
    ax.axvline(lo+.5,color='#94a3b8',lw=.7)
ax.set(xlabel='Latest claim (1-based)',ylabel='Saved target rows',title='Where training targets came from',xticks=[1,5,10,15,20,25,30])
ax.ticklabel_format(axis='y',style='sci',scilimits=(3,3));ax.legend(fontsize=8,ncol=2)
ax=axes[1];p=100*train['fit_seconds']/total
ax.barh(['Collection','Fitting'],[100-p,p],color=['#334155','#0891b2'])
for i,v in enumerate([100-p,p]):ax.text(v+1,i,f'{v:.1f}%',va='center',fontsize=10)
ax.set(xlim=(0,115),xlabel='Share of training time (%)',title='Where compute went')
ax=axes[2]
for name,label,color in [('positive_own','Positive own reach','#0284c7'),('zero_own_but_possible','Zero own reach, possible','#dc2626')]:
    ax.plot([r['round'] for r in a['snapshots']],[r['metrics'][name]['rmse'] for r in a['snapshots']],
            marker='o',label=label,color=color)
ax.set(xlabel='Training round',ylabel='RMSE against saved targets',title='Errors on counterfactual hands',yscale='log')
ax.legend(fontsize=8)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('PBS30 recipe audit — saved data only; target error is not equilibrium-value error',fontsize=13)
fig.tight_layout();fig.savefig(root/'docs/figures/pbs30_recipe_audit_20261104.png',dpi=170);plt.close(fig)
p0=4010/8192;p1=3996/8192
gap=100*(1-p0-p1);se=100*math.sqrt((p0*(1-p0)+p1*(1-p1))/8192)
derived=dict(training_fit_percent=p,head_to_head_gap_percent=gap,
             head_to_head_gap_normal_ci95=[gap-1.96*se,gap+1.96*se],
             boundary_rows_30={str(d):math.comb(29,d) for d in (2,3,4)},
             boundary_rows_69={str(d):math.comb(68,d) for d in (2,4)},
             mean_fallback_events_per_start=train['fallbacks']/train['episodes'])
(root/'docs/data/pbs30_recipe_audit_derived_20261104.json').write_text(json.dumps(derived,indent=2))
print(json.dumps(derived,indent=2))
