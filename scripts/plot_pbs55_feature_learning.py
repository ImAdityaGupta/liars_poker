"""Plot the first six active hours from the saved research summary."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('artifacts/pbs55_call_features_20261109')
summary_path=root/'summary_at_6h.json'
if not summary_path.exists():summary_path=root/'summary.json'
s=json.loads(summary_path.read_text())
tr=s['training'];es=s['evaluations']
baseline=json.loads(Path('artifacts/pbs55_fresh_completed_summary.json').read_text())['evaluations'][-1]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
x=[e['training_seconds']/3600 for e in es]
ax=axes[0,0]
y=np.array([e['balanced_win_percent'] for e in es]);ci=np.array([e['balanced_ci95'] for e in es])
ax.errorbar(x,y,yerr=np.stack((y-ci[:,0],ci[:,1]-y)),fmt='o-',capsize=4,color='#2563eb',label='Feature / query learning')
ax.axhline(50,color='#64748b',ls=':',label='Parity with hybrid')
ax.axhline(baseline['balanced_win_percent'],color='#d97706',ls='--',label='Previous run, final round 43')
ax.axhspan(*baseline['balanced_ci95'],color='#d97706',alpha=.09)
ax.set(title='A. Playing strength has not clearly improved',xlabel='Cumulative training hours',ylabel='Balanced wins vs hybrid 74k (%)')
ax.legend(fontsize=9,loc='lower right')
ax=axes[0,1]
for seat,color in ((0,'#0891b2'),(1,'#9333ea')):
    y=np.array([e['seats'][seat]['win_percent'] for e in es]);ci=np.array([e['seats'][seat]['ci95'] for e in es])
    ax.errorbar(x,y,yerr=np.stack((y-ci[:,0],ci[:,1]-y)),fmt='o-',capsize=4,color=color,label=f'P{seat+1}')
ax.axhline(50,color='#64748b',ls=':');ax.legend()
ax.set(title='B. P2 remains the weaker seat',xlabel='Cumulative training hours',ylabel='Seat win rate (%)')
ax=axes[1,0];tx=[r['training_seconds']/3600 for r in tr]
for values,label,color in (([r['fit']['initial_rmse']['all'] for r in tr],'Changing held-out labels: before fit','#94a3b8'),
                           ([r['fit']['rmse']['all'] for r in tr],'Changing held-out labels: after fit','#2563eb'),
                           ([r['fixed_after']['all'] for r in tr],'Fixed round-1 labels (256 PBSs)','#d97706')):
    ax.plot(tx,values,'o-',label=label,color=color,ms=4)
ax.legend(fontsize=9);ax.set(title='C. Approximate value fitting improves',xlabel='Cumulative training hours',ylabel='Belief-weighted RMSE')
ax=axes[1,1]
labels=['Self-play targets','Search-query labels','Refresh old labels','Network fitting','Evaluation']
minutes=[sum(r['collection']['seconds'] for r in tr)/60,sum(r['teacher']['seconds'] for r in tr)/60,
         sum(r['teacher']['old_refresh']['seconds'] for r in tr)/60,sum(r['fit']['seconds'] for r in tr)/60,
         s['active']['evaluation_seconds']/60]
ax.barh(labels[::-1],minutes[::-1],color=['#64748b','#14b8a6','#f59e0b','#8b5cf6','#2563eb'])
for i,v in enumerate(minutes[::-1]):ax.text(v+2,i,f'{v:.1f} min',va='center')
ax.set_xlim(0,245);ax.set(title='D. Search / target collection dominates cost',xlabel='Total minutes across 14 rounds')
for ax in axes.flat:ax.grid(alpha=.17);ax.set_axisbelow(True)
fig.suptitle('5v5 feature / query learning: first six active hours',fontsize=16)
fig.supxlabel('Matches use 4,096 search updates / refresh 4. Whiskers: 95% sampling CIs. Head-to-head, not exploitability.',fontsize=10)
out=Path('docs/figures/pbs55_feature_learning_6h_20261109.png')
fig.savefig(out,dpi=160);print(out)
