"""Report figure from compact JSON results; no checkpoint/model loading."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('artifacts/pbs_ply4_study_20261114')
fits=json.loads((root/'fit_results.json').read_text())
paired=json.loads((root/'paired_analysis.json').read_text())
data=json.loads((root/'data_results.json').read_text())
arms=['historical_refit','historical_ply4_boost','fresh_ply4']
names=['More old-data\nfitting','More weight on\nold ply-4 data','Fresh ply-4\ntargets']
colors=['#94a3b8','#2563eb','#0d9488']
seeds=[141830,141831]
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
baseline=next(iter(paired['paired_comparisons'].values()))['reference_rmse']
ax=axs[0,0]
for i,(arm,color) in enumerate(zip(arms,colors)):
    vals=[paired['paired_comparisons'][f'{arm}_{s}']['balanced_rmse'] for s in seeds]
    ax.bar(i,np.mean(vals),color=color,width=.6)
    ax.scatter([i-.06,i+.06],vals,color='#0f172a',s=24,zorder=3)
    ax.text(i,max(vals)+.002,f'{np.mean(vals):.4f}',ha='center',fontsize=10)
ax.axhline(baseline,color='#d97706',linestyle='--',label=f'Frozen B12: {baseline:.4f}')
ax.set_xticks(range(3),names);ax.set_ylabel('Hand-weighted RMSE (lower is better)')
ax.set_title('Fresh ply-4 test: balanced across cost / sampling groups')
ax.legend(frameon=False,fontsize=9)
ax=axs[0,1];x=np.arange(3);width=.19
for j,(label,color) in enumerate(zip(['B12',*arms],['#d97706',*colors])):
    vals=[fits['baseline'][f'fresh0/ply{p}']['rmse'] if label=='B12' else np.mean([fits['arms'][f'{label}_{s}']['test'][f'fresh0/ply{p}']['rmse'] for s in seeds]) for p in (4,6,8)]
    ax.bar(x+(j-1.5)*width,vals,width,color=color,label=label.replace('historical_','old ').replace('_',' '))
ax.set_xticks(x,['Ply 4','Ply 6','Ply 8']);ax.set_ylabel('RMSE against historical labels')
ax.set_title('Retention on historical public-history test rows');ax.legend(frameon=False,fontsize=8)
ax=axs[1,0];x=np.arange(4)
for arm,color,label in [('B12','#d97706','Frozen B12'),('historical_ply4_boost','#2563eb','Old ply-4 boost'),('fresh_ply4','#0d9488','Fresh ply-4')]:
    vals=[fits['baseline'].get(f'fresh1/zone{z}',{}).get('rmse',np.nan) if arm=='B12' else np.mean([fits['arms'][f'{arm}_{s}']['test'].get(f'fresh1/zone{z}',{}).get('rmse',np.nan) for s in seeds]) for z in range(4)]
    ax.plot(x,vals,marker='o',color=color,label=label)
ax.set_xticks(x,['Index <23','23–44','45–55','56+']);ax.set_ylabel('Fresh ply-4 held-out RMSE')
ax.set_xlabel('Latest-claim index — every position here is still public ply 4')
ax.set_title('Where additional supervision helps');ax.legend(frameon=False,fontsize=9)
ax=axs[1,1]
checks=data['checks'];x=np.arange(len(checks))
ax.bar(x,[c['target_rmse'] for c in checks],color='#7c3aed',width=.55,label='Teacher target change at 4× updates')
ax.set_xticks(x,[f"Index {c['last']}\nn={c['rows']}" for c in checks]);ax.set_ylabel('Hand-weighted target RMSE')
ax.set_title('Small teacher-budget stability check');ax.legend(frameon=False,fontsize=9)
for ax in axs.flat:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.22);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
fig.suptitle('Opening-frontier supervision · frozen B12 · two fitting seeds\nRegression diagnostic; no whole-game playing-strength claim',fontsize=15,weight='bold')
target=Path('docs/figures/pbs_ply4_supervision_study_20261114.png')
fig.savefig(target,dpi=170)
print(target)
