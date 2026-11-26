"""Small report figure from downloaded JSONs; no model/checkpoint loading."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('artifacts/pbs_query_revamp_20261114')
old=json.loads((root/'smoke_results.json').read_text())
new=json.loads((root/'corrected_results.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
colors=['#2563eb','#0d9488','#94a3b8'];names=['Opening source','Source ply 1–4','Later source']
columns=[old['seen_by_stratum'],old['capture']['stratum'],old['labelling']['stratum']]
bottom=np.zeros(3)
for i in range(3):
    values=np.array([v.get(str(i),0)/sum(v.values())*100 for v in columns])
    axes[0].bar(range(3),values,bottom=bottom,color=colors[i],label=names[i],width=.65)
    for j,v in enumerate(values):
        if v>8:axes[0].text(j,bottom[j]+v/2,f'{v:.0f}%',ha='center',va='center',color='white',weight='bold')
    bottom+=values
axes[0].set_xticks(range(3),['Captured\n15,680','Retained\n8,546','Labelled\n813'])
axes[0].set_ylabel('Query rows (%)');axes[0].set_ylim(0,100);axes[0].set_title('Early-source teacher allocation')
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncols=1,frameon=False,fontsize=9)
keys=[f'heldout/source1/stratum{i}' for i in range(3)];x=np.arange(3)
for j,label in enumerate(('before','after')):
    vals=[new[label][k]['rmse'] for k in keys]
    bars=axes[1].bar(x+(j-.5)*.32,vals,width=.32,label='Frozen B12' if j==0 else 'After short refit',color='#64748b' if j==0 else '#0d9488')
    axes[1].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
axes[1].set_xticks(x,['Opening\nn=33','Other early\nn=54','Later\nn=23']);axes[1].set_ylim(0,.19)
axes[1].set_ylabel('Held-out hand-weighted RMSE');axes[1].set_title('Query fit: mixed generalization')
axes[1].legend(frameon=False,fontsize=9)
q=new['terminal_gap_quantiles_percent']
axes[2].bar(['Median','90th','99th','Maximum'],[q[i] for i in (1,2,3,4)],color='#2563eb')
axes[2].set_ylabel('Conditional-game exploitability gap (%)');axes[2].set_title('631 complete terminal teachers')
axes[2].ticklabel_format(axis='y',style='plain',useOffset=False)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('Protected query pilot · B12 · corrected terminal precision · 14 November 2026',weight='bold',fontsize=14)
target=Path('docs/figures/pbs_protected_supervision_20261114.png');fig.savefig(target,dpi=170)
print(target)
