"""Compact final figure from downloaded JSON; no checkpoint loading."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('artifacts/pbs_ply4_study_20261114')
probe=json.loads((root/'one_action_baseline.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
ax=axs[0]
ordinary=np.array([22049,4625,628]);queries=np.array([2054,49003,32839])
ax.bar(range(3),ordinary,color='#94a3b8',label='Ordinary targets')
ax.bar(range(3),queries,bottom=ordinary,color='#2563eb',label='Extra query targets')
ax.set_xticks(range(3),['Ply 4','Ply 6','Ply 8']);ax.set_ylabel('Retained PBS rows')
ax.set_title('Where B12 supervision was concentrated')
ax.legend(frameon=False,fontsize=9)
ax=axs[1]
vals=[.06582998,.15303728]
ax.bar([0,1],vals,color=['#2563eb','#d97706'],width=.6)
for i,v in enumerate(vals):ax.text(i,v+.004,f'{v:.4f}',ha='center')
ax.set_ylim(0,.19);ax.set_xticks([0,1],['P1 head','P2 head'])
ax.set_ylabel('Held-out RMSE');ax.set_title('B12 at fresh opening leaves')
ax.text(.5,.96,'22 candidate fits: none accepted',transform=ax.transAxes,ha='center',va='top',fontsize=9)
ax=axs[2]
keys=['current_call','posterior_best','call_blend_posterior_best','network_B12']
labels=['Immediate\nCALL','One action,\nthen CALL','Calibrated\nmixture','B12 learned\nnetwork']
vals=[probe['test_seat_rmse']['0.1'][k][1] for k in keys]
ax.bar(range(4),vals,color=['#94a3b8','#0d9488','#2563eb','#d97706'],width=.65)
for i,v in enumerate(vals):ax.text(i,v+.006,f'{v:.3f}',ha='center',fontsize=10)
ax.set_ylim(0,.4);ax.set_xticks(range(4),labels,fontsize=9)
ax.set_ylabel('P2 held-out RMSE');ax.set_title('A cheaper, more informative offset?')
for ax in axs:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Opening-frontier study: supervision, target quality and a one-action baseline',fontsize=15,weight='bold')
fig.supxlabel('127 held-out PBSs; 90% posterior + 10% counterfactual hand weights. Regression diagnostics, not playing-strength results.',fontsize=10)
target=Path('docs/figures/pbs_ply4_supervision_final_20261114.png')
fig.savefig(target,dpi=170);print(target)
