"""Final matched-fit report from compact result JSON only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('artifacts/pbs_half_baseline_fit_20261114')
r=json.loads((root/'results.json').read_text());p=json.loads((root/'paired_results.json').read_text())
colors={'call':'#d97706','half':'#2563eb'}
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for arm,v in r['arms'].items():
    name,seed=arm.split('_');hist=v['history'];style='-' if seed=='141920' else '--'
    axs[0,0].plot([s['step'] for s in hist],[s['calibration']['objective'] for s in hist],style,color=colors[name],label=f'{name}, seed {seed[-1]}')
    axs[0,1].plot([s['step'] for s in hist],[s['calibration']['groups']['fresh']['seat_rmse'][1] for s in hist],style,color=colors[name])
axs[0,0].set_title('Checkpoint-selection objective');axs[0,0].set_ylabel('Calibration RMSE');axs[0,0].legend(frameon=False)
axs[0,1].set_title('Fresh ply-4 calibration: P2 head');axs[0,1].set_ylabel('P2 calibration RMSE')
for ax in axs[0]:ax.set_xlabel('Fitting updates');ax.set_xticks([0,5000,10000,15000,20000],['0','5k','10k','15k','20k'])
groups=['fresh_ply4','historical_ply4','historical_ply6','historical_ply8'];labels=['Fresh\nply 4','Historical\nply 4','Historical\nply 6','Historical\nply 8']
for s,ax in enumerate(axs[1]):
    x=np.arange(len(groups));seat=f'P{s+1}'
    for delta,arm in [(-.18,'call'),(.18,'half')]:
        vals=[p['groups']['selected'][g][seat][f'{arm}_rmse'] for g in groups]
        ax.bar(x+delta,vals,.34,color=colors[arm],label=arm)
    ax.set_xticks(x,labels);ax.set_ylabel(f'{seat} test RMSE');ax.set_title(f'{seat}: selected checkpoints, two seeds');ax.legend(frameon=False)
for ax in axs.flat:
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Does the half-CALL offset make the correction easier to learn?\nMatched cold networks, identical inputs and minibatches, fixed alpha = 0.5',fontsize=15,weight='bold')
fig.supxlabel('Frozen approximate targets; calibration selects checkpoints, test reports accuracy. This is not a playing-strength evaluation.',fontsize=10)
fig.savefig('docs/figures/pbs_half_baseline_fit_20261114.png',dpi=170)
print('docs/figures/pbs_half_baseline_fit_20261114.png')
