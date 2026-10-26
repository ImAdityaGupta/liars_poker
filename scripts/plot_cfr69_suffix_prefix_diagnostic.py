"""Plot saved paired evaluation results; no game simulation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'artifacts/cfr69_suffix_prefix_diagnostic_20261025/metrics.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                    'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharex=True)
for seat,ax in enumerate(axes,1):
    for y,mode,color in [(1,'fixed','#168870'),(0,'free','#527cc1')]:
        row=d['differences'][f'{mode}_P{seat}']
        mean=row['mean']*100;lo,hi=np.array(row['ci95'])*100
        ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='o',color=color,
                    capsize=5,markersize=8,elinewidth=2)
        ax.annotate(f'{mean:+.3f} pp  [{lo:+.3f}, {hi:+.3f}]',(mean,y),
                    xytext=(0,17),textcoords='offset points',ha='center',fontsize=10)
    ax.axvline(0,color='#83909a',ls='--',lw=1)
    ax.set_yticks([0,1],['D1 from the start','Frozen openings,\nthen D1'])
    ax.set_ylim(-.55,1.6);ax.grid(axis='x',alpha=.18)
    ax.set_title(f'P{seat} suffix',loc='left',fontweight='bold')
    ax.set_xlabel('Change from B suffix (percentage points)')
fig.suptitle('Update 1100: does matching the training openings help?',fontweight='bold',fontsize=14)
fig.text(.5,.015,'65,536 paired deals per case · Fresh D1 against each policy · 95% paired-difference CIs',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.07,1,.96])
fig.savefig(root/'docs/experiments/69_claim/cfr69_suffix_prefix_diagnostic_1100.png',dpi=180,bbox_inches='tight')
for key,row in d['cases'].items():
    print(key, f"{100*row['mean']:.4f}%", 'CI', [round(100*v,4) for v in row['ci95']],
          'reach',round(100*row['four_claim_reach'],4), 'seconds',round(row['seconds'],2))
for key,row in d['differences'].items():
    print(key, f"{100*row['mean']:+.4f} pp", 'CI', [round(100*v,4) for v in row['ci95']])
print('total_seconds',d['seconds'])
