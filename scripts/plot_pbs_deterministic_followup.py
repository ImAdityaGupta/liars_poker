"""Plot finite baseline follow-ups from compact, downloaded result files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
def read(p):return json.loads((root/p).read_text())
r=read('artifacts/pbs_shallow_offset_fit_20261114/fit/results.json')
old=read('artifacts/pbs_action_features_20261114/results.json')
b=read('artifacts/pbs_shallow_budget_20261114/results.json')['budgets']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
groups=['fresh/zone0','fresh/zone1','fresh/zone2','fresh/zone3']
for source,prefix,dx,color,label in [(old,'features',-.27,'#b2bccb','Action features'),(r,'half',0,'#7e93b5','+ shallow inputs'),(r,'shallow',.27,'#239c85','+ shallow offset')]:
    vals=[np.sqrt(np.mean([source['arms'][f'{prefix}_{s}']['test'][g]['rmse']**2 for s in (141920,141921)])) for g in groups]
    bars=axes[0].bar(np.arange(4)+dx,vals,.25,color=color,label=label)
    axes[0].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
axes[0].set_xticks(range(4),['0–22\nn=11','23–44\nn=25','45–55\nn=26','56–68\nn=65'])
axes[0].set(title='All at ply 4: inputs, then residual offset',xlabel='Latest claim index (zero-based)',ylabel='Fresh test RMSE (signed utility)',ylim=(0,.15))
axes[0].legend(fontsize=9)
updates=[8,16,32,64,128]
for split,label,color in [('calibration','Calibration','#e0a33f'),('test','Held-out reporting','#239c85')]:
    axes[1].plot(updates,[b[str(u)][split]['rmse'] for u in updates],'-o',label=label,color=color)
axes[1].axvline(16,color='#777',ls=':',label='16 chosen using calibration')
axes[1].set_xscale('log',base=2);axes[1].set_xticks(updates,[str(u) for u in updates])
axes[1].set(title='Cheaper joint shallow baseline',xlabel='CFR+ updates in the baseline',ylabel='Raw baseline RMSE')
axes[1].legend(fontsize=9)
rows=[('Action features','artifacts/pbs_action_features_20261114/paired_results.json'),
      ('Shallow 128\n+ correction','artifacts/pbs_shallow_offset_fit_20261114/fit/paired_results.json'),
      ('Shallow 16\n+ correction','artifacts/pbs_shallow_budget_20261114/updates16/fit/paired_results.json'),
      ('Frozen policy\n+ correction','artifacts/pbs_frozen_shallow_20261114/fit/paired_results.json')]
names=[];values=[]
for name,path in rows:
    if not (root/path).exists():continue
    data=read(path);names.append(name);values.append(data['groups']['selected']['fresh_ply4']['both']['half_rmse'])
bars=axes[2].bar(names,values,color=['#7e93b5','#239c85','#e0a33f','#8c6ab5'][:len(names)])
axes[2].bar_label(bars,fmt='%.3f',fontsize=9,padding=3)
axes[2].set(title='Correction models on the same fresh panel',ylabel='Fresh test RMSE',ylim=(0,max(values)*1.2))
for ax in axes:ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
fig.suptitle('Better prediction from game calculations — with a cost and an early-position caveat',fontsize=14)
fig.savefig(root/'docs/figures/pbs_deterministic_followup_20261114.png',dpi=175)
