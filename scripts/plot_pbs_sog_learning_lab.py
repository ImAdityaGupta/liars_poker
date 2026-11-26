"""Publication plot from the compact, locally downloaded experiment logs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
rows=[json.loads(s) for s in (OUT/'events.jsonl').read_text().splitlines() if s.strip()]
fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
colors={'linear':'#b26a20','small':'#087f8c','large':'#7046a2'}
names={'linear':'Linear (1.31M parameters)','small':'One layer, 128 units (0.40M)','large':'Three layers, 512 units (2.14M)'}
for arch in colors:
    for i,split in enumerate(('train','valid')):
        rr=[r for r in rows if r.get('arch')==arch and r.get('stage')=='fit' and r['step']>0]
        steps=sorted({r['step'] for r in rr});ys=[[r[split]['weighted_rmse'] for r in rr if r['step']==n] for n in steps]
        ax[i].plot(steps,[np.mean(v) for v in ys],label=names[arch],color=colors[arch],marker='o',lw=2)
        ax[i].fill_between(steps,[min(v) for v in ys],[max(v) for v in ys],color=colors[arch],alpha=.13)
for i,title in enumerate(('Training positions','Held-out public histories')):
    ax[i].set(xscale='log',xlabel='Adam fitting updates',ylabel='Posterior-weighted value RMSE',title=title)
    ax[i].grid(True,which='major',alpha=.3);ax[i].grid(True,which='minor',alpha=.12)
    ax[i].set_xticks([250,1000,2000,8000],['250','1,000','2,000','8,000'])
    ax[i].set_ylim(0,.75)
ax[1].axhline(.684555601,color='#555555',ls='--',lw=1,label='CALL baseline')
ax[1].axhline(.317313939,color='#c73535',ls=':',lw=1.5,label='Half-mixture baseline')
ax[1].legend(fontsize=8,loc='upper right')
fig.suptitle('Cold fitting on 1,024 PBSs · fixed CALL teachers\nLines: mean of two seeds; shading: seed range (not a confidence interval)',fontsize=12)
path=ROOT/'docs/figures/pbs_sog_small_learning_20261121.png';path.parent.mkdir(exist_ok=True)
fig.savefig(path,dpi=170);print(path)
