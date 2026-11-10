"""Reproduce the small offline research summary from saved JSON results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('artifacts/pbs55_pipeline_20261109')
out=Path('docs/figures/pbs55_pipeline_20261109.png')
fits={r['arm']:r for r in json.loads((root/'fit_screen.json').read_text())}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
ax=axes[0,0]
keys=['cold_base','cold_sqrt','cold_call','cold_all','cold_all_residual','warm_all']
names=['Cold: original inputs','Cold: + square roots','Cold: + exact CALL','Cold: all features','Cold: all + residual','Warm: all features']
ys=[fits[k]['fit']['rmse']['all'] for k in keys]
ax.barh(names[::-1],ys[::-1],color=['#3b82f6']*5+['#64748b'])
ax.axvline(.1829077,color='#c2410c',ls='--',label='Original trained round43')
ax.set(xlabel='Weighted held-out RMSE (saved approximate labels)',title='A. Representation improves label fitting')
for i,v in enumerate(ys[::-1]):ax.text(v+.002,i,f'{v:.3f}',va='center')
ax.set_xlim(0,.225);ax.legend(fontsize=9)
ax=axes[0,1]
for i,(key,label) in enumerate([('cold_all_residual','Cold: all + residual'),('warm_all','Warm: all features')]):
    p=json.loads((root/'matches'/f'{key}_summary.json').read_text())['paired'][0]
    v=p['balanced_delta_pp'];lo,hi=p['balanced_ci95']
    ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=5,color='#2563eb',ms=8)
    ax.text(v,i+.17,f'{v:+.2f} pp [{lo:+.2f}, {hi:+.2f}]',ha='center',fontsize=10)
ax.axvline(0,color='#64748b',ls='--');ax.set_yticks([0,1],['Cold: all + residual','Warm: all features'])
ax.set_ylim(-.5,1.6);ax.set(xlabel='Paired balanced win-rate change (percentage points)',title='B. Better fitting alone does not establish better play')
ax.text(.02,.96,'256 public trajectories / seat; 95% CIs\nFrozen hybrid74k opponent; not exploitability',transform=ax.transAxes,va='top',fontsize=9)
ax=axes[1,0]
teachers=[r for r in json.loads((root/'teachers/results.json').read_text()) if r['teacher']=='r4_u4096']
for key,label,color in [('old','Old label vs fresh teacher','#14b8a6'),('network','Original net vs fresh teacher','#f97316')]:
    values=[np.sqrt(np.mean(np.square(r['comparisons'][key]))) for r in teachers]
    ax.plot([r['last']+1 for r in teachers],values,'o-',label=label,color=color)
ax.set(xlabel='Latest claim (1-based)',ylabel='Two-head RMS discrepancy',title='C. Staleness early; approximation error late')
ax.legend(fontsize=9);ax.text(.02,.96,'Stratified 64-PBS probe; teacher remains approximate',transform=ax.transAxes,va='top',fontsize=9)
ax=axes[1,1]
rows=json.loads((root/'tuning/tuning.json').read_text())['rows']
for claim in [8,30,52]:
    rs=[r for r in rows if r['kind']=='target_batch' and r['last']==claim]
    ax.plot([r['batch'] for r in rs],[r['ms_per_root_update'] for r in rs],'o-',label=f'Latest claim {claim+1}')
ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks([8,16,32,64,128,256,512,1024],[8,16,32,64,128,256,512,1024])
ax.set(xlabel='PBSs per GPU batch',ylabel='Milliseconds / PBS / CFR+ update',title='D. Tune batches by remaining action count')
ax.legend(fontsize=9)
for ax in axes.flat:ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('5v5 PBS pipeline research — 9 November 2026',fontsize=17)
out.parent.mkdir(exist_ok=True,parents=True);fig.savefig(out,dpi=160);print(out)
