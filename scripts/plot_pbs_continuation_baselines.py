"""Plots for the finite continuation-baseline exploration."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/pbs55_baselines_20261110'
r=json.loads((folder/'results.json').read_text())
models=r['models']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(15,5),gridspec_kw={'width_ratios':[1.25,1,1.1]})
colors=['#196d88','#9a8d77','#cb7d39','#168f84']
names=[('call','CALL'),('old_replace','Old policy'),('backward_replace','Backward policy'),('backward_augment','CALL + policy inputs')]
for ax,warm in zip(axs[:2],(False,True)):
    rows=[]
    for i,(name,label) in enumerate(names):
        key=('warm_' if warm else 'cold_')+name+'_s'
        items=[v for k,v in models.items() if k.startswith(key)]
        if not items:continue
        scores=np.array([v['test']['rmse'] for v in items])
        rows.append((label,scores,colors[i]))
    for j,(label,scores,color) in enumerate(rows):
        ax.plot([j,j],[scores.min(),scores.max()],color=color,linewidth=2)
        ax.plot(j+np.linspace(-.04,.04,len(scores)),scores,'o',color=color,markersize=6)
        ax.text(j,scores.max()+.0015,f'{scores.mean():.5f}',ha='center',fontsize=9)
    ax.set_xticks(range(len(rows)),[v[0].replace(' + ',' +\n') for v in rows],rotation=18,ha='right')
    ax.set_ylabel('Held-out weighted RMSE')
    ax.set_title('Warm start from B30' if warm else 'Matched cold fits',loc='left',fontweight='bold')
    lo=.088 if warm else .10;hi=max(max(v[1]) for v in rows)+.009
    ax.set_ylim(lo,hi);ax.yaxis.set_major_locator(MultipleLocator(.005 if warm else .01))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5));ax.grid(axis='y',which='major',alpha=.22)
    ax.grid(axis='y',which='minor',alpha=.07);ax.set_axisbelow(True)
    if warm:
        ax.axhline(.09500534,color='#596a79',linestyle='--',linewidth=1,label='Frozen B30, no extra fit')
        ax.legend(frameon=False,fontsize=8,loc='lower left')
ax=axs[2]
timing_file=folder/'optimized_timing/search_timings.json'
if not timing_file.exists():timing_file=folder/'search_timings.json'
times=json.loads(timing_file.read_text())['timings']
states=sorted({v['last'] for v in times})
for j,mode in enumerate(('call','augment','replace')):
    values=[]
    for last in states:
        t={x['mode']:x['median_seconds'] for x in times if x['last']==last}
        values.append(t[mode]/t['call'])
    ax.bar(np.arange(len(states))+(j-1)*.24,values,width=.24,
        color=[colors[0],colors[3],colors[2]][j],label=['CALL','Extra inputs','Replace baseline'][j])
ax.set_xticks(range(len(states)),['Opening' if s<0 else f'Claim index {s}' for s in states])
ax.set_ylim(0,1.4);ax.yaxis.set_major_locator(MultipleLocator(.25));ax.yaxis.set_minor_locator(AutoMinorLocator(5))
ax.set_ylabel('Solve time / CALL solve time');ax.set_title('Full local solve runtime',loc='left',fontweight='bold')
ax.grid(axis='y',which='major',alpha=.22);ax.grid(axis='y',which='minor',alpha=.07);ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=8)
fig.suptitle('Fixed continuation baselines: learning benefit and search cost',x=.03,ha='left',fontsize=16,fontweight='bold')
fig.text(.03,.02,'Dots are two training seeds, not confidence intervals. Same 2,048 test PBS; saved bootstrap labels, not exact values.\n'
    'Cold/warm panels have different y scales. Timing: 256 CFR updates, refresh-4, batches 8 / 16 / 128; fresh belief contractions.',fontsize=9,color='#52636f')
fig.tight_layout(rect=[0,.11,1,.93])
path=ROOT/'docs/figures/pbs55_continuation_baselines_20261110.png';fig.savefig(path,dpi=180,facecolor='white');print(path)

fig,axs=plt.subplots(1,2,figsize=(12,4.7))
for ax,warm in zip(axs,(False,True)):
    for i,(name,label) in enumerate(names):
        items=[v for k,v in models.items() if k.startswith(('warm_' if warm else 'cold_')+name+'_s')]
        for n,item in enumerate(items):
            curve=item['fit']['curve']
            ax.plot([x['step'] for x in curve],[x['rmse'] for x in curve],color=colors[i],
                alpha=.8,linestyle='-' if n==0 else '--',label=label if n==0 else None)
    ax.set_title('Warm validation fits' if warm else 'Cold validation fits',loc='left',fontweight='bold')
    ax.set_xlabel('Fitting updates');ax.set_ylabel('Validation weighted RMSE')
    ax.xaxis.set_major_locator(MultipleLocator(2000 if warm else 5000));ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5));ax.grid(which='major',alpha=.22);ax.grid(which='minor',alpha=.07)
    ax.legend(frameon=False,fontsize=9)
fig.tight_layout()
path=ROOT/'docs/figures/pbs55_continuation_baseline_curves_20261110.png';fig.savefig(path,dpi=180,facecolor='white');print(path)

if (folder/'full_data/results.json').exists() and (folder/'full_warm/results.json').exists():
    full=json.loads((folder/'full_data/results.json').read_text())['models']
    warm=json.loads((folder/'full_warm/results.json').read_text())['models']
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    for mode,label,color in [('call','CALL','#196d88'),('backward_augment','CALL + policy inputs','#168f84')]:
        means=[]
        for x,pool in enumerate((models,full)):
            scores=[v['test']['rmse'] for k,v in pool.items() if k.startswith('cold_'+mode+'_s')]
            means.append(np.mean(scores))
            axs[0].scatter([x]*len(scores),scores,color=color,s=30,zorder=4)
        axs[0].plot([0,1],means,color=color,label=label,linewidth=2)
        scores=[v['test']['rmse'] for k,v in warm.items() if k.startswith('warm_'+mode+'_s')]
        x=0 if mode=='call' else 1
        axs[1].scatter([x]*len(scores),scores,color=color,s=40,zorder=4)
        axs[1].text(x,max(scores)+.0003,f'{np.mean(scores):.5f}',ha='center')
    axs[0].set_xticks([0,1],['16,384 training PBS','89,159 training PBS'])
    axs[0].set_xlim(-.2,1.2);axs[0].set_ylim(.100,.135)
    axs[0].set_title('More data helps both cold models',loc='left',fontweight='bold')
    axs[0].legend(frameon=False)
    axs[1].set_xticks([0,1],['CALL','CALL + policy inputs']);axs[1].set_xlim(-.4,1.4);axs[1].set_ylim(.090,.0965)
    axs[1].axhline(.09500534,color='#596a79',linestyle='--',label='Frozen B30')
    axs[1].set_title('Full-data warm fit from B30',loc='left',fontweight='bold');axs[1].legend(frameon=False)
    for ax in axs:
        ax.set_ylabel('Held-out weighted RMSE');ax.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax.grid(axis='y',which='major',alpha=.25);ax.grid(axis='y',which='minor',alpha=.08)
    fig.suptitle('Data coverage matters more than this baseline change',x=.03,ha='left',fontsize=15,fontweight='bold')
    fig.text(.03,.025,'Same held-out PBS throughout. Dots are fitting seeds, not confidence intervals.\n'
             'Cold: up to 24k updates. Warm: up to 2k, with early validation checks. Saved-label error is not policy strength.',fontsize=9,color='#52636f')
    fig.tight_layout(rect=[0,.10,1,.93])
    path=ROOT/'docs/figures/pbs55_baseline_data_volume_20261110.png';fig.savefig(path,dpi=180,facecolor='white');print(path)
