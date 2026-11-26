"""Compact figure from finite diagnostics; never loads a model or replay."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, PercentFormatter


def main():
    base=Path('artifacts/pbs_plateau_20261114')
    load=lambda arm,name:json.loads((base/arm/(name+'.json')).read_text(encoding='utf-8'))
    colors=['#345995','#439a86','#e3a23b','#bf6044','#8a70a6']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    regions=['opening','early','middle','late3','late4']
    labels=['Opening','Early (<23)','Middle (23–47)','Later (48–59)','Latest (60+)']
    for ai,arm in enumerate(('A','B')):
        audit=load(arm,'audit');left=0
        for r,label,color in zip(regions,labels,colors):
            v=100*audit['groups']['region/'+r]['train_mass']
            axes[0,0].barh(arm+' ('+str(audit['round'])+')',v,left=left,color=color,label=label if ai==0 else None)
            if v>7:axes[0,0].text(left+v/2,ai,f'{v:.1f}%',ha='center',va='center',color='white',fontsize=9)
            left+=v
    axes[0,0].set(title='What fitting actually samples',xlabel='Share of training draws (%)',xlim=(0,100))
    axes[0,0].legend(loc='lower left',bbox_to_anchor=(0,1.12),ncol=3,fontsize=8)
    x=np.arange(4)
    train=[];val=[]
    for arm in ('A','B'):
        g=load(arm,'audit')['groups']['all'];train.extend(g['train_rmse']);val.extend(g['validation_rmse'])
    axes[0,1].bar(x-.18,train,width=.36,label='Training',color=colors[0])
    axes[0,1].bar(x+.18,val,width=.36,label='Held out',color=colors[3])
    axes[0,1].set(xticks=x,xticklabels=['A P1','A P2','B P1','B P2'],ylabel='RMSE vs stored labels',title='The second head generalises less well')
    axes[0,1].legend()
    names=['Current Huber','MSE','Regional balance','Recent only','25% symmetry','50% symmetry']
    keys=['control_huber','mse','early_balance','recent_labels','symmetry25','symmetry50']
    for i,arm in enumerate(('A','B')):
        fits={**load(arm,'fit_results')['variants'],**load(arm,'symmetry_results')['variants']}
        baseline=fits['control_huber']['fit']['initial_rmse']['all']
        gain=[100*(1-fits[k]['fit']['rmse']['all']/baseline) for k in keys]
        axes[1,0].barh(np.arange(6)+(i-.5)*.36,gain,height=.36,label=arm,color=(colors[0],colors[3])[i])
    axes[1,0].set(yticks=np.arange(6),yticklabels=names,xlabel='Relative held-out RMSE reduction (%)',title='Short warm refits: small, mixed gains')
    axes[1,0].legend();axes[1,0].invert_yaxis()
    stability=load('A','stability_results')['groups'][1]['comparison']
    keys=['high_original','high_stable','highest_original']
    vals=[stability[k]['value_rmse'][1] for k in keys]
    axes[1,1].bar(np.arange(3),vals,color=[colors[3],colors[1],colors[0]])
    axes[1,1].set(xticks=np.arange(3),xticklabels=['Current\narithmetic','Stable\ndifference','Full float32\nmatmul'],yscale='log',ylim=(1e-8,1),
        ylabel='Target discrepancy from full-precision/stable solve',title='One sparse position exposed numerical sensitivity')
    for x,y in enumerate(vals):axes[1,1].text(x,y*1.8,f'{y:.2g}',ha='center',fontsize=9)
    for ax in axes.flat:
        ax.set_axisbelow(True);ax.grid(axis='y',which='major',alpha=.24)
        if ax.get_yscale()=='log':ax.grid(axis='y',which='minor',alpha=.1)
    fig.suptitle('Frozen A21 / B12 diagnostics · 14 November 2026\nLocal diagnostics and held-out target errors; these are not exploitability or win-rate measurements',fontsize=14)
    target=Path('docs/figures/pbs55_plateau_diagnostics_20261114.png')
    fig.savefig(target,dpi=180);plt.close(fig);print(target)


if __name__=='__main__':main()
