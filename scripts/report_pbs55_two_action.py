"""Figures and numeric tables from the finite two-action pilot's small JSON."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def main():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'docs/data/pbs55_two_action_20261107.json').read_text(encoding='utf-8-sig'))
    rows=[r for r in data['timings'] if r['actor']==0 and r['targets']]
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
    for key,color,label in [('generic','#697586','Compact generic'),('direct','#087e8b','Compact direct')]:
        axs[0].plot([r['last'] for r in rows],[r[key]['seconds'] for r in rows],'-o',color=color,label=label)
    for r in rows:axs[0].annotate(f"{r['speedup']:.2f}x",(r['last'],r['direct']['seconds']),xytext=(0,-19),textcoords='offset points',ha='center',fontsize=9)
    axs[0].set(xlabel='Latest claim (zero-based)',ylabel='Seconds / 8 roots / 512 updates',title='Additional speed from specialised backups',xticks=[8,32,56],ylim=(0,None));axs[0].legend()
    collections=data.get('collections',[])
    if collections:
        for i,r in enumerate(collections):
            axs[1].bar(i,r['seconds'],color=['#697586','#087e8b'][i])
            axs[1].text(i,r['seconds']+1,f"{r['seconds']:.1f}s; {r['targets']} PBSs",ha='center',fontsize=10)
        axs[1].set(xticks=range(len(collections)),xticklabels=['Generic','Direct'][:len(collections)],ylabel='Collection seconds',title='128 trajectories, 512 updates per solve')
    for ax in axs:ax.set_axisbelow(True);ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
    fig.savefig(root/'docs/figures/pbs55_two_action_speed_20261107.png',dpi=180);plt.close(fig)
    names=['cold128','cold512','hybrid15_128','hybrid15_512','hybrid1_512','hybrid_only']
    labels=['Uniform, 128 updates','Uniform, 512 updates','Hybrid prior 15, 128 updates',
        'Hybrid prior 15, 512 updates','Hybrid prior 1, 512 updates','Hybrid itself, no search']
    byname={r['variant']:r for r in data['evaluations']}
    colors=['#9aa4b2','#697586','#087e8b','#0c665d','#568a72','#7256a7']
    fig,axs=plt.subplots(1,2,figsize=(12.5,5),sharey=True,constrained_layout=True)
    for s,ax in enumerate(axs):
        for i,name in enumerate(names):
            if name not in byname:continue
            z=byname[name]['seats'][s];m=z['win_percent'];lo,hi=z['ci95']
            ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4,color=colors[i])
            ax.annotate(f'{m:.2f}%',(m,i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
        ax.set(title=f'P{s+1} versus frozen 74k',xlabel='Win rate (%)',yticks=range(len(names)),yticklabels=labels)
        ax.invert_yaxis();ax.xaxis.set_major_locator(MultipleLocator(2));ax.xaxis.set_minor_locator(MultipleLocator(.5))
        ax.grid(axis='x',alpha=.3);ax.grid(axis='x',which='minor',alpha=.12);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Frozen compact values; 256 public trajectories per seat; 95% CIs',fontsize=12)
    fig.savefig(root/'docs/figures/pbs55_two_action_policy_20261107.png',dpi=180);plt.close(fig)
    for name in names:
        if name not in byname:continue
        r=byname[name]
        print('| '+name+' | '+' | '.join(f"{z['win_percent']:.3f}% [{z['ci95'][0]:.3f}, {z['ci95'][1]:.3f}]" for z in r['seats'])+f" | {r['seconds']:.2f}s |")
    print(json.dumps({'collections':collections,'paired':data['paired']},indent=2))


if __name__=='__main__':main()
