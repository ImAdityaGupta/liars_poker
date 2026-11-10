"""Small, portable figures/data for the matched PBS18 deployment comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('artifacts/pbs18_20261103/deployment_comparison')
    rows=json.loads((root/'summary.json').read_text())
    for row in rows:
        f=root/(row['tag']+'_independent.json')
        if f.exists():row['independent_check']=json.loads(f.read_text())
    data=Path('docs/data/pbs18_deployment_comparison_20261103.json')
    data.parent.mkdir(parents=True,exist_ok=True);data.write_text(json.dumps(rows,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(15,4.9),layout='constrained')
    names=['block_average','receding_average','block_sample']
    labels=['Average, block','Average, every action','Hidden sample, block']
    colors=['#457b9d','#d16a43','#43977b']
    for j,(mode,label,color) in enumerate(zip(names,labels,colors)):
        found=[next(r for r in rows if r['mode']==mode and r['depth']==d) for d in (4,6)]
        vals=[r['gap_percent'] for r in found]
        bars=axs[0].bar(np.arange(2)+(j-1)*.24,vals,.23,label=label,color=color)
        for bar,value in zip(bars,vals):axs[0].text(bar.get_x()+bar.get_width()/2,value*1.12,f'{value:.3f}%',ha='center',fontsize=8)
        for d,row in zip((4,6),found):
            if mode=='block_sample':
                scores=row['seed_scores']
                axs[1].plot([z['seeds'] for z in scores],[z['gap_percent'] for z in scores],marker='o',label=f'Depth {d}',color=('#457b9d' if d==4 else '#d16a43'))
        vals=[100*r['coverage']['self_play']['first_neural_boundary_probability'] for r in found]
        bars=axs[2].bar(np.arange(2)+(j-1)*.24,vals,.23,color=color)
        for bar,value in zip(bars,vals):axs[2].text(bar.get_x()+bar.get_width()/2,value+.18,f'{value:.2f}%',ha='center',fontsize=8)
    axs[0].set(yscale='log',xticks=[0,1],xticklabels=['Depth 4','Depth 6'],ylabel='Exact full-BR gap (%)',title='How the local solution is deployed')
    axs[0].legend(fontsize=8,loc='lower left');axs[0].grid(axis='y',which='both',alpha=.2);axs[0].set_axisbelow(True)
    axs[1].set(xlabel='Private seed population',ylabel='Exact full-BR gap (%)',xticks=[8,16,32,64],title='Hidden-mixture population sensitivity')
    axs[1].legend();axs[1].grid(alpha=.2)
    axs[2].set(xticks=[0,1],xticklabels=['Depth 4','Depth 6'],ylabel='Self-play probability (%)',title='Reaching the first nonterminal boundary')
    axs[2].grid(axis='y',alpha=.2);axs[2].set_axisbelow(True)
    fig.suptitle('PBS18: same value network, 256 CFR+ updates per solve',fontsize=14)
    dest=Path('docs/figures/pbs18_deployment_comparison_20261103.png');dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=170);plt.close(fig)
    print(json.dumps({'data':str(data),'figure':str(dest)}))


if __name__=='__main__':main()
