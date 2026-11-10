"""Assemble the completed missing-cell comparison, with independent checks."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    base=Path('artifacts/pbs18_20261103')
    rows=json.loads((base/'deployment_comparison/summary.json').read_text())
    new=[]
    for depth in (4,6):
        tag=f'd{depth}_receding_sample_256'
        row=json.loads((base/'sampled_receding'/f'{tag}.json').read_text())
        row['independent_check']=json.loads((base/'sampled_receding'/f'{tag}_independent.json').read_text())
        assert row['seeds']==64
        assert abs(row['independent_check']['gap_percent']-row['gap_percent'])<.001
        rows.append(row);new.append(row)
    out=Path('docs/data/pbs18_sampled_receding_20261103.json')
    out.write_text(json.dumps(rows,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    modes=['block_average','receding_average','block_sample','receding_sample']
    colors=['#457b9d','#d16a43','#43977b','#865ba0']
    labels=['Average / block','Average / every action','Hidden sample / block','Hidden sample / every action']
    for i,(mode,color,label) in enumerate(zip(modes,colors,labels)):
        chosen=[next(r for r in rows if r['mode']==mode and r['depth']==d) for d in (4,6)]
        vals=[r['gap_percent'] for r in chosen]
        bars=axes[0].bar(np.arange(2)+(i-1.5)*.21,vals,.2,color=color,label=label)
        for bar,v in zip(bars,vals):axes[0].text(bar.get_x()+bar.get_width()/2,v*1.1,f'{v:.3f}%',ha='center',fontsize=8)
        if mode.endswith('_sample'):
            for d,r in zip((4,6),chosen):
                scores=r['seed_scores']
                axes[1].plot([s['seeds'] for s in scores],[s['gap_percent'] for s in scores],
                             marker='o',color=color,linestyle='-' if d==4 else '--',label=f'{label}, depth {d}')
    axes[0].set(yscale='log',xticks=[0,1],xticklabels=['Depth 4','Depth 6'],ylabel='Exact full-BR gap (%)',title='Completed 2 x 2 deployment comparison')
    axes[0].legend(fontsize=8,loc='lower left')
    axes[1].set(xlabel='Hidden seed population',ylabel='Exact full-BR gap (%)',xticks=[8,16,32,64],title='Finite-population sensitivity')
    axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(which='both',alpha=.2);ax.set_axisbelow(True)
    figure=Path('docs/figures/pbs18_sampled_receding_20261103.png')
    fig.savefig(figure,dpi=170);plt.close(fig)
    report=Path('docs/experiments/showdown_rank6/2026-11-03_22-20-45_pbs18_sampled_per_action_resolving.md')
    text=report.read_text()
    text=text.replace('| Hidden sampled per action, 64 seeds | Running | Queued |',
                      f"| Hidden sampled per action, 64 seeds | {new[0]['gap_percent']:.5f}% | {new[1]['gap_percent']:.5f}% |")
    marker='\n## Completed results\n'
    text=text.split(marker)[0]+marker+'\nBoth depths completed and passed independent CPU/FP64 full-BR verification.\n\n'
    text+='![Matched deployment comparison](../../figures/pbs18_sampled_receding_20261103.png)\n\n'
    text+='[Raw scores and independent checks](../../data/pbs18_sampled_receding_20261103.json).\n\n'
    for row in new:
        ref=next(r for r in rows if r['depth']==row['depth'] and r['mode']=='block_sample')
        difference=row['gap_percent']-ref['gap_percent']
        text+=f"- Depth {row['depth']}: sampled per-action gap **{row['gap_percent']:.5f}%**, versus sampled block **{ref['gap_percent']:.5f}%**; change **{difference:+.5f} percentage points** (positive is worse). Construction took {row['seconds']/60:.1f} minutes.\n"
    text+='\nThese are exact scores of the 64-seed policies, not confidence intervals for the infinite mixture. The declared terminal-average exception and finite value/search approximations remain.\n'
    report.write_text(text)
    print(json.dumps(dict(complete=True,data=str(out),figure=str(figure),report=str(report),
                         scores=[{k:r[k] for k in ('depth','gap_percent','seconds')} for r in new])),flush=True)


if __name__=='__main__':main()
