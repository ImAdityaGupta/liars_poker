"""Collect final compact study records and draw the averaging/exploration controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(a):
    base=Path(a.input)
    bundle={p.parent.name:json.loads(p.read_text()) for p in sorted(base.glob('*/results.json'))}
    for name,data in bundle.items():
        status=base/name/'status.json'
        if status.exists():data['completion_status']=json.loads(status.read_text())
    Path(a.output).write_text(json.dumps(bundle,indent=2))
    cases=[('sweep4','reach',4,'Reach; 4 updates'),('main_v2','reach',16,'Reach; 16 updates'),
           ('sweep64','reach',64,'Reach; 64 updates'),('history16','reach',16,'Historical reach; 16 updates'),
           ('explore16','explore',16,'Exploratory reach; 16 updates'),('explore64','explore',64,'Exploratory reach; 64 updates'),
           ('sweep4','damage',4,'Damage; 4 updates'),('main_v2','damage',16,'Damage; 16 updates'),
           ('sweep64','damage',64,'Damage; 64 updates'),('mix4','damage_mix',4,'Reach + damage; 4 updates'),
           ('mix_history16','damage_mix',16,'Historical reach + damage; 16'),
           ('main_v2','restricted',16,'Restricted-response reach; 16'),
           ('main_v2','exact_reach',16,'Exact-response reach; 16')]
    fig,axes=plt.subplots(1,2,figsize=(13,7),sharey=True,layout='constrained')
    summaries=[]
    for ax,budget in zip(axes,[4096,5714]):
        values=[];cold=[]
        for source,rule,updates,label in cases:
            if source=='main_v2' and budget==5714:source='middle16'
            rs=bundle[source]['rows'];run=f'{rule}_b{budget}_s{updates}'
            r=next(r for r in rs if r['run']==run and r['phase']=='warm2048')
            c=next(r for r in rs if r['run']==run and r['phase']=='cold2048')
            values.append(r['gap_percent']);cold.append(c['gap_percent'])
            summaries.append(dict(budget=budget,case=label,edges=r['edges'],gap=r['gap_percent'],cold=c['gap_percent'],
                                  seconds=r['solve_seconds']+r['selection_seconds']+r['setup_seconds']))
        y=np.arange(len(cases))
        ax.barh(y,values,color=['#2563eb']*6+['#9333ea']*3+['#0d9488']*2+['#d97706']*2,alpha=.8)
        ax.scatter(cold,y,marker='D',color='black',s=22,label='Cold solve of same tree',zorder=3)
        for yy,value,cold_value in zip(y,values,cold):
            ax.text(max(value,cold_value)+.65,yy,f'{value:.2f}%',va='center',fontsize=8)
        ax.set_yticks(y,[v[3] for v in cases]);ax.set_title(f'Target {budget:,} public edges')
        ax.set_xlabel('Exact whole-game gap (%) — lower is better');ax.set_xlim(0,51)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axes[0].invert_yaxis();axes[1].legend(loc='lower right',fontsize=8)
    fig.suptitle('Selection stability matters as much as the scoring formula\nBars: retained regrets + fresh 2,048-update average; diamonds: cold 2,048-update topology audit',fontsize=13)
    fig.savefig(a.figure,dpi=170);plt.close(fig)
    probes=[]
    for key in ('probes_reach','probes_damage'):
        data=bundle[key];rs=[r for r in data['rows'] if r['history'] is not None and r['updates']==1024]
        y=[r['improvement_pp'] for r in rs]
        corr={name:float(spearmanr([r['scores'][name] for r in rs],y).statistic)
              for name in ('reach','restricted','exact_reach','damage')}
        probes.append(dict(anchor=key,trials=len(rs),correlations=corr,
                           best=sorted(rs,key=lambda r:-r['improvement_pp'])[:5]))
    statistics=dict(configurations=sum(len({r['run'] for r in data['rows']}) for key,data in bundle.items() if not key.startswith('probes')),
                    single_expansions=sum(p['trials'] for p in probes),
                    runner_seconds=sum(data.get('completion_status',{}).get('seconds',0) for data in bundle.values()),
                    comparisons=summaries,probes=probes)
    Path(a.output).with_name('pbs18_selection_summary_20261125.json').write_text(json.dumps(statistics,indent=2))
    print(json.dumps(statistics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--figure',required=True);main(p.parse_args())
