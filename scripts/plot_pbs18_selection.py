"""Plot exact selection results; optional timing-sweep and single-branch data."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

NAMES=dict(reach='Ordinary reach',restricted='Restricted response',exact_reach='Exact response',damage='Attack damage')
COLORS=dict(reach='#2563eb',restricted='#d97706',exact_reach='#0d9488',damage='#9333ea')

def main(a):
    main=json.loads(Path(a.main).read_text());rows=main['rows']
    if a.middle:rows+=json.loads(Path(a.middle).read_text())['rows']
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for rule in NAMES:
        rr=[r for r in rows if r['run'].startswith(rule+'_b')]
        for phase,ax in [('warm2048',axes[0,0]),('cold2048',axes[0,1])]:
            rs=sorted([r for r in rr if r['phase']==phase],key=lambda x:x['edges'])
            ax.plot([r['edges'] for r in rs],[r['gap_percent'] for r in rs],'-o',label=NAMES[rule],color=COLORS[rule])
        rs=[r for r in rr if r['phase']=='warm2048']
        axes[1,0].plot([r['solve_seconds']+r['selection_seconds']+r['setup_seconds'] for r in rs],
                       [r['gap_percent'] for r in rs],'o',label=NAMES[rule],color=COLORS[rule])
    axes[0,0].set_title('Retained regrets; fresh final average')
    axes[0,1].set_title('Same saved trees; cold 2,048-update solve')
    for ax in axes[0]:ax.set_xlabel('Public edges');ax.set_ylabel('Exact whole-game gap (%)');ax.legend(fontsize=8)
    axes[1,0].set_title('Construction + selection + solving cost')
    axes[1,0].set_xlabel('GPU wall time (seconds; excludes scoring)');axes[1,0].set_ylabel('Exact whole-game gap (%)')
    if a.sweeps:
        allrows=rows.copy()
        for path in a.sweeps:allrows+=json.loads(Path(path).read_text())['rows']
        for rule in NAMES:
            for budget in [4096,5714]:
                rs=[r for r in allrows if r['phase']=='warm2048' and r['run'].startswith(f'{rule}_b{budget}_')]
                rs.sort(key=lambda r:int(r['run'].split('_s')[-1]))
                if len(rs)>1:
                    axes[1,1].plot([int(r['run'].split('_s')[-1]) for r in rs],[r['gap_percent'] for r in rs],
                                  '-o' if budget==4096 else '--s',color=COLORS[rule],
                                  label=f'{NAMES[rule]} / {budget:,} edges')
        axes[1,1].set_xscale('log',base=2);axes[1,1].set_xticks([4,16,64],[4,16,64]);axes[1,1].legend(fontsize=7)
        axes[1,1].set_title('Selection-solve budget sensitivity');axes[1,1].set_xlabel('CFR+ updates before each growth')
        axes[1,1].set_ylabel('Exact whole-game gap (%)')
    else:axes[1,1].axis('off')
    for ax in axes.flat:
        if ax.axison:
            ax.minorticks_on();ax.grid(True,alpha=.28);ax.grid(True,which='minor',alpha=.1)
    fig.suptitle('18 claims: selection at modest tree budgets\nExact unrestricted responses; fixed uniform completion; lower gap is better',fontsize=13)
    fig.savefig(a.output,dpi=170);plt.close(fig)
    if a.probes:
        from scipy.stats import spearmanr
        fig,axes=plt.subplots(len(a.probes),4,figsize=(13,4*len(a.probes)),squeeze=False,layout='constrained')
        for j,path in enumerate(a.probes):
            data=json.loads(Path(path).read_text());rs=[r for r in data['rows'] if r['history'] is not None and r['updates']==1024]
            anchor=Path(data['manifest']['checkpoint']).parent.name
            for column,(ax,key) in enumerate(zip(axes[j],['reach','restricted','exact_reach','damage'])):
                x=np.array([r['scores'][key] for r in rs]);y=np.array([r['improvement_pp'] for r in rs])
                order=spearmanr(x,y).statistic
                sc=ax.scatter(x,y,c=[r['added_edges'] for r in rs],cmap='viridis',s=45,edgecolors='#555',linewidth=.4)
                ax.axhline(0,color='#777',lw=.8);ax.grid(True,alpha=.2)
                ax.set_title(f'{NAMES[key]}\nRank correlation {order:.2f}',fontsize=10)
                ax.set_xlabel('Priority score',fontsize=9)
                if column==0:ax.set_ylabel('Actual gap reduction (percentage points)',fontsize=9)
                ax.xaxis.set_major_locator(MaxNLocator(4));ax.tick_params(labelsize=8)
                if column==0:
                    ax.text(.03,.96,anchor,transform=ax.transAxes,va='top',fontsize=8,
                            bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
            fig.colorbar(sc,ax=axes[j].tolist(),shrink=.8,pad=.02,label='Added edges')
        fig.suptitle('Single two-ply expansions: do priorities predict actual improvement?\nMatched extra 1,024 updates versus unchanged tree; selected shortlist, not a random sample',fontsize=13)
        fig.savefig(str(Path(a.output).with_name('pbs18_selection_probes_20261125.png')),dpi=170);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--main',required=True);p.add_argument('--sweeps',nargs='*')
    p.add_argument('--middle');p.add_argument('--probes',nargs='*')
    p.add_argument('--output',required=True);main(p.parse_args())
