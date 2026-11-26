"""Export small evidence on the VM, and render the local study report figure."""
import argparse
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
REMOTE=ROOT/'artifacts/pbs_sog_learning_lab_20261121/opening_idea_study_20261122'
LOCAL=ROOT/'artifacts/pbs_opening_idea_study_20261122'


def read(path):return json.loads(path.read_text()) if path.exists() else None
def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def export():
    data=dict(queue=read(REMOTE/'queue.json'),status=read(REMOTE/'status.json'),candidates={})
    for folder in REMOTE.iterdir():
        if not folder.is_dir():continue
        data['candidates'][folder.name]=dict(config=read(folder/'config.json'),result=read(folder/'result.json'),
            opening=read(folder/'opening_summary.json'),memory_gate=read(folder/'memory_gate.json'),
            curve=rows(folder/'opening_curve.jsonl'),matches=rows(folder/'matches.jsonl'),
            cache_bytes=(folder/'opening.pt').stat().st_size if (folder/'opening.pt').exists() else None)
    (REMOTE/'evidence.json').write_text(json.dumps(data))
    compact={name:dict(edges=(v['opening'] or {}).get('edges'),minutes=(v['opening'] or {}).get('seconds',0)/60,
        memory=(v['opening'] or {}).get('peak_allocated_gib'),gap=(v['result'] or {}).get('gap'),
        scores=(v['result'] or {}).get('scores'),memory_gate=v['memory_gate']) for name,v in data['candidates'].items()}
    print(json.dumps(compact))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    import numpy as np
    data=read(LOCAL/'evidence.json');cs=data['candidates']
    names=[n for n in ('raw4k','projected4k','projected64k','projected256k','projected256k_probe','full4_probe') if cs.get(n,{}).get('opening')]
    labels={'raw4k':'Existing fit · 4k edges','projected4k':'Projected fit · 4k edges',
        'projected64k':'Projected fit · 64k edges','projected256k':'Projected fit · 256k edges',
        'projected256k_probe':'256k edges · 128 updates','full4_probe':'Full 4 ply · 128 updates'}
    colors=['#5b7288','#248d82','#dd8b29','#9662aa','#b47485','#386da0']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for n,col in zip(names,colors):
        curve=cs[n]['curve'];ax[0,0].plot([r['target_updates'] for r in curve],
            [50*r['entered_leaf_game_gap_mean'] for r in curve],'-o',label=labels[n],color=col,ms=4)
    ax[0,0].set(xscale='log',yscale='log',xlabel='CFR+ updates on the final tree',
        ylabel='Restricted-game residual (percentage points)',title='Solver convergence — not whole-game exploitability')
    ax[0,0].xaxis.set_major_locator(FixedLocator([128,256,1024,4096]))
    ax[0,0].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    ax[0,0].xaxis.set_minor_formatter(NullFormatter())
    ax[0,0].legend(fontsize=8)
    xx=np.arange(len(names));ax[0,1].bar(xx,[cs[n]['opening']['seconds']/60 for n in names],color=colors[:len(names)])
    ax[0,1].set(xticks=xx,xticklabels=[labels[n].replace(' · ','\n') for n in names],
        ylabel='Minutes, including tree growth and inspection',title='Opening: 4,096 updates; full-four-ply probe: 128')
    ax[0,1].margins(y=.18)
    for i,n in enumerate(names):
        q=cs[n]['opening'];ax[0,1].text(i,q['seconds']/60,f"{q['edges']:,} edges\n{q['peak_allocated_gib']:.2f} GiB",ha='center',va='bottom',fontsize=8)
    categories=['High card','Pair','Two pair','Trips','Full house','Quads'];cuts=[1,7,13,28,34,64,70]
    bottom=np.zeros(len(names));cats=['#5b9fd1','#24958a','#91b64f','#dda130','#a275ad','#ce6f64']
    for j,(cat,col) in enumerate(zip(categories,cats)):
        vals=[100*sum(cs[n]['opening']['opening_probabilities'][cuts[j]:cuts[j+1]]) for n in names]
        ax[1,0].bar(xx,vals,bottom=bottom,label=cat,color=col);bottom+=vals
    ax[1,0].set(xticks=xx,xticklabels=[labels[n].replace(' · ','\n') for n in names],ylabel='P1 opening probability (%)',
        title='Opening behavior, weighted by the exact deal distribution',ylim=(0,100));ax[1,0].legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17))
    scored=[n for n in names if cs[n]['result']]
    for j,seat in enumerate(('P1','P2')):
        pos=np.arange(len(scored))+(j-.5)*.18
        means=[cs[n]['result']['scores'][seat]['win_percent'] for n in scored]
        errors=[(cs[n]['result']['scores'][seat]['ci95'][1]-cs[n]['result']['scores'][seat]['ci95'][0])/2 for n in scored]
        ax[1,1].errorbar(pos,means,yerr=errors,fmt='o',capsize=4,label=seat,color=('#2467ad','#b86c15')[j])
    score_labels=[labels[n].replace(' · ','\n')+f"\nn={cs[n]['result']['scores']['P1']['n']}/{cs[n]['result']['scores']['P2']['n']}" for n in scored]
    ax[1,1].set(xticks=range(len(scored)),xticklabels=score_labels,
        ylabel='Win rate against each policy’s own D1 (%)',title='Whole-game strength · 95% sampling intervals')
    ax[1,1].axhline(50,color='#a8b4bf',lw=1,ls='--');ax[1,1].legend()
    if not scored:ax[1,1].text(.5,.5,'Evaluations still running',transform=ax[1,1].transAxes,ha='center')
    for a in ax.flat:a.grid(axis='y',alpha=.18,which='both');a.set_axisbelow(True)
    fig.suptitle('Opening scale and fitting: frozen matched models',fontsize=17)
    dest=ROOT/'docs/figures/pbs_opening_scale_20261122.png';fig.savefig(dest,dpi=170);plt.close(fig)
    paired={}
    for ref,new in [('raw4k','projected4k'),('projected4k','projected64k'),('projected64k','projected256k'),
                    ('raw4k','projected64k'),('raw4k','projected256k')]:
        if ref not in cs or new not in cs:continue
        parts={}
        for seat in (0,1):
            # Keep paired results aligned with completed panels in the figure;
            # a concurrent evaluator may already have appended a partial block.
            nr=(cs[ref].get('result') or {}).get('scores',{}).get(f'P{seat+1}',{}).get('n',0)
            nn=(cs[new].get('result') or {}).get('scores',{}).get(f'P{seat+1}',{}).get('n',0)
            a={r['index']:r for r in cs[ref]['matches'] if r['seat']==seat and r['index']<nr}
            b={r['index']:r for r in cs[new]['matches'] if r['seat']==seat and r['index']<nn}
            ii=sorted(a.keys()&b.keys())
            if len(ii)<2:continue
            assert all(a[i]['seed']==b[i]['seed'] for i in ii)
            diff=[100*(b[i]['controlled']-a[i]['controlled']) for i in ii]
            parts[f'P{seat+1}']=dict(n=len(ii),gain_pp=statistics.mean(diff),se=statistics.stdev(diff)/math.sqrt(len(ii)))
        if len(parts)==2:
            mean=sum(r['gain_pp'] for r in parts.values());half=1.96*math.hypot(*(r['se'] for r in parts.values()))
            paired[f'{new} versus {ref}']=dict(seats=parts,gap_reduction_pp=mean,ci95=[mean-half,mean+half])
    (LOCAL/'paired.json').write_text(json.dumps(paired,indent=2));print(json.dumps(paired))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');a=p.parse_args()
    export() if a.export else plot()
