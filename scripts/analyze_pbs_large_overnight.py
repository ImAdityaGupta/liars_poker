"""Offline analysis of a saved read-only overnight snapshot; no new games."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MaxNLocator

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'artifacts/large_solver_20261125/overnight_snapshot.json'
OUT=ROOT/'docs/data/pbs_large_overnight_20261125.json'
FIG=ROOT/'docs/experiments/showdown_rank6/figures'

def stat(values):
    values=np.asarray(values,dtype=float)*100
    if len(values)==0:return None
    se=float(values.std(ddof=1)/len(values)**.5) if len(values)>1 else None
    mean=float(values.mean())
    return dict(n=len(values),mean=mean,se=se,ci=None if se is None else [mean-1.96*se,mean+1.96*se])

def summary(records):
    scores=[stat([r['controlled'] for r in rs]) for rs in records]
    raw=[stat([r['score'] for r in rs]) for rs in records]
    if not all(scores):return None
    gap=100-sum(s['mean'] for s in scores)
    half=1.96*np.hypot(*[s['se'] for s in scores]) if all(s['se'] is not None for s in scores) else None
    return dict(scores=scores,raw=raw,gap=gap,gap_ci=None if half is None else [gap-half,gap+half],
        beyond=[100*np.mean([r['outside_opening'] for r in rs])
                if all('outside_opening' in r for r in rs) else None for rs in records],
        plies=[float(np.mean([r['plies'] for r in rs])) for rs in records],
        seconds=sum(r.get('seconds',0) for rs in records for r in rs),
        new_solves=sum(r.get('new_solves',0) for rs in records for r in rs),
        controls_seconds=sum(r.get('control_seconds',0) for rs in records for r in rs))

def paired(a,b,limit=None):
    scores=[]
    for aa,bb in zip(a,b):
        n=min(len(aa),len(bb),limit or 10**9)
        assert all(x['seed']==y['seed'] for x,y in zip(aa[:n],bb[:n]))
        scores.append(stat([x['controlled']-y['controlled'] for x,y in zip(aa[:n],bb[:n])]))
    gap=-sum(v['mean'] for v in scores)
    half=1.96*np.hypot(*[v['se'] for v in scores])
    return dict(seat_win_delta_pp=scores,gap_delta_pp=gap,gap_ci=[gap-half,gap+half])

def main():
    data=json.loads(SOURCE.read_text(encoding='utf-8-sig'))
    panels={(str(p['updates']),p['prefix']):p['records'] for p in data['panels']}
    refs={(p['name'],p['prefix']):p['records'] for p in data['references'] if all(p['records'])}
    combined={**refs,**panels}
    result=dict(utc=data['utc'],status=data['status'],panels=[],paired=[],behaviour=[],events=data['events'])
    for (name,prefix),records in combined.items():
        result['panels'].append(dict(name=name,prefix=prefix,**summary(records)))
    for prefix in (0,1,2):
        for aa,bb in [('8192','4096'),('4096','C4'),('8192','C4'),('4096','C2'),('8192','C2')]:
            result['paired'].append(dict(a=aa,b=bb,prefix=prefix,**paired(combined[aa,prefix],combined[bb,prefix])))
    for target in (512,1024,2048,4096,6144,8192):
        r=min(data['opening_curve'],key=lambda v:abs(v['update']-target))
        result['behaviour'].append(dict(update=r['update'],average=r['average']['categories'],
            current=r['current']['categories'],entropy=r['average']['entropy_bits']))
    r4=next(r for r in data['opening_curve'] if r['update']==4096)
    r8=next(r for r in data['opening_curve'] if r['update']==8192)
    result['opening_total_variation_pp']=50*sum(abs(a-b)/100 for a,b in zip(r4['average']['claim_percent'],r8['average']['claim_percent']))
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2),encoding='utf8')
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(3,3,figsize=(13,10),layout='constrained')
    names=['C2','C4','4096','8192'];labels=['C2','C4','New 4k','New 8k']
    colors=['#64748b','#9675b5','#1875bf','#159a75']
    for prefix in (0,1,2):
        for metric in range(3):
            ax=axs[prefix,metric]
            for j,(name,color) in enumerate(zip(names,colors)):
                v=summary(combined[name,prefix])
                m=v['gap'] if metric==2 else v['scores'][metric]['mean']
                ci=v['gap_ci'] if metric==2 else v['scores'][metric]['ci']
                ax.errorbar(j,m,yerr=[[m-ci[0]],[ci[1]-m]],fmt='o',color=color,capsize=4,ms=7)
            ax.set_xticks(range(4),labels)
            ax.axhline(0 if metric==2 else 50,color='#98a4b0',lw=1,ls='--')
            ax.set_title(('D1','Min raise once → D1','Min raise twice → D1')[prefix]+' · '+('P1 win','P2 win','Combined gap')[metric])
            ax.set_ylabel('Percentage points; lower is better' if metric==2 else 'Win rate (%); higher is better')
            ax.yaxis.set_minor_locator(AutoMinorLocator());ax.grid(axis='y',alpha=.2);ax.grid(axis='y',which='minor',alpha=.08)
    fig.suptitle('Overnight larger opening: individual scores and 95% sampling intervals\nDifferent attacker panels can expose different seat weaknesses',fontsize=14)
    fig.savefig(FIG/'2026-11-25_large_opening_scores.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    rows=data['opening_curve'];xx=[r['update'] for r in rows]
    for cat,col in [('RankHigh','#1875bf'),('Pair','#159a75')]:
        for kind,dash in [('average','-'),('current',':')]:
            axs[0].plot(xx,[r[kind]['categories'][cat] for r in rows],dash,color=col,label=cat+' '+kind)
    axs[0].set_ylabel('Opening probability (%)');axs[0].set_title('Opening action mix');axs[0].legend(fontsize=8,ncol=2)
    axs[1].plot(xx,[r['average']['entropy_bits'] for r in rows],color='#9675b5')
    axs[1].set_ylabel('Hand-weighted action entropy (bits)');axs[1].set_title('Mixedness of the played average')
    for ax in axs:
        ax.set_xlabel('CFR+ updates on the same 3.12M-edge tree');ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator());ax.grid(alpha=.2);ax.grid(which='minor',alpha=.08)
        ax.axvline(4096,color='#6b7280',ls='--',lw=1)
    fig.savefig(FIG/'2026-11-25_large_opening_behaviour.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='events'},indent=2))
    print('BUILD EVENTS:',json.dumps([e for e in result['events'] if e['stage'] not in ('starting_worker','panel_batch_complete','failed')]))

if __name__=='__main__':main()
