"""Exact marginal opening distributions from saved V evaluation summaries; no games."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from liars_poker.core import GameSpec
from liars_poker.env import Rules

KINDS=('RankHigh','Pair','TwoPair','Trips','FullHouse','Quads')
LABELS=('High card','Pair','Two pair','Trips','Full house','Quads')
ORDER=('B','M02','M03','M10','V_lambda0','V_lambda05','V_lambda1')
RULES=Rules(GameSpec(6,4,4,KINDS,True))
BLOCKS=[dict(kind=k,label=l,indices=[i for i,(kind,_) in enumerate(RULES.claims) if kind==k])
        for k,l in zip(KINDS,LABELS)]


def summarize(results):
    out=dict(method='Exact saved-policy opening probabilities weighted by actual marginal hand law; no rollout sampling CI.',
             families=BLOCKS,policies={})
    for name in ORDER:
        if name not in results:continue
        mass=results[name]['behavior']['opening_claim_mass']
        if len(mass)!=69 or abs(sum(mass)-1)>2e-6 or min(mass)<0:
            raise ValueError(f'Invalid opening distribution for {name}')
        family=[sum(mass[i] for i in b['indices']) for b in BLOCKS]
        out['policies'][name]=dict(family_mass=family,claim_mass=mass)
    ref=out['policies'].get('V_lambda0')
    if ref:
        for p in out['policies'].values():
            p['family_change_pp_vs_zero']=[100*(x-y) for x,y in zip(p['family_mass'],ref['family_mass'])]
            p['marginal_claim_tv_vs_zero']=sum(abs(x-y) for x,y in zip(p['claim_mass'],ref['claim_mass']))/2
    return out


def plot(summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    ps=summary['policies'];names=list(ps);colors=['#547aa5','#18a999','#7d6fbd','#e9a03b','#c7658e','#a08a6a']
    pretty=lambda s:s.replace('V_lambda05','V (lambda 0.5)').replace('V_lambda0','V (lambda 0)').replace('V_lambda1','V (lambda 1)')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,1,figsize=(13,13),gridspec_kw={'height_ratios':[1.3,1,1.15]},layout='constrained')
    fig.set_facecolor('#f5f7fa')
    ax=axes[0];left=np.zeros(len(names))
    for j,label in enumerate(LABELS):
        vals=np.array([ps[n]['family_mass'][j] for n in names])*100
        ax.barh(np.arange(len(names)),vals,left=left,color=colors[j],height=.65,label=label)
        for i,v in enumerate(vals):
            if v>=4:ax.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',color='white',weight='bold',fontsize=9)
        left+=vals
    ax.set(yticks=np.arange(len(names)),yticklabels=[pretty(n) for n in names],xlim=(0,100),title='Opening claim families | share of all games')
    ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(100));ax.legend(ncol=6,loc='lower center',bbox_to_anchor=(.5,1.05),frameon=False)
    ax=axes[1];adjusted=[n for n in ('V_lambda05','V_lambda1') if n in ps];width=.32
    for j,name in enumerate(adjusted):
        vals=ps[name]['family_change_pp_vs_zero'];xs=np.arange(6)+(j-(len(adjusted)-1)/2)*width
        ax.bar(xs,vals,width=width,label=pretty(name),color=['#df8252','#745db4'][j])
        for x,v in zip(xs,vals):ax.annotate(f'{v:+.2f}',(x,v),xytext=(0,4 if v>=0 else -13),textcoords='offset points',ha='center',fontsize=9)
    ax.axhline(0,color='#687585',lw=.8);ax.set(xticks=np.arange(6),xticklabels=LABELS,ylabel='Change in percentage points',title='What weakening changes | relative to lambda 0')
    ax.margins(y=.22);ax.legend(frameon=False)
    ax=axes[2];shown=[n for n in ('M10','V_lambda0','V_lambda05','V_lambda1') if n in ps];width=.8/max(1,len(shown))
    for j,name in enumerate(shown):
        ax.bar(np.arange(12)+(j-(len(shown)-1)/2)*width,np.array(ps[name]['claim_mass'][:12])*100,width=width,label=pretty(name),color=['#7892b4','#16a18c','#df8252','#745db4'][j])
    ax.axvline(5.5,color='#52667a',lw=1.2,ls='--')
    ax.set(xticks=np.arange(12),xticklabels=[f'High {i}' for i in range(1,7)]+[f'{i}{i}' for i in range(1,7)],ylabel='Share of all games',title='Within the first two families | individual opening claims')
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.legend(frameon=False,ncol=4)
    fig.suptitle('V policies change how the bidding begins',fontsize=19,weight='bold')
    fig.supxlabel('Exact marginal opening probabilities from saved policies. No additional rollouts. Later claim families remain in the top two panels.',fontsize=10)
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=170,facecolor=fig.get_facecolor());plt.close(fig)


def write(results,output):
    summary=summarize(results);plot(summary,output)
    output.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    lines=['| Policy | '+' | '.join(LABELS)+' |','| --- | '+' | '.join(['---:']*6)+' |']
    for name,p in summary['policies'].items():lines.append('| '+name+' | '+' | '.join(f'{100*v:.3f}%' for v in p['family_mass'])+' |')
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--follow',action='store_true');a=ap.parse_args()
    previous=None;deadline=time.time()+7200
    while True:
        source=a.root/'results.json'
        if source.exists():
            stamp=source.stat().st_mtime_ns
            if stamp!=previous:write(json.loads(source.read_text()),a.output);previous=stamp
        status=json.loads((a.root/'status.json').read_text()).get('status')
        if not a.follow or status in ('complete','failed','paused') or time.time()>deadline:break
        time.sleep(20)
