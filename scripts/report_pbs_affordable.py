"""Compact results/plots for the finite affordable-attacker study."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,PercentFormatter
from scripts.run_pbs_surrogate_audit import OUT,summary
from scripts.run_pbs30 import atomic_json


def records(mode,tag):
    return [json.loads(p.read_text()) for p in sorted((OUT/'confirm'/mode/tag/'records').glob('p1_*.json'))]


def main():
    result={};prefix=json.loads((OUT/'exact_prefix_controls.json').read_text())
    for tag in ('GSG','HALF0','A011'):
        r=records('short64',tag);old={x['index']:x for x in records('cached',tag)}
        if not r:continue
        cohorts={}
        for lo,hi in ((48,64),(32,48),(32,64)):
            rr=[x for x in r if lo<=x['index']<hi]
            if not rr:continue
            p=summary([x['score']+x['controls'][1] for x in rr]);c=summary([x['opening_corrected'] for x in rr])
            p2=prefix[tag]['1']['optimized_early_then_call']
            cohorts[f'{lo}:{hi}']=dict(reply=p,opening_control=c,restricted_p2=p2,
                screening_gap=dict(mean=1-c['mean']-p2,ci95=[1-c['ci95'][1]-p2,1-c['ci95'][0]-p2]),
                seconds=sum(x['seconds'] for x in rr),blocks=sum(x['blocks'] for x in rr))
        pairs=[]
        for new in r:
            prior=old.get(new['index'])
            if prior is None:continue
            y=new['score']+new['controls'][1];z=prior['score']+prior['controls'][1]
            assert new['actions'][:3]==prior['actions'][:3]
            pairs.append(dict(index=new['index'],difference=y-z,old_actions=prior['actions'],new_actions=new['actions'],
                old_score=z,new_score=y))
        result[tag]=dict(cohorts=cohorts,paired_gain=summary([p['difference'] for p in pairs]) if pairs else None,
            paired_paths=sorted(pairs,key=lambda x:x['difference']),
            fourth_action_changed=sum(p['old_actions'][3:4]!=p['new_actions'][3:4] for p in pairs),
            terminal_plies={str(k):sum(len(x['actions'])==k for x in r) for k in sorted({len(x['actions']) for x in r})})
    atomic_json(OUT/'study_summary.json',result)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(15,5.4),gridspec_kw={'width_ratios':[1.25,1.15,1]})
    colors={'GSG':'#2166ac','HALF0':'#d6604d','A011':'#1b9e77'}
    tags=list(result)
    for i,tag in enumerate(tags):
        rr=result[tag]['cohorts']['32:64'];p=rr['reply'];c=rr['opening_control'];q=rr['screening_gap']
        for off,value,marker,label in ((-.10,p,'o','Reply control'),(.10,c,'s','Reply + opening control')):
            axs[0].errorbar(100*value['mean'],i+off,xerr=100*(value['ci95'][1]-value['mean']),fmt=marker,
                color=colors[tag],capsize=4,label=label if i==0 else None)
        axs[1].errorbar(100*q['mean'],i,xerr=100*(q['ci95'][1]-q['mean']),fmt='o',color=colors[tag],capsize=4)
        axs[2].barh(i,rr['seconds']/60,color=colors[tag]);axs[2].text(rr['seconds']/60+.1,i,f"{p['n']} trajectories",va='center',fontsize=9)
    for ax in axs:
        ax.set_yticks(range(len(tags)),tags);ax.invert_yaxis();ax.grid(which='major',alpha=.3);ax.set_axisbelow(True)
    axs[0].set(title='P1 against the cheap-model attacker',xlabel='Defender win rate (%, 95% sampling CI)')
    axs[0].xaxis.set_major_locator(MultipleLocator(10));axs[0].xaxis.set_minor_locator(MultipleLocator(5));axs[0].legend(fontsize=9,loc='upper right')
    axs[1].set(title='Combined legal-attack diagnostic',xlabel='Gap = 100% - P1 wins - P2 wins')
    axs[1].axvline(5,color='#555',ls='--',lw=1,label='5 percentage points');axs[1].legend(fontsize=9,loc='lower right')
    axs[1].xaxis.set_major_locator(MultipleLocator(10));axs[1].xaxis.set_minor_locator(MultipleLocator(5))
    axs[2].set(title='GPU time for new P1 scores',xlabel='Minutes (excludes one-time opening work)')
    for ax in axs[:2]:ax.xaxis.set_major_formatter(PercentFormatter(100));ax.grid(which='minor',alpha=.12)
    axs[2].set_xlim(0,max(v['cohorts']['32:64']['seconds']/60 for v in result.values())*1.5)
    fig.suptitle('Affordable attacker study | unchanged defenders, independent scoring',fontsize=15)
    fig.text(.5,.015,'P2 uses exact optimized early play then CALL. These are restricted-attack scores, not a calibrated full-D1 ranking.\nIntervals exclude attacker weakness. Canonical defender search and private iterate sampling are retained.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.10,1,.94]);path=Path('docs/figures/pbs_affordable_attacker_20261120.png');fig.savefig(path,dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
