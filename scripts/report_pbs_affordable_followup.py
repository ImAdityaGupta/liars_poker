"""Summarize finite attacker confirmations and range diagnostics; no new games."""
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


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def records(mode,tag):
    return [json.loads(p.read_text()) for p in sorted((OUT/'confirm'/mode/tag/'records').glob('p1_*.json'))]


def main():
    result={};prefix=read(OUT/'exact_prefix_controls.json');p2=prefix['A011']['1']['optimized_early_then_call']
    rr=records('refined4','A011');coarse={r['index']:r for r in records('short64','A011')}
    for name,rows in [('first_48_64',[r for r in rr if 48<=r['index']<64]),
                      ('second_16_32',[r for r in rr if 16<=r['index']<32]),('pooled',rr)]:
        if not rows:continue
        scored=summary([r['opening_corrected'] for r in rows]);pairs=[r for r in rows if r['index'] in coarse]
        result[name]=dict(opening_control=scored,reply_control=summary([r['score']+r['controls'][1] for r in rows]),
            raw=summary([r['score'] for r in rows]),seconds=sum(r['seconds'] for r in rows),
            refinement_seconds=sum(z['seconds'] for r in rows for z in r.get('refinements',[])),
            refinement_decisions=sum(len(r.get('refinements',[])) for r in rows),
            restricted_p2=p2,screening_gap=dict(mean=1-scored['mean']-p2,ci95=[1-scored['ci95'][1]-p2,1-scored['ci95'][0]-p2]),
            paired_change=summary([r['opening_corrected']-coarse[r['index']]['opening_corrected'] for r in pairs]) if pairs else None,
            changed_fourth_actions=sum(r['actions'][3:4]!=coarse[r['index']]['actions'][3:4] for r in pairs))
    # Secondary precision audit: fit coefficients only on a different attacker
    # and non-overlapping saved scoring seeds. Never fit on these confirmations.
    pilot=[r for i,r in coarse.items() if 32<=i<48]
    if len(pilot)==16 and rr:
        assert not ({r['index'] for r in pilot}&{r['index'] for r in rr})
        def cv(rows):
            return np.array([[r['controls'][1],r['opening_corrected']-r['score']-r['controls'][1]] for r in rows])
        x=cv(pilot);y=np.array([r['score'] for r in pilot]);x-=x.mean(0);y-=y.mean()
        gram=x.T@x;ridge=max(1e-12,1e-3*np.trace(gram)/2)
        beta=np.clip(np.linalg.solve(gram+ridge*np.eye(2),-x.T@y+ridge*np.ones(2)),0,2)
        scored=np.array([r['score'] for r in rr])+cv(rr)@beta
        primary=np.array([r['opening_corrected'] for r in rr])
        result['independent_pilot_controls']=dict(pilot='short64 A011 indices32:48; disjoint from refined confirmation seeds',
            coefficients=beta.tolist(),ridge=ridge,score=summary(scored),
            variance_ratio_vs_primary=float(np.var(scored,ddof=1)/np.var(primary,ddof=1)),
            interpretation='Secondary precision audit; primary score retains coefficients1. Coefficients fit only on independent pilot data.')
    handoffs=read(OUT/'handoff_failure_audit.json',[])
    if handoffs:
        result['handoff']=dict(n=len(handoffs),
            mean_actual_discarded=float(np.mean([r['actual_discarded'] for r in handoffs])),
            max_actual_discarded=max(r['actual_discarded'] for r in handoffs),
            discarded_over_point_one_percent=sum(r['actual_discarded']>.001 for r in handoffs),
            low_discard_call_mae=float(np.mean([r['call_value_mae'] for r in handoffs if r['actual_discarded']<=.001])),
            mean_call_value_mae=float(np.mean([r['call_value_mae'] for r in handoffs])),
            mean_call_assumed=float(np.mean([r['call_value_assumed'] for r in handoffs])),
            mean_call_actual=float(np.mean([r['call_value_actual'] for r in handoffs])),
            call_advantage_over_recorded_result=float(np.mean([r['call_value_actual']-r['p1_terminal_score'] for r in handoffs])),
            noncall_responses=sum(r['actions'][4]!=0 for r in handoffs),rows=handoffs,
            interpretation='Descriptive conditional paths, not an independently evaluated replacement policy; actual-range call information is unavailable to the defender.')
    result['query_batches']=read(OUT/'query_batch_screen.json',[])
    result['query_batch_confirmation']=read(OUT/'query_batch_confirm.json',[])
    result['scope']='Legal restricted attackers with unchanged defenders; neither full-D1 estimates nor upper bounds on exploitability.'
    atomic_json(OUT/'followup_summary.json',result)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.6))
    names=[('first_48_64','A011: first batch'),('second_16_32','A011: independent repeat'),('pooled','A011: pooled')]
    present=[(k,label) for k,label in names if k in result]
    for i,(key,label) in enumerate(present):
        s=result[key]['opening_control'];axs[0].errorbar(s['mean']*100,i,xerr=(s['ci95'][1]-s['mean'])*100,fmt='o',color='#1b9e77',capsize=5)
        axs[0].text(s['ci95'][1]*100+.6,i,f"n={s['n']}",va='center',fontsize=9)
    threshold=100*(1-p2-.05);axs[0].axvline(threshold,color='#777',ls='--',label='5 pp gap with this restricted P2 attack')
    axs[0].set_yticks(range(len(present)),[label for _,label in present]);axs[0].invert_yaxis()
    axs[0].set_ylim(len(present)-.1,-.5)
    axs[0].set(title='Target-specific attacker refinement',xlabel='Defender P1 win rate (%, 95% sampling CI)')
    axs[0].legend(fontsize=8,loc='lower left');axs[0].xaxis.set_major_formatter(PercentFormatter(100));axs[0].xaxis.set_major_locator(MultipleLocator(5));axs[0].xaxis.set_minor_locator(MultipleLocator(1))
    if handoffs:
        for called,label,color in [(False,'GSG raised','#d6604d'),(True,'GSG called','#2166ac')]:
            rs=[r for r in handoffs if (r['actions'][4]==0)==called]
            axs[1].scatter([100*r['call_value_assumed'] for r in rs],[100*r['call_value_actual'] for r in rs],label=label,color=color,s=42,alpha=.7)
        axs[1].plot([0,100],[0,100],ls='--',color='#777',lw=1);axs[1].legend(fontsize=9,loc='lower right')
        exceptional=[r for r in handoffs if r['actual_discarded']>.001]
        axs[1].scatter([100*r['call_value_assumed'] for r in exceptional],[100*r['call_value_actual'] for r in exceptional],s=110,facecolors='none',edgecolors='black',linewidths=1.1,label='Actual mass discarded >0.1%')
        axs[1].legend(fontsize=8,loc='lower right')
    axs[1].set(title='GSG: calling at the first handoff',xlabel='Call win chance under internal opponent beliefs (%)',ylabel='Call win chance under actual conditional hands (%)',xlim=(-2,102),ylim=(-2,103))
    for axis in (axs[1].xaxis,axs[1].yaxis):axis.set_major_locator(MultipleLocator(20));axis.set_minor_locator(MultipleLocator(10));axis.set_major_formatter(PercentFormatter(100))
    for ax in axs:ax.grid(which='major',alpha=.3);ax.grid(which='minor',alpha=.12);ax.set_axisbelow(True)
    fig.suptitle('Affordable attacker follow-up | unchanged canonical defender policies',fontsize=14)
    fig.text(.5,.015,'Left: four construction-belief samples; actual defender uses independent private draws. Right: selected attacked paths,\nnot a deployable oracle policy. Neither plot certifies a low exploitability upper bound.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.10,1,.94]);fig.savefig('docs/figures/pbs_affordable_followup_20261120.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='handoff'},indent=2))
    if 'handoff' in result:print(json.dumps({k:v for k,v in result['handoff'].items() if k!='rows'},indent=2))


if __name__=='__main__':main()
