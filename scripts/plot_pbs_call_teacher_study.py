"""Scientific figures for the saved CALL-teacher study; never launches search."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,StrMethodFormatter,NullFormatter


def main(a):
    root=Path(a.out);diagnosis=json.loads((root/'diagnosis/results.json').read_text())
    explicit=json.loads((root/'explicit_half/results.json').read_text()) if (root/'explicit_half/results.json').exists() else {}
    rows=[z for z in diagnosis['groups'] if not z['mirror']]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    colors={'call':'#297b9a','half':'#ce7446'}
    x=np.array([z['last']+1 for z in rows])
    for name in ('call','half'):
        axes[0,0].plot(x,[np.mean(z['metrics'][name]['substitution_loss_pp']) for z in rows],'.-',label=name.upper()+' leaves',color=colors[name])
        axes[0,1].plot(x,[100*np.mean(z['metrics'][name]['call_probability']) for z in rows],'.-',label=name.upper()+' leaves',color=colors[name])
    axes[0,0].set(title='Root choices in the deeper CALL reference game',ylabel='One-decision substitution loss (pp)',xlabel='Latest claim (1-based)')
    axes[0,1].set(title='How much the root chooses CALL',ylabel='CALL probability (%)',xlabel='Latest claim (1-based)')
    axes[1,0].plot(x,[100*np.mean(z['half_call_tv']) for z in rows],'.-',color='#6b5c94')
    axes[1,0].set(title='Half vs CALL: changed root action mass',xlabel='Latest claim (1-based)',ylabel='Posterior-weighted total variation (%)')
    oracle=root/'oracle_modes/results.json'
    if oracle.exists():
        rr=json.loads(oracle.read_text()).get('rows',[])
        modes=['explicit','modified','current','average_exact']
        updates=[128,512,2048]
        common=set.intersection(*[{(r['last'],r['actor']) for r in rr if r['mode']==m and r['updates']==u} for m in modes for u in updates])
        for mode,name,color in [('explicit','Explicit CFR+','#297b9a'),('modified','Modified CFR-AVG','#ce7446'),('current','Current-belief oracle','#6b5c94'),('average_exact','Exact average-belief reweighting','#4e8966')]:
            values=[np.mean([z['gap_percent'] for z in rr if z['mode']==mode and z['updates']==u and (z['last'],z['actor']) in common]) for u in updates]
            if common:axes[1,1].loglog(updates,values,'.-',label=name,color=color)
    else:
        rr=explicit.get('rows',[]);updates=sorted(set(z['updates'] for z in rr))
        common=set.intersection(*[{(r['last'],r['actor']) for r in rr if r['updates']==u} for u in updates]) if updates else set()
        for key,name,color in [('leaf_solver_gap','Half-leaf CFR-AVG','#ce7446'),('explicit_gap','Explicit CFR+','#297b9a')]:
            if common:axes[1,1].loglog(updates,[np.mean([z[key] for z in rr if z['updates']==u and (z['last'],z['actor']) in common]) for u in updates],'.-',label=name,color=color)
    axes[1,1].set(title='Restricted-game profile gaps\nOracle suffix re-solved at final beliefs',xlabel='CFR updates',ylabel='Mean restricted-game gap (%)')
    for ax in axes.flat:
        ax.grid(True,alpha=.25);ax.minorticks_on();ax.grid(True,which='minor',alpha=.08)
        if ax.lines and ax!=axes[1,0]:ax.legend(fontsize=8)
    axes[1,1].xaxis.set_major_locator(FixedLocator([128,512,2048]))
    axes[1,1].xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    axes[1,1].xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle('Saved PBS diagnosis: action changes and restricted-game solving\nNot whole-game exploitability; selected PBSs are not weighted by visitation',fontsize=13)
    fig.tight_layout();path=Path('docs/figures/pbs_call_teacher_diagnosis_20261115.png');path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=160);plt.close(fig)
    from scripts.pbs_call_teacher_research import append_report
    append_report('![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)\n\n'
                  'These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players\' best responses, within the explicitly defined half-mixture game only.')
    evaluation=root/'half_exact_eval/results.json'
    if evaluation.exists():
        z=json.loads(evaluation.read_text())['unit_4096']
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
        labels=['Old half mixture\nmodified CFR-AVG','Half mixture\nexact reweighting']
        for seat,ax in enumerate(axes):
            values=np.array([[49.050,39.538][seat],z['per_seat'][seat]])
            ci=np.array([[[48.505,49.594],[38.541,40.535]][seat],z['seat_ci95'][seat]])
            for i,color in enumerate(('#ce7446','#297b9a')):
                ax.errorbar(values[i],i,xerr=[[values[i]-ci[i,0]],[ci[i,1]-values[i]]],fmt='o',capsize=5,color=color,ms=8)
                ax.annotate(f'{values[i]:.2f}% [{ci[i,0]:.2f}, {ci[i,1]:.2f}]',(values[i],i),xytext=(0,16),textcoords='offset points',ha='center',fontsize=10)
            ax.set(yticks=[0,1],yticklabels=labels,xlim=(36,54),ylim=(-.5,1.65),xlabel='Research policy win rate (%)',title=f'Playing P{seat+1} against hybrid152k')
            ax.axvline(50,color='#888888',ls=':',lw=1);ax.grid(axis='x',alpha=.25);ax.minorticks_on();ax.grid(axis='x',which='minor',alpha=.08)
        fig.suptitle('Same half-mixture leaves, horizon and 512 updates; changed solver update\n95% intervals with exact hand integration and action controls; not exploitability',fontsize=12)
        fig.tight_layout();fig.savefig('docs/figures/pbs_half_exact_scores_20261116.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115');main(p.parse_args())
