"""Final independent scoring comparison: B30 and A9, both versus hybrid74k."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,ScalarFormatter


def main():
    b=json.loads(Path('artifacts/pbs_rollout_control_eval_20261110/results.json').read_text(encoding='utf-8-sig'))
    a=json.loads(Path('artifacts/pbs_fixed_eval_A9_20261110/results.json').read_text(encoding='utf-8-sig'))
    assert b['complete'] and a['complete']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1.15,1]})
    counts=np.array([4,16,64,256,1024])
    for data,label,color,shift in [(b,'B round 30','#2878b5',-.08),(a,'A round 9','#159477',.08)]:
        r=data['confirmation'];widths=[r[f'combined_{n}']['balanced_half_width_pp'] for n in counts]
        axes[0].plot(counts,widths,'o-',label=label,color=color,lw=2)
        old=r['existing_frozen']['balanced_half_width_pp']
        axes[0].axhline(old,ls='--',lw=1.2,color=color,alpha=.7)
        axes[0].annotate(f'{widths[-1]:.3f} pp',(1024,widths[-1]),xytext=(-5,-18 if label.startswith('B') else 12),
            textcoords='offset points',ha='right',color=color)
        primary=r['combined_1024']
        scores=[s['win_percent'] for s in primary['seats']]+[primary['balanced_win_percent']]
        cis=np.array([s['ci95'] for s in primary['seats']]+[primary['balanced_ci95']])
        axes[1].errorbar(np.arange(3)+shift,scores,yerr=np.stack((np.array(scores)-cis[:,0],cis[:,1]-scores)),
            fmt='o',capsize=4,lw=1.6,label=label,color=color)
    axes[0].set_xscale('log',base=4);axes[0].set_xticks(counts);axes[0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0].set_ylim(.15,.67);axes[0].set_xlabel('Hybrid rollouts per candidate action')
    axes[0].set_ylabel('Balanced 95% CI half-width (percentage points)')
    axes[0].set_title('Much narrower intervals on independent games')
    axes[0].yaxis.set_major_locator(MultipleLocator(.1));axes[0].yaxis.set_minor_locator(MultipleLocator(.025))
    axes[0].legend(loc='upper right');axes[0].text(.03,.03,'Dashed: previous frozen scorer\nSolid: neural/CALL + rollout control',transform=axes[0].transAxes,fontsize=9)
    axes[1].set_xticks(np.arange(3),['P1','P2','Balanced']);axes[1].set_ylabel('Win rate against hybrid74k (%)')
    axes[1].axhline(50,ls='--',color='#777777',lw=1);axes[1].set_ylim(48.4,52.65)
    axes[1].set_title('A9 does not establish an improvement over B30')
    axes[1].yaxis.set_major_locator(MultipleLocator(1));axes[1].yaxis.set_minor_locator(MultipleLocator(.25));axes[1].legend(loc='upper right')
    for ax in axes:
        ax.grid(axis='y',which='major',alpha=.3);ax.grid(axis='y',which='minor',alpha=.12)
    diff=a['paired_vs_B30']['combined_1024']
    fig.suptitle('512 independent trajectories per seat and policy; coefficients frozen on separate B pilot',fontsize=13)
    fig.text(.5,.035,f"Paired balanced A9 minus B30: {diff['balanced_difference_pp']:+.3f} pp "
        f"[95% CI {diff['balanced_ci95_pp'][0]:+.3f}, {diff['balanced_ci95_pp'][1]:+.3f}]. These are fixed-opponent matches, not exploitability.",ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.94))
    path=Path('docs/figures/pbs55_fixed_eval_comparison_20261110.png');fig.savefig(path,dpi=180);plt.close(fig)
    print(str(path))
    for label,data in [('B30',b),('A9',a)]:
        extra=(data['confirmation_seconds']-data['confirmation']['existing_frozen']['projected_standalone_seconds']) if label=='B30' else data['rollout_seconds']
        gain=data['confirmation']['combined_1024']['variance_ratio_vs_existing']
        print(json.dumps(dict(target=label,minutes=data['confirmation_seconds']/60,rollout_seconds=extra,
            overhead_percent=100*extra/data['confirmation_seconds'],variance_gain=gain,
            estimated_compute_gain=gain*(1-extra/data['confirmation_seconds']),
            raw_variance_gain=data['confirmation']['raw']['balanced_observation_variance']/data['confirmation']['combined_1024']['balanced_observation_variance'])))
    print('B calibration minutes',(b['pilot_seconds']+b['extra_calibration_seconds'])/60)


if __name__=='__main__':main()
