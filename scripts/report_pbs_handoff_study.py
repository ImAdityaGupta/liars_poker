"""Small JSON/figure/report publication; no GPU use or policy changes."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.pbs_handoff_study import statistics

OUT=Path('artifacts/pbs_handoff_20261118')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md')
FIG=Path('docs/figures/pbs_handoff_20261118.png')
torch.set_num_threads(1)
all_rows=[json.loads(p.read_text()) for p in (OUT/'records').glob('*.json')]
result=statistics([r for r in all_rows if r['game']<16]);tags=['N006','HALF2','HALF4']
colors=['#4169aa','#20a486','#e48731']
fig,axes=plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
for seat in (0,1):
    data=result[f'p{seat+1}'];ax=axes[0,seat]
    for i,tag in enumerate(tags):
        r=data['individual'][tag];mean=r['win_percent'];ci=r['ci95']
        ax.errorbar(i,mean,yerr=[[mean-ci[0]],[ci[1]-mean]],fmt='o',color=colors[i],capsize=5,ms=8)
        ax.annotate(f'{mean:.2f}%',(i,mean),xytext=(8,0),textcoords='offset points',fontsize=10)
    ax.set(xticks=range(3),xticklabels=['N006 suffix','HALF0 2-ply','HALF0 4-ply'],
        ylabel='Defender win rate (%)',title=f'P{seat+1}: individual scores')
    ax=axes[1,seat]
    for i,tag in enumerate(tags[1:]):
        r=data['paired'][tag];mean=r['gain_pp'];ci=r['ci95']
        ax.errorbar(i,mean,yerr=[[mean-ci[0]],[ci[1]-mean]],fmt='o',color=colors[i+1],capsize=5,ms=8)
        ax.annotate(f'{mean:+.2f} pp',(i,mean),xytext=(9,0),textcoords='offset points')
    ax.axhline(0,color='#777',lw=1,ls='--')
    ax.set(xticks=range(2),xticklabels=['HALF0 2-ply','HALF0 4-ply'],
        ylabel='Paired change from N006 (pp)',title=f'P{seat+1}: matched suffix changes')
for ax in axes.flat:
    ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.margins(x=.35)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Same N006 opening, different suffixes\n16 trajectories/seat against frozen D1(N006); descriptive 95% intervals',fontsize=14)
FIG.parent.mkdir(parents=True,exist_ok=True);fig.savefig(FIG,dpi=170);plt.close(fig)
rows=[r for r in all_rows if r['game']<16]
positions=[]
for p in sorted((OUT/'positions').glob('N006_*.pt')):
    positions.extend(r for r in torch.load(p,map_location='cpu',weights_only=False) if r['game']<16)
coverage={}
for seat in (0,1):
    r=[x for x in rows if x['variant']=='N006' and x['seat']==seat]
    coverage[f'p{seat+1}']=dict(streams=len(r),reached_suffix=sum(x['new_solves']>0 for x in r),
        solves=sum(x['new_solves'] for x in r),max_score_replay_error=max(x.get('replay_score_error',0) for x in r),
        max_reply_replay_error=max(x.get('replay_control_error',0) for x in r))
compact=[{k:r[k] for k in ('history','last','actor','seat','game','depth')} for r in positions]
(OUT/'coverage.json').write_text(json.dumps(dict(coverage=coverage,positions=compact),indent=2))
marker='## First 16-stream handoff result'
if marker not in REPORT.read_text():
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n'+marker+'\n\n![Individual handoff scores and paired changes](../../figures/pbs_handoff_20261118.png)\n\n')
        f.write('| Suffix | P1 win % [95% CI] | P2 win % [95% CI] |\n|---|---|---|\n')
        for tag in tags:
            cells=[]
            for seat in (0,1):
                v=result[f'p{seat+1}']['individual'][tag]
                cells.append(f"{v['win_percent']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
            f.write('| '+tag+' | '+' | '.join(cells)+' |\n')
        f.write('\nNo established benefit from either suffix replacement. The individual P1 scores remain imprecise; paired changes are more informative for this small study. HALF4 costs much more than HALF2 and did not produce a larger measured gain here. This does not show that deeper solving is generally ineffective.\n\n')
        for seat,c in coverage.items():
            f.write(f"- {seat.upper()}: {c['reached_suffix']}/{c['streams']} sampled streams reached the suffix; {c['solves']} boundary solves. Maximum original replay score/reply-control error: {c['max_score_replay_error']:.3g}/{c['max_reply_replay_error']:.3g}.\n")
        f.write('\nThe pilot used committed snapshots of the original attacker caches (about 0.5 GiB); it did not rebuild a fresh attacker for each candidate. All original evaluation artifacts remain untouched.\n\n')
        f.write('Validation: five handoff tests and eight existing scoring tests passed on the VM, including CUDA paths. The first smoke exposed an overly strict comparison of an unused stochastic control and a duplicate logging field. Both were fixed before the screen; raw outcomes and the used deterministic reply control reproduce the original results.\n')
        f.write('\n### Next diagnostic: selection must earn its cost\n\nThe first selection screen expands 10% of frontier **count**. That gives different computational costs because lower-claim frontiers have larger subtrees. The follow-up uses an exact extra-edge budget. Reach/entropy scores are hypotheses; a new analytic probe measures how much an opponent can refute HALF0’s assumed CALL after observing the proposed raise. This preserves opponent information sets and may identify bad leaf assumptions more directly. Explicit small-game enumeration tests cover that calculation.\n')
confirmation=statistics([r for r in all_rows if r['game']>=16])
support=[]
for seat in (0,1):
    for name in ('N006','HALF2','HALF4','GROW'):
        rr=[r for r in all_rows if r['seat']==seat and r['variant']==name]
        if not rr:continue
        worst=[max(r.get('unsupported',[]),default=0.) for r in rr]
        support.append(dict(seat=seat,variant=name,n=len(rr),max_unsupported=max(worst),
            mean_trajectory_max=float(np.mean(worst)),streams_with_missing_support=sum(v>1e-6 for v in worst)))
(OUT/'attacker_support.json').write_text(json.dumps(support,indent=2))
if all(len(confirmation[s]['individual'])==4 and min(r['n'] for r in confirmation[s]['individual'].values())>1 for s in ('p1','p2')):
    names=['N006','HALF2','HALF4','GROW'];colors=['#4169aa','#20a486','#e48731','#9956b5']
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for seat in (0,1):
        data=confirmation[f'p{seat+1}']
        for i,name in enumerate(names):
            r=data['individual'][name];v=r['win_percent'];lo,hi=r['ci95']
            axes[0,seat].errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',color=colors[i],capsize=5)
            axes[0,seat].annotate(f'{v:.2f}%',(i,v),xytext=(6,0),textcoords='offset points',fontsize=9)
        axes[0,seat].set(xticks=range(4),xticklabels=names,ylabel='Defender win rate (%)',title=f'P{seat+1}: individual scores')
        for i,name in enumerate(names[1:]):
            r=data['paired'][name];v=r['gain_pp'];lo,hi=r['ci95']
            axes[1,seat].errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',color=colors[i+1],capsize=5)
            axes[1,seat].annotate(f'{v:+.2f} pp',(i,v),xytext=(6,0),textcoords='offset points',fontsize=9)
        axes[1,seat].axhline(0,color='#777',ls='--',lw=1)
        axes[1,seat].set(xticks=range(3),xticklabels=names[1:],ylabel='Paired change from N006 (pp)',title=f'P{seat+1}: suffix changes')
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.margins(x=.3);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fresh handoff confirmation: pilot streams excluded\nSame N006 opening and frozen D1(N006); descriptive 95% intervals')
    path=FIG.with_name('pbs_handoff_confirmation_20261118.png');fig.savefig(path,dpi=170);plt.close(fig)
    n=min(r['n'] for s in ('p1','p2') for r in confirmation[s]['individual'].values())
    marker=f'## Fresh handoff confirmation: {n} or more streams per arm and seat'
    if marker not in REPORT.read_text(encoding='utf8'):
        with REPORT.open('a',encoding='utf8') as f:
            f.write('\n'+marker+'\n\n![Fresh confirmation](../../figures/pbs_handoff_confirmation_20261118.png)\n\n')
            f.write('Streams 0-15 were used for exploration and are excluded here. The attacker is still frozen D1(N006), so these are not own-D1 exploitability results.\n\n| Suffix | P1 win % [95% CI] | P2 win % [95% CI] |\n|---|---|---|\n')
            for name in names:
                cells=[]
                for s in ('p1','p2'):
                    r=confirmation[s]['individual'][name];lo,hi=r['ci95'];cells.append(f"{r['win_percent']:.3f} [{lo:.3f}, {hi:.3f}] (n={r['n']})")
                f.write('| '+name+' | '+' | '.join(cells)+' |\n')
            f.write('\n### Frozen-attacker support check\n\nAt attacker decisions, measure the actual scoring probability assigned to attacker hands outside its inferred support. This is an offline diagnostic; the scoring joint is never given to the attacker. Finite hidden-state particles and target mismatch can both contribute. These figures cover all saved streams, including the pilot.\n\n| Variant | Seat | N | Mean of trajectory maxima | Largest missing mass |\n|---|---|---|---|---|\n')
            for r in support:f.write(f"| {r['variant']} | P{r['seat']+1} | {r['n']} | {100*r['mean_trajectory_max']:.4f}% | {100*r['max_unsupported']:.4f}% |\n")
print(json.dumps(dict(coverage=coverage,positions=len(positions),figure=str(FIG))))
