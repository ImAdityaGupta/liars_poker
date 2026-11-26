"""Summarize exact saved opening probabilities, with no evaluation work."""
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,AutoMinorLocator

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-25_22-20-00_opening_rules_and_refit_review.md'
SOURCE=ROOT/'artifacts/opening_rules_20261125.json'
FIG=REPORT.parent/'figures/2026-11-25_opening_rules.png'


def main():
    data=json.loads(SOURCE.read_text());p=data['policies'];w=np.array(data['weights'])
    tags=['C2','C4','Large4k','Large8k','Refit4k']
    with urlopen('http://localhost:18113/api/refit',timeout=20) as stream:live=json.load(stream)
    snapshot=ROOT/'docs/data/pbs_opening_rules_20261125.json'
    snapshot.write_text(json.dumps(dict(analysis=data,scores=live),indent=2),encoding='utf8')
    colors=['#64748b','#8c5aaf','#529cbf','#14816e','#d38531']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    bins=[(0,1,'High 1'),(1,2,'High 2'),(2,5,'High 3–5'),(5,6,'High 6'),(6,12,'Pairs'),(12,69,'Other')]
    palette=['#376697','#55a8b3','#9bcaca','#8db94f','#dfb158','#b785a8']
    left=np.zeros(len(tags))
    for (start,end,label),color in zip(bins,palette):
        value=np.array([sum(p[tag]['claims'][start:end]) for tag in tags])
        ax.barh(tags,value,left=left,label=label,color=color)
        for i,v in enumerate(value):
            if v>=7:ax.text(left[i]+v/2,i,f'{v:.0f}%',ha='center',va='center',fontsize=9)
        left+=value
    ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Opening probability, exact deal weighting (%)',title='Category agrees more than specific opening rank')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16),fontsize=9)
    for tag,color in zip(tags,colors):
        v=[p[tag]['groups']['sixes'][str(n)]['claims'][11] for n in range(4)]
        bx.plot(range(4),v,'o-',label=tag,color=color)
    bx.set(xlabel='Number of sixes in P1’s private five cards',ylabel='Open with pair of sixes (%)',
           title='A more stable hand-dependent trend',ylim=(0,100),xticks=range(4))
    bx.legend(fontsize=9)
    for axis in (ax,bx):
        axis.set_axisbelow(True);axis.grid(alpha=.2)
        axis.yaxis.set_minor_locator(AutoMinorLocator(2));axis.grid(which='minor',alpha=.08)
        for side in ('top','right'):axis.spines[side].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(20));ax.xaxis.set_minor_locator(MultipleLocator(5))
    FIG.parent.mkdir(exist_ok=True);fig.savefig(FIG,dpi=170);plt.close(fig)
    lines=['# First-move rules suggested by the 5v5 experiments','',f'Review snapshot: {live["utc"]}.','',
        '## What the latest evaluation says','',
        'The refit has not established an improvement. Ordinary-D1 estimates use exact opening integration, a fixed CALL frontier baseline and suffix controls. Minimum-raise rows retain the original scorer. These restricted attack scores do not establish Nash equilibrium play.','',
        '| Policy | Attacker prefix | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |','|---|---:|---:|---:|---:|']
    def score(v):return f'{v["win_percent"]:.3f}% [{v["ci95"][0]:.3f}, {v["ci95"][1]:.3f}]'
    for row in live['panels']+live['reference']:
        name='Refit4k' if row.get('arm') else f'Large{row["opening_updates"]//1024}k'
        lines.append(f'| {name} | {row["prefix"]} | {score(row["scores"]["P1"])} | {score(row["scores"]["P2"])} | {row["gap"]:.3f} [{row["gap_ci"][0]:.3f}, {row["gap_ci"][1]:.3f}] |')
    lines += ['','## Exact opening inspection','',
        'CPU-only inspection of all246 rank-count hands, weighted by the exact24-card/five-card deal distribution. Each compressed policy contributed only67,896 bytes of root action data; metadata was hash-checked. These are exact saved strategy probabilities, not sampled frequencies. GPU evaluation continued throughout.','',
        '![Opening distribution and sixes-dependent pair choice](figures/2026-11-25_opening_rules.png)','',
        '| Policy | High card | Pair | Other | High 1 | High 2 | High 6 |','|---|---:|---:|---:|---:|---:|---:|']
    for tag in tags:
        row=p[tag];cat=row['categories'];a=row['claims']
        lines.append(f'| {tag} | {cat[0]:.2f}% | {cat[1]:.2f}% | {sum(cat[2:]):.3f}% | {a[0]:.2f}% | {a[1]:.2f}% | {a[5]:.2f}% |')
    lines += ['','C4 and Large8k both open high card roughly two-thirds of the time, but choose radically different ranks. C4 puts44.89% of all opening mass on high6; Large8k puts63.85% on high1/high2 and only0.24% on high6. The refit then changes the total high-card share to27.17%. This rules out claiming a stable universal opening mix from the current evidence.','',
        'The refit comparison changes M and cold-versus-growth initialization; it is not a clean causal isolation of M. The cancelled matched control is not reconstructed here.','',
        '## The useful partial rule','',
        '1. **Most openings are high card or pair.** In all these saved search policies they account for more than99.8% of deal-weighted play. Two pair, trips and full houses are almost never announced immediately; rare quad hands are an exception.','2. **Do not simply announce your strongest made hand.** Low pairs/trips often lead to high-card openings. Holding more sixes, especially three, consistently shifts probability toward claiming66.','3. **Mix and bluff.** The named rank need not be in your hand; this pattern persists across the very different aggregate mixes. This is a description of learned/search policies, not a recommendation to use independent random bluffs.','',
        '| Sixes held | C2 opens66 | C4 opens66 | Large8k opens66 | Refit4k opens66 |','|---:|---:|---:|---:|---:|']
    for n in range(4):lines.append('| '+str(n)+' | '+' | '.join(f'{p[tag]["groups"]["sixes"][str(n)]["claims"][11]:.1f}%' for tag in ['C2','C4','Large8k','Refit4k'])+' |')
    lines += ['','These rows average over the other cards; they are not a complete decision rule. Four sixes are excluded because claiming quads is then an important option.','',
        '| Private hand | C4: high-card probability | Large8k | Refit4k | Large8k most likely moves |','|---|---:|---:|---:|---|']
    for hand in ['12345','11226','11126','12366','44666','16666']:
        top=p['Large8k']['examples'][hand]['top'][:2]
        lines.append('| '+hand+' | '+' | '.join(f'{p[tag]["examples"][hand]["categories"][0]:.1f}%' for tag in ['C4','Large8k','Refit4k'])+' | '+', '.join(f'{v["claim"]}: {v["percent"]:.1f}%' for v in top)+' |')
    lines += ['','### Support and stability','',
        '| Policy | High-card named rank absent | Pair named rank absent | Pair named rank held once |','|---|---:|---:|---:|']
    for tag in tags:
        row=p[tag]
        lines.append(f'| {tag} | {row["high_claim_rank_count"]["0"]:.1f}% | {row["pair_claim_rank_count"]["0"]:.1f}% | {row["pair_claim_rank_count"]["1"]:.1f}% |')
    lines += ['','Percentages in this table are conditional on choosing the corresponding opening category. The combined ten-card claim may still be true when P1 lacks the named rank.','',
        '## What we still cannot infer','',
        '- Near-zero D1 gap does not imply near-zero true exploitability. The minimum-raise tests expose additional weaknesses, particularly in P2.','- A tightly converged CALL/M opening game can still have inaccurate continuation values. The reported fixed-game residual fell from0.0495pp to0.0172pp between4k and8k; that certifies neither the full game nor the leaf model.','- Equilibrium action frequencies need not be unique. Large frequency changes can also arise from nearly indifferent choices; frequencies alone do not distinguish this from a wrong continuation model.','- The old4v4 M/mu tendency toward almost all pair openings does not transfer directly to this5v5 game.','',
        '## Most direct next diagnostic for the opening question','',
        'Measure per-hand action-value differences, not only opening percentages: high card versus pair, and which rank within each. First compute them cheaply against the saved opponent in each frozen CALL/M tree, then check robustness across credible continuation models and stronger attackers. Small value differences would explain unstable frequencies; large differences that reverse with M would implicate continuation modeling. Neither alone proves full-game equilibrium. This review only reads existing policies and does not launch that diagnostic.','',
        'Evidence: `docs/data/pbs_opening_rules_20261125.json`; extraction `scripts/analyze_pbs_opening_rules.py`; report/figure `scripts/report_pbs_opening_rules.py`. Earlier hybrid/neural comparison: [13November report](2026-11-13_15-15-00_5v5_opening_policy_comparison.md).']
    # Relative hand ranking, separated from each policy's global opening mix.
    lines += ['','### Relative hand choices survive some aggregate changes','']
    for a,b in [('C4','Large8k'),('Large8k','Refit4k')]:
        x=np.array(p[a]['policy'])[:,:6].sum(1);y=np.array(p[b]['policy'])[:,:6].sum(1)
        x-=w@x;y-=w@y
        corr=float((w@(x*y))/np.sqrt((w@(x*x))*(w@(y*y))))
        lines.append(f'- {a} versus {b}: deal-weighted correlation of per-hand high-card probability **{corr:.3f}**.')
    lines += ['','This is descriptive: the policies largely agree on which hands are relatively more suited to high-card openings even while disagreeing on the overall rate. It is not an equilibrium guarantee.','',
        'The Large4k, Large8k and Refit4k root rows also reproduce the independent saved CFR telemetry within 0.00002 percentage points.']
    body='\n'.join(lines)+'\n'
    for before,after in [('all246','all 246'),('exact24-card','exact 24-card'),('only67,896','only 67,896'),
                         ('more than99.8','more than 99.8'),('claiming66','claiming 66'),('opens66','opens 66'),
                         ('puts44.89','puts 44.89'),('puts63.85','puts 63.85'),('only0.24','only 0.24'),
                         ('to27.17','to 27.17'),('from0.0495pp','from 0.0495 pp'),('to0.0172pp','to 0.0172 pp'),
                         ('between4k','between 4k'),('and8k','and 8k'),('old4v4','old 4v4'),('this5v5','this 5v5'),
                         ('high6','high 6'),('high1/high2','high 1/high 2'),('13November','13 November')]:
        body=body.replace(before,after)
    REPORT.write_text(body,encoding='utf8')
    print(str(REPORT))


if __name__=='__main__':main()
