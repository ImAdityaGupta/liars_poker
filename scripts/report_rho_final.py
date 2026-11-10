"""Reproducible final rho report from archived evidence only."""
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
def read(name):return json.loads((ROOT/'docs/data'/name).read_text(encoding='utf-8-sig'))
old=read('rho_tensor_precision_20261028.json')
final=read('rho07_final_report_evidence_20261029.json')
new=final['metrics']
by={(m['job']['tag'],m['job']['mode']):m for m in old['metrics']}
ext=sorted([m for (tag,mode),m in by.items() if tag.startswith('rho07_ext_')],key=lambda m:m['job']['tag'])
assert new['status']=='complete' and new['games']==4194304

def fmt(m):
    lo,hi=m['p2_win_ci95']
    return f"{100*m['p2_win']:.4f}% [{100*lo:.4f}, {100*hi:.4f}]"
def change(tag):
    m=final['paired_differences'][tag];lo,hi=m['ci95']
    return f"+{100*m['mean']:.4f} pp [{100*lo:+.4f}, {100*hi:+.4f}]"
def points(ax,x,rows,color,label,**kw):
    y=np.array([m['p2_win'] for m in rows])*100
    ci=np.array([m['p2_win_ci95'] for m in rows])*100
    ax.errorbar(x,y,yerr=np.array([y-ci[:,0],ci[:,1]-y]),color=color,
                label=label,marker='o',capsize=4,lw=2,**kw)
    return y

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#f7f9fc',
                     'axes.facecolor':'white','axes.labelcolor':'#253347','text.color':'#253347',
                     'savefig.facecolor':'#f7f9fc'})
blue='#3267a8';teal='#008577';orange='#bd6721'
fig,ax=plt.subplots(figsize=(11,5.8),layout='constrained')
x=np.arange(1,8)
points(ax,x,[by[(f'rho{i:02d}','direct')] for i in x],blue,'Direct own D1')
points(ax,x,[by[(f'rho{i:02d}','optimized')] for i in x],teal,'Optimized first two P1 decisions + own D1')
ax.axvspan(7.5,8.5,color='#eaf3f0',zorder=0)
points(ax,[8],[by[('rho07_ext_05000','direct')]],blue,None,linestyle='none')
points(ax,[8],[new],teal,None,linestyle='none')
ref=by[('R06','optimized')]
ax.axhspan(*(100*np.array(ref['p2_win_ci95'])),color=orange,alpha=.1)
ax.axhline(100*ref['p2_win'],color=orange,ls='--',lw=1.3,label='R06 + B: optimized early + own D1')
ax.annotate('48.7711%',(8,100*new['p2_win']),xytext=(-12,-25),textcoords='offset points',ha='right',color=teal,fontweight='bold')
ax.set(xticks=range(1,9),xticklabels=[f'rho{i:02d}' for i in range(1,8)]+['rho07\n5k extension'],
       xlim=(.7,8.5),ylim=(46.1,49.65),ylabel='P2 win rate — higher is better',
       title='Rho: stronger early attacks reveal progress that direct D1 misses')
ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis='y',alpha=.2)
ax.legend(loc='lower right',fontsize=9,frameon=False)
fig.supxlabel('Original rho points: 2,000 CFR+ updates each. Shaded point: reconstructed, fixed-menu extension.\n95% sampling CIs; optimized scores use 4,194,304 games each.',fontsize=10)
for suffix in ('png','svg'):fig.savefig(ROOT/f'docs/figures/rho_final_meta_20261029.{suffix}',dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(13,5.3),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
ax=axes[0];updates=[int(m['job']['tag'].split('_')[-1]) for m in ext]
points(ax,updates,ext,blue,'Direct own D1')
ax.axvline(2000,color='#9aa5b5',ls=':',lw=1.4)
ax.axvspan(2000,5200,color='#eef2f8',zorder=0)
points(ax,[5000],[new],teal,'Own optimized early + D1 (5k only)',linestyle='none')
ax.set(xlim=(300,5200),ylim=(48.3,49.5),xlabel='CFR+ updates in reconstructed run',ylabel='P2 win rate',title='More work on the same menu helps')
ax.text(2150,48.35,'4× deals per update after 2k',fontsize=9,color='#53647a')
ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis='y',alpha=.2)
ax.legend(loc='upper left',fontsize=9,frameon=False)
ax=axes[1]
rows=[by[('R06','optimized')],by[('rho06','optimized')],by[('rho07','optimized')],new]
labels=['R06 + B','rho06 + S2','rho07 + S2\n(original 2k)','rho07 + S2\n(extended 5k)']
for i,m in enumerate(rows):
    y=100*m['p2_win'];lo,hi=100*np.array(m['p2_win_ci95'])
    ax.errorbar(y,i,xerr=[[y-lo],[hi-y]],fmt='o',capsize=5,color=teal if i==3 else blue,ms=8)
    ax.text(y,i+.23,f'{y:.4f}%',ha='center',fontsize=10)
ax.set(yticks=range(4),yticklabels=labels,ylim=(3.65,-.55),xlim=(47.85,48.95),
       xlabel='P2 wins vs own optimized early + D1',title='Final gain survives the stronger test')
ax.xaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis='x',alpha=.2)
fig.supxlabel('Error bars: 95% game-sampling CIs. No optimized-start curve was measured for intermediate extension checkpoints.',fontsize=10)
for suffix in ('png','svg'):fig.savefig(ROOT/f'docs/figures/rho_final_extension_20261029.{suffix}',dpi=180)
plt.close(fig)

section=['## Final results: completed 5k diagnostic (29 October write-up)','',
    f"**Best measured rho policy: reconstructed rho07 at 5,000 updates, {fmt(new)} P2 wins**",
    'against optimized early play plus its **own** frozen D1 continuation, over',
    '**4,194,304 games**. The target keeps S13500 as its P2 neural suffix.','',
    f"Relative to original rho07: **{change('rho07')}**. Relative to R06+B:",
    f"**{change('R06')}**. These paired intervals use saved matched counter-stream",
    'samples, with each defender facing its own attacker; they are not head-to-head scores.','',
    '![Rho meta-iteration results with direct and optimized-start attackers](../../figures/rho_final_meta_20261029.png)','',
    '| Target policy | P2 wins vs direct own D1 [95% CI] | P2 wins vs optimized early + own D1 [95% CI] |',
    '| --- | --- | --- |']
for tag in ['R06']+[f'rho{i:02d}' for i in range(1,8)]:
    section.append(f"| {tag} | {fmt(by[(tag,'direct')])} | {fmt(by[(tag,'optimized')])} |")
section.append(f"| **rho07 extended 5k** | **{fmt(by[('rho07_ext_05000','direct')])}** | **{fmt(new)}** |")
section += ['',
    'Original policies use their 2,000-update snapshots. All optimized-start rows',
    'have 4,194,304 games. Direct-D1 rows have 1,048,576, except extended 5k',
    '(4,194,304). All percentages are from **P2\'s perspective**.','',
    '### What the series established','',
    '1. **S alone was vulnerable to a better opening attacker.** Its original',
    '   optimized-start replay was 45.0938% [44.7904%, 45.3972%], n=65,536.',
    '   This lower-precision baseline is historical; it was not rerun here.',
    '2. **Reoptimizing early P2 decisions with S2 continuations helped.** Rho01',
    '   through rho04 improved substantially under the stronger diagnostic, even',
    '   while the direct-D1 score fell. Direct D1 alone would misread this trend.',
    '3. **Late menu expansion plateaued.** Original rho07 minus rho06 was',
    '   -0.0019 pp [-0.0224, +0.0186] on matched samples. No measurable gain.',
    '4. **More CFR+ computation on the existing menu still helped.** The final',
    '   stronger diagnostic confirms a gain beyond that meta-iteration plateau.',
    '   It does not isolate extra updates from increased deals/update or',
    '   reconstruction differences, because all three changed together.','',
    '![Rho07 fixed-menu extension and final stronger-attacker comparison](../../figures/rho_final_extension_20261029.png)','',
    '### What the final diagnostic actually did','',
    'Freeze the exact extended 5k policy. Build a **new continuation column for',
    'D1 of that policy**, covering 864,501 four-claim histories with 16 rollout',
    'replicates. Optimize the attacker\'s first two P1 decisions by exact backward',
    'induction over those sampled continuation values. Thereafter the attacker',
    'uses that frozen D1 policy. Independently replay the resulting complete',
    'attacker against the frozen target. No new defender or menu iteration ran.','',
    f"The table predicted **{100*final['optimization']['estimated_table_p2_win']:.4f}%** P2 wins;",
    f"the independent replay gave **{fmt(new)}**. The close agreement is reassuring",
    'for this diagnostic, but does not bound exploits outside this attacker class.',
    'Scalar/native parity on 128 matched trajectories had maximum score error',
    f"**{final['parity']['max_score_error']:.3g}**, with policy-row error **0**. Saved",
    'input hashes identify the exact suffix, target tables and optimized attacker.','',
    '| Final diagnostic stage | Measured elapsed |','| --- | ---: |',
    f"| New own-D1 continuation column | {final['column_timing']['wall_seconds']/60:.2f} min |",
    f"| Early backward optimization | {final['optimization']['seconds']/60:.2f} min |",
    f"| 4,194,304-game replay scoring | {new['seconds_this_session']:.2f} s |",
    f"| Entire pipeline, including startup/checks | {(final['status']['updated']-final['status']['started'])/60:.2f} min |",'',
    'The expensive operation remains continuation construction, not high-sample',
    'replay. The column used eight workers and averaged 111.63 histories/second.','',
    '### Interpretation and limits','',
    '- The best measured P2 candidate in this comparison is **rho07 extended 5k + S2**.',
    '- This supports insufficient optimization of the fixed menu as one contributor',
    '  to the plateau; it does not prove additional meta iterations would be useless.',
    '- The extension is a **reconstructed run**, not an exact resume of original',
    '  rho07. Its reconstructed 2k policy differs from the original. Intermediate',
    '  extension checkpoints only have direct-D1 scores, so there is no measured',
    '  stronger-attacker learning curve within that reconstructed run.',
    '- CIs describe game-sampling noise conditional on the frozen policies.',
    '  They exclude continuation Monte Carlo error, attacker optimization error',
    '  and attacks outside optimized early play plus D1. These are not exact',
    '  exploitability measurements. R06 uses B suffix; rho uses S2, so that',
    '  comparison does not isolate suffix quality from early policy optimization.',
    '- Meta iterations remain stopped. The evaluation pipeline is complete;',
    '  this write-up launched no new training or evaluation.','',
    '### Reproducibility and artifact locations','',
    '- Final policy: `artifacts/cfr69_rho07_extended_20261028/solve_rho07/snapshot_05000`.',
    '- Neural suffix: `artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy`.',
    '- New attacker and scores: `artifacts/cfr69_rho07_5k_diagnostic_20261028/`',
    '  (`optimized_early/early_policy.npz`, `replay/rho07_ext_05000/optimized/`).',
    '- [Final evidence, hashes, paired differences and timings](../../data/rho07_final_report_evidence_20261029.json).',
    '- [Original-series precision scores](../../data/rho_tensor_precision_20261028.json).',
    '- [Paired intermediate-checkpoint comparisons](../../data/rho_paired_late_comparisons_20261028.json).',
    '- Figure/report generator: `scripts/report_rho_final.py`; PNG and SVG figures',
    '  are saved under `docs/figures/rho_final_*_20261029.*`.','']

folder=ROOT/'docs/experiments/69_claim'
main=folder/'2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md'
text=main.read_text(encoding='utf-8').split('## Final results: completed 5k diagnostic')[0]
main.write_text(text.rstrip()+'\n\n'+'\n'.join(section),encoding='utf-8')

extended=folder/'2026-10-28_15-11-08_rho07_extended_cfr.md'
text=extended.read_text(encoding='utf-8').split('## Final stronger-attacker result')[0]
text=text.replace('is rescoring all extended checkpoints','completed rescoring all extended checkpoints')
text=text.replace('There is no optimized-start + own-D1 score for\nthe new update5,000 policy without constructing its own continuation column.',
                  'A separate own-D1 column and optimized-start replay have now completed for\nthe new update5,000 policy; see the final result below.')
addition=['## Final stronger-attacker result (29 October write-up)','',
    f"**P2 wins: {fmt(new)}**, 4,194,304 independent replay games against",
    'optimized first two P1 decisions plus the extended policy\'s own frozen D1.','',
    f"Compared with original rho07: **{change('rho07')}**; versus R06+B:",
    f"**{change('R06')}**, paired on matched counter streams. The table prediction",
    f"was {100*final['optimization']['estimated_table_p2_win']:.4f}%. The independent replay is the reported policy score.",'',
    '![Fixed-menu CFR+ learning curve and final optimized-start comparison](../../figures/rho_final_extension_20261029.png)','',
    '| CFR+ updates | P2 wins vs direct own D1 [95% sampling CI] | Games |',
    '| ---: | --- | ---: |']
for m in ext:addition.append(f"| {int(m['job']['tag'].split('_')[-1]):,} | {fmt(m)} | {m['games']:,} |")
addition+=['','No optimized-start scores were generated for the intermediate extension',
    'snapshots. The 5k stronger result confirms improvement over original rho07,',
    'but reconstruction, more samples/update and more updates are not separately',
    'controlled. The final column took 129.07 minutes, early optimization 11.53',
    'minutes, and 4M-game replay scoring 29.98 seconds. Full pipeline: 141.53 minutes.','',
    '[Full series results, paired CIs, method, timing and interpretation](2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md#final-results-completed-5k-diagnostic-29-october-write-up).',
    'All confidence intervals cover replay sampling noise only. No further training',
    'was launched. The final policy, its own optimized attacker, scores and hashes',
    'are retained on the rho VM; numerical report evidence is saved locally.','']
extended.write_text(text.rstrip()+'\n\n'+'\n'.join(addition),encoding='utf-8')
print('Wrote rho series report, extension results and two PNG/SVG figures.')
