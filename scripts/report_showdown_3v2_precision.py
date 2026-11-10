"""Create the seven-snapshot precision table and plot from saved summaries."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/showdown_3v2_precision_20261028.json').read_text())
before=json.loads((ROOT/'docs/data/showdown_3v2_precision_before_20261028.json').read_text())
rows=sorted(data['summaries'],key=lambda r:r['iteration'])
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for source,label,color,offset in (([before[str(r['iteration'])] for r in rows],'Original 1M games/seat','#a2a7b1',-25),
                                 (rows,'4M games/seat','#177f85',25)):
    x=np.array([r['iteration'] for r in source])+offset;y=100*np.array([r['exploitability_estimate'] for r in source])
    ci=100*np.array([[r['low'],r['high']] for r in source]).T
    ax.errorbar(x,y,yerr=np.abs(ci-y),marker='o',capsize=4,lw=1.3,label=label,color=color)
ax.axhline(0,color='#444',lw=.8,ls='--');ax.grid(axis='y',alpha=.2)
ax.set(xlabel='Published O4 iteration',ylabel='Restricted D1 gap (%)',title='3v2: tighter sampling intervals near zero')
ax.set_xticks([r['iteration'] for r in rows]);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
fig.savefig(ROOT/'docs/figures/showdown_3v2_precision_20261028.png',dpi=170);plt.close(fig)
def pct(x):return f'{100*x:.4f}%'
lines=['# Showdown 3v2: seven-snapshot precision replay','',
       '28 October2026. Training paused cleanly at user request; it remains paused.',
       'Extended existing D1 evaluation streams from1,048,576 to4,194,304 games per seat',
       'for the seven latest published O4 policies. Policy hashes, seed20261028,',
       'tensor evaluator and hand weighting are unchanged. Existing samples are reused.',
       'The gap CI uses the paired covariance of the two attacker-score columns.','',
       '![3v2 precision curve](../../figures/showdown_3v2_precision_20261028.png)','',
       '| O4 update | P1 wins | P2 wins | D1 gap [95% sampling CI] |',
       '| ---: | ---: | ---: | --- |']
for r in rows:lines.append(f"| {r['iteration']:,} | {pct(1-r['p_second'])} | {pct(1-r['p_first'])} | {pct(r['exploitability_estimate'])} [{pct(r['low'])}, {pct(r['high'])}] |")
lines+=['','## Paired changes','',
    'Negative values mean the latest snapshot has a lower gap. All comparisons',
    'use the same4,194,304 counter-stream positions.','',
    '| Latest vs earlier | Gap change [95% CI], percentage points |','| --- | --- |']
for r in data['paired_gap_changes']:
    lines.append(f"| {r['latest']:,} vs {r['earlier']:,} | {100*r['gap_change']:+.4f} [{100*r['ci95'][0]:+.4f}, {100*r['ci95'][1]:+.4f}] |")
lines+=['','## Interpretation and next decisions','',
    'A small D1 gap is evidence against this restricted attacker, not a certificate',
    'of Nash equilibrium. Near-zero estimates justify checking attacker strength',
    'before spending more on the same training recipe. Do not clip intervals at zero.',
    'No allocation was removed or resumed during this evaluation.','',
    'The2v4 and4v2 late-fitting plans are still pending their next visits; their',
    'flat recent curves do not yet test those plans.3v3 remains the clearest case',
    'for more training;2v3 appears to have substantially slowed.','',
    'Execution:8,192/32,768/65,536 trajectory batches checked;65,536 selected,',
    '65,536 inference rows. Save262,144-game blocks, one GPU owner, no Python game loop.',
    'VM artifacts: `artifacts/showdown_rank6_rotation_20261028/precision_3v2`.',
    '[Saved scores and comparisons](../../data/showdown_3v2_precision_20261028.json).','']
(ROOT/'docs/experiments/showdown_rank6/2026-10-28_23-18-50_3v2_precision_and_allocation_review.md').write_text('\n'.join(lines),encoding='utf-8')
