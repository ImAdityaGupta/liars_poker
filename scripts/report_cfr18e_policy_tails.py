"""Render the saved exact tail audit as a figure and experiment report."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'artifacts/cfr18e_policy_tails_0015m.json'
d=json.loads(source.read_text())
assert len(d['variants'])==8
data=ROOT/'docs/data/cfr18e_policy_tails_0015m.json';data.write_text(json.dumps(d,indent=2)+'\n')
names=['Original','Drop <0.01%','Drop <0.1%','Drop <0.5%','Drop <1%','Drop <2%','Snap ≥99%','All argmax']
x=np.array([v['exploitability'] for v in d['variants']]);opening=np.array(d['opening'])
fig,axes=plt.subplots(2,1,figsize=(12,10),gridspec_kw={'height_ratios':[1,1.6]},layout='constrained')
ax=axes[0];bars=ax.bar(names,x,color=['#425e78']+['#248b88' if v<x[0] else '#c76852' for v in x[1:]])
ax.set_yscale('log');ax.set_ylabel('Exact exploitability (log scale)');ax.set_title('18e O4 at update 4,722: does rounding remove exploitability?',loc='left',weight='bold')
ax.axhline(x[0],color='#425e78',linestyle='--',linewidth=1);ax.tick_params(axis='x',labelrotation=15)
ax.bar_label(bars,labels=[f'{v:.5f}' for v in x],padding=4,fontsize=9);ax.set_ylim(min(x)*.7,max(x)*1.9)
ax.grid(axis='y',alpha=.15)
ax=axes[1];cols=np.arange(1,9);im=ax.imshow(opening[:,cols]*100,vmin=0,vmax=100,cmap='Blues',aspect='auto')
ax.set_xticks(np.arange(len(cols)),[d['actions'][j].replace('RankHigh','High') for j in cols],rotation=25,ha='right')
ax.set_yticks(np.arange(10),[','.join(map(str,h)) for h in d['hands']]);ax.set_ylabel('P1 private hand')
ax.set_title('Opening probabilities: high cards and pairs (remaining raises omitted)',loc='left')
for i in range(10):
    for j,c in enumerate(cols):
        v=opening[i,c]*100;ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>55 else '#172f40',fontsize=9)
fig.colorbar(im,ax=ax,label='Probability (%)',shrink=.8)
fig.savefig(ROOT/'docs/figures/cfr18e_policy_tails_0015m.png',dpi=160);plt.close(fig)

text='''# 18e O4 policy: small probability tails versus meaningful mixtures

## Snapshot and question

Inspect the latest completed O4 snapshot at the start of this audit:
**15 measured training minutes, update 4,722**, exact exploitability
**0.0062753167**. Source:
`artifacts/cfr18e_ramp8m_20261027/ramp8m/policy_snapshots/0015m/average_policy`.
Training continued unchanged on the VM. This is an early policy, not the final
20-hour result; later snapshots may behave differently.

The question is whether remaining exploitability is mostly avoidable probability
leakage near 0%/100%. We compile the frozen neural policy once, change its action
probabilities in memory, and calculate **a fresh full exact best response in both
seats for every variant**. CALL and EXACT remain separate legal actions.
No source policy or production dashboard score is replaced.

## Exact rounding experiment

![Exact exploitability after rounding, and P1 opening probabilities](../../figures/cfr18e_policy_tails_0015m.png)

| Transformation | Exact exploitability | Change from original | BR(P1) wins | BR(P2) wins |
| --- | ---: | ---: | ---: | ---: |
'''
for name,v in zip(names,d['variants']):
    text+=f"| {name} | {v['exploitability']:.8f} | {(v['exploitability']/x[0]-1)*100:+.1f}% | {v['p_first']*100:.5f}% | {v['p_second']*100:.5f}% |\n"
text+='''
“Drop” sets each legal action below the cutoff to zero, then renormalizes the
remaining probabilities. “Snap ≥99%” makes a row deterministic only when one
action already has at least 99% probability. “All argmax” makes every decision
deterministic. All transformations apply to both players and all public histories.
There is no evaluation sampling CI: this is exact tree evaluation, subject to
numerical precision. The original score reproduced the published evaluator exactly.

**Conclusion:** trimming below 0.1% removes about **13.6%** of the original gap.
This identifies a useful small-tail component, but does not explain most of the
remaining exploitability. More aggressive pruning worsens the score. This finite
sweep does not rule out more selective, state-dependent cleanup; neither does it
establish a universally useful cutoff for later snapshots.

## What the policy actually does

The heatmap above shows the opening for every private rank hand. Some examples:

- Holding **1,2**: high 4 **71.11%**, pair 3 **10.26%**, pair 2 **9.14%**,
  pair 1 **3.28%**, plus smaller high-card claims and other raises.
- Holding **2,2**: pair 2 **64.76%**, high 4 **17.76%**, with several smaller
  high-card choices. A blanket deterministic conversion is a substantial change.
- Holding **4,4**: high 4 **98.69%**. Some opening rows are already near-pure.

Examples at subsequent decisions, selected by reach against the original
policy's exact best responder:

- **P2 holds 1,2 after high 4:** CALL **48.37%**, pair 4 **46.31%**, pair 1
  **3.64%**, pair 2 **1.62%**. The two main actions are far from 0%/100%.
- **P2 holds 1,3 after high 4:** CALL **60.06%**, pair 4 **33.11%**, pair 1
  **5.05%**, pair 3 **1.69%**.
- **P1 holds 2,3 after high 4 → pair 4:** CALL **99.99913%**. The policy has
  already learned an effectively deterministic decision here.

These are observed distributions, not a proof that each displayed mixture is
the equilibrium mixture. Some actions could be nearly indifferent; probability
distance from a pure action does not measure its contribution to exploitability.

## Reach-weighted policy shape

Weight infosets by exact chance-and-policy reach, using correct card-removal
weights. Percentages below are shares of a player's **decision visits**, not
shares of all stored rows or percentages of games. Each seat's exact-BR panel
uses its own attacker in a separate matchup.

| Context | Seat | Expected decisions/game | Visits with max action ≥99% | Visits with max action <95% |
| --- | --- | ---: | ---: | ---: |
'''
for context,rows in d['reach_summaries'].items():
    for r in rows:
        text+=f"| {'Self-play' if context=='self_play' else 'Against own exact BR'} | P{r['seat']+1} | {r['expected_decisions']:.3f} | {100*r['dominant_99_fraction']:.2f}% | {100*r['genuinely_mixed_fraction_max_below_95']:.2f}% |\n"
text+='''
In self-play, EXACT ends **'''+f"{100*sum(r['expected_exact_actions'] for r in d['reach_summaries']['self_play']):.2f}%"+'''** of games;
CALL accounts for the rest, up to numerical rounding. EXACT is meaningfully
used, not just an extra output with negligible probability.

## Evidence and practical implication

- [Full numerical audit, opening rows and example infosets](../../data/cfr18e_policy_tails_0015m.json).
- Audit: `scripts/analyze_cfr18e_policy_tails.py`; report/figure:
  `scripts/report_cfr18e_policy_tails.py`.
- CPU-only, one numerical thread; no training pause, new learning or GPU rollout.
- Each variant checks legal actions and normalized rows. The original exact
  score must match its recorded value within 1e-7 before proceeding.
- [Parent training experiment](2026-10-27_00-12-00_18e_ramp8m.md).

Keep the unmodified O4 policy as the production result. Probability trimming is
an inexpensive evaluated postprocessing candidate, not evidence that training
only needs to push every action to zero or one. The remaining gap may combine
incorrect support, inaccurate mixture weights, and neural average-fit error;
this audit does not separate all three.
'''
(ROOT/'docs/experiments/18_claim/2026-10-27_00-53-10_18e_o4_probability_tail_audit.md').write_text(text,encoding='utf-8')
print('Wrote report, figure and numerical audit.')
