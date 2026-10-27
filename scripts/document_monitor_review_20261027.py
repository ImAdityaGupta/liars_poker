"""Record existing dashboard evidence; no VM operations or new evaluations."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/data/experiment_monitor_review_20261027'
OUT.mkdir(parents=True,exist_ok=True)
docs=ROOT/'docs/experiments/69_claim'
def load(port):
    return json.loads((ROOT/f'artifacts/monitor{port}_audit.json').read_text(encoding='utf-8-sig'))
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def append(path,heading,body):
    text=path.read_text(encoding='utf-8')
    marker='\n## '+heading+'\n'
    text=text.split(marker)[0]
    path.write_text(text.rstrip()+'\n'+marker+'\n'+body.strip()+'\n',encoding='utf-8')
def pct(x):return f'{100*x:.3f}'
def score(d,seat='p1'):
    if not d:return 'Pending'
    lo,hi=d[f'{seat}_win_ci95']
    return f"{pct(d[f'{seat}_win'])}% [{pct(lo)}, {pct(hi)}]"

h,m,r=load(18800),load(18802),load(18801)
save('hybrid_18800.json',{k:h[k] for k in ('server_time','status','evaluations','training_total_rows')}|{'last_training':h['training'][-1]})
save('mu_18802.json',{k:m[k] for k in ('now','status','baseline','baseline_early','rounds','events','columns')})
save('rho_18801.json',{k:r[k] for k in ('now','status','baseline','baseline_early','rounds')})
initial=h['evaluations'][0]['metrics'];last=h['evaluations'][-1];metrics=last['metrics']
body='''Port **18800** is this experiment. It is **paused at update 13,514**;
the last published and evaluated average is **13,500**, subsequently frozen
as **S** for rho/mu. The dashboard remains available as a results monitor,
not evidence of ongoing hybrid training. Total measured training time was
**7.35 hours**, with **107.873 billion sampled claim edges**. The latest update
took 2.03 seconds, with traversal batches 2,048 / 4,096.

### Final published whole-game scores

65,536 deals per cell. Each row is the **named player's win rate**; higher is
better. Changes and their CIs are the saved paired comparisons against the
initial M10+B (P1) / R06+B (P2) policies. CIs cover evaluation sampling only.

| Seat / opponent | Initial win | S at 13,500, 95% CI | Paired change, pp, 95% CI |
| --- | ---: | --- | --- |
'''
for key,label in [('P1_fresh_D1','P1 / own fresh D1'),('P1_B','P1 / B'),('P1_J','P1 / J'),('P1_prefix_B','P1 / R06+B'),('P2_fresh_D1','P2 / own fresh D1'),('P2_B','P2 / B'),('P2_J','P2 / J'),('P2_prefix_B','P2 / M10+B')]:
    d=metrics[key];lo,hi=d['ci95'];dl,dh=d['delta_ci95']
    body+=f"| {label} | {pct(initial[key]['win'])}% | {pct(d['win'])}% [{pct(lo)}, {pct(hi)}] | {100*d['delta_vs_baseline']:+.3f} [{100*dl:+.3f}, {100*dh:+.3f}] |\n"
body+='''
P1 remains worse against its own fresh D1, while P2 improves against D1 and
all three fixed opponents. The earlier 10,500 behavior figures remain useful
but describe that checkpoint, not 13,500; the separate same-state suffix audit
uses 12,500. Neither is silently relabelled as the final policy.

### Stronger evaluation changes the interpretation

The subsequent rho baseline evaluates this same S2 against **optimized P1 first
two decisions + its own frozen full D1 continuation**:

'''+f"**S2 wins {score(r['baseline_early'],'p2')}**, n=65,536.\n\n"+'''Historical R06's corresponding score is **47.8048% [47.4680, 48.1417]**.
This historical comparison is unpaired, but it clearly cautions against claiming
that S2 is less exploitable than R06 solely from the direct-D1 improvement.
The stronger attacker exposes weakness hidden by the direct-D1 opening.

For S1, mu's separate baseline gives **'''+score(m['baseline_early'])+'''**
against optimized P2 first response + own D1. The P1 and P2 diagnostics optimize
different numbers of attacker decisions and are not interchangeable estimates
of exact exploitability. The [rho report](2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md)
and [mu report](2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md) track the
subsequent early-table reoptimization with S continuations.

### Documentation and evidence map

- This file: recipe, correctness, launch, final 13,500 scores and run state.
- [Overnight results](2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md):
  10,500 strength trajectory, opening probabilities, cross-play and game lengths.
- [Suffix behavior](2026-10-26_15-20-50_69_claim_hybrid_suffix_behavior.md):
  12,500 versus B at identical third-and-later decision inputs, calls/entropy/raises.
- [Archived dashboard evidence](../../data/experiment_monitor_review_20261027/hybrid_18800.json):
  **all published evaluation snapshots**, final training state and last update.
  [Stronger baseline evidence](../../data/experiment_monitor_review_20261027/rho_18801.json).

This review reads existing results only. It does not restart hybrid training or
run additional games. Old paragraphs referring to resumed training describe
the earlier 26 October audits; the current state is the pause recorded above.
'''
append(docs/'2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md','Final snapshot and documentation review — 27 October',body)
append(docs/'2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md','Later results and current interpretation — 27 October','''This report's figures and behavior tables remain the **10,500-update** audit.
The run later paused at 13,514, after publishing **13,500** as S. The
[main report's final-results section](2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md#final-snapshot-and-documentation-review--27-october)
now contains all eight final whole-game scores, paired CIs, archived dashboard
history, and the subsequent stronger attacker results.

The key qualification to the earlier P2 interpretation is now measured:
S2 wins **45.094% [44.790, 45.397]** against optimized early play + own D1,
versus the historical R06 result **47.805% [47.468, 48.142]**. Thus improvement
against direct D1 did not establish improvement against this stronger attack.
No new behavior measurements were run for this documentation update.''')

body='''This updates the launch-only results section above using existing dashboard
and saved evaluation data. **Mu01–mu06 have completed their 2,000-update solves**;
the runner is building **D1(mu06)'s continuation column**, after which its
optimized-first diagnostic will become available. S1 remains the frozen
continuation throughout. Every row below is **P1 wins**; higher is better.

### Main diagnostics

65,536 evaluation games per reported cell; brackets are 95% sampling CIs.
The stronger column optimizes P2's first decision and then uses the target's
own frozen full D1. It is not a two-decision optimized P2 attack.

| Policy | Own fresh D1 | Optimized first response + own D1 | CFR solve minutes |
| --- | --- | --- | ---: |
'''
body+=f"| Frozen S1 baseline | {score(m['baseline']['D1'])} | {score(m['baseline_early'])} | — |\n"
for row in m['rounds']:
    body+=f"| {row['tag']} | {score(row['final'].get('D1'))} | {score(row.get('optimized'))} | {row['solve']['elapsed_seconds']/60:.2f} |\n"
body+='''
### Fixed opponents

| P1 policy | Against B2 | Against J2 | Against complete S2 |
| --- | --- | --- | --- |
'''
for tag,final in [('Frozen S1',m['baseline'])]+[(x['tag'],x['final']) for x in m['rounds']]:
    body+=f"| {tag} | {score(final.get('B'))} | {score(final.get('J'))} | {score(final.get('S'))} |\n"
body+='''
### Interpretation

The optimized-first diagnostic rises from **46.861% for S1** to **48.852% for
mu05**, a **1.990 percentage-point** difference in the point estimates. Mu01
does not improve that baseline; the main jump arrives at mu02, followed by
smaller fluctuations/gains. Do not claim every consecutive iteration improves
significantly: the marginal CIs overlap, and a paired difference interval has
not been computed in this review. Mu06's own stronger score is still pending.

The observed CFR solves take **5.2–7.0 minutes** each. These times exclude
continuation construction and evaluation and are not full meta-iteration times.
The improvements provide evidence that reoptimizing early play helps make use
of S1's suffix; they do not isolate whether S1 is intrinsically stronger than B
or certify exact exploitability. Cross-series comparisons need matched attackers.

[Archived evidence](../../data/experiment_monitor_review_20261027/mu_18802.json)
contains final scores, every 500/1,000/1,500/2,000 checkpoint diagnostic, stage
events and column metadata for this review. Intermediate curves use 16,384
games, final curves use 65,536. The smaller-sample checkpoints must not be
mistaken for equally precise final evaluations. No training settings or jobs
were changed to prepare this update.
'''
append(docs/'2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md','Outcome review — 27 October',body)
print('Updated hybrid final results, overnight cross-reference, mu results; archived all dashboard evaluation rows.')
