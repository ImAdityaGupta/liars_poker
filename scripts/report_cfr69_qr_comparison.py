"""Render the completed matched Q/R comparison locally (no game computation)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'artifacts/cfr69_qr_common_attack_20261025/full/metrics.json').read_text())
folder=root/'docs/experiments/69_claim'
names=['B','Q08','R01','R05','R06','R07']
attacks=['B','J','M10','optimized_Q08_D1','optimized_R01_D1','optimized_R06_D1']
labels=['B','J','M10','Q08 optimized attack','R01 optimized attack','R06 optimized attack']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,3,figsize=(15,8),sharey=True)
colors=['#8c99a7','#5687b8','#d8a54d','#87b6a4','#207b68','#6b9c89']
for ax,attack,label in zip(axes.flat,attacks,labels):
    rows=[d['scores'][attack][n] for n in names]
    v=np.array([r['p2_win'] for r in rows])*100
    ci=np.array([r['p2_win_ci95'] for r in rows])*100
    ax.bar(names,v,color=colors,width=.66)
    ax.errorbar(names,v,yerr=np.stack((v-ci[:,0],ci[:,1]-v)),fmt='none',ecolor='#223344',capsize=3)
    for n,y in zip(names,v):ax.text(n,y+1,f'{y:.2f}',ha='center',fontsize=10)
    ax.set_title(f'P2 vs {label}',loc='left',fontweight='bold');ax.set_ylim(37,56.5)
    ax.axhline(50,color='#aab5bf',linestyle=':',lw=1);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('R learns useful second decisions — fixed-opponent scores tell only part of the story',fontsize=17,fontweight='bold',y=1.01)
fig.supylabel('P2 win rate (%) · 95% sampling confidence intervals')
fig.tight_layout();fig.savefig(folder/'cfr69_qr_common_attack.png',dpi=170,bbox_inches='tight');plt.close(fig)
rows=[]
for n in d['defenders']:
    entries=[]
    for a in attacks:
        s=d['scores'][a][n];lo,hi=s['p2_win_ci95']
        entries.append(f"{100*s['p2_win']:.3f}% [{100*lo:.3f}, {100*hi:.3f}]")
    rows.append('| '+n+' | '+' | '.join(entries)+' |')
report='''# Q/R common attacks and P2 selection for neural suffix training

Completed 25 October 2026. All scores below are **P2 win rates**; higher is better.

## Decision

Use **M10 for P1 and R06 for P2**, fixing their first two decisions and training both suffixes.
R05, R06 and R07 are nearly tied on this panel. R06 has a completed attack optimized specifically against it,
so it provides a better documented starting point than R07. This is a practical selection, not proof R06 is optimal.

## Results

![Matched Q/R evaluation with sampling confidence intervals](cfr69_qr_common_attack.png)

Each cell uses 32,768 matched deals (seed 202610252). Brackets are 95% sampling CIs.
CALL is integrated exactly at each visited decision, and continuing raises are sampled.
The optimized attackers freeze both their optimized early actions and their subsequent D1 policy against their
original target. They are **the same attacker across defenders**. These cross-play columns are not fresh attacks
against every cell, nor exact exploitability measurements.

| P2 policy | P1 B | P1 J | P1 M10 | Q08 optimized attack | R01 optimized attack | R06 optimized attack |
|---|---|---|---|---|---|---|
'''+ '\n'.join(rows)+'''

## What this establishes

- R06 scores 48.752% against Q08's optimized attack, versus Q08's 44.793%: a 3.96 percentage point gain.
- R01's attractive fixed-opponent scores hide its weakness to its own optimized attack: 40.166% P2 wins.
- R06 versus M10 is 49.476%, compared with Q08's 48.875% and pure B's 50.055%.
  R therefore improves on Q in this matched comparison, while remaining below B against M10.
- Restoring B at R06's second decision drops the Q08-attacker score from 48.752% to 45.036%.
  The learned second decision is doing useful work. Its value cannot be inferred from J alone.
- On M10, R06's first decision with B's second scores 49.562%; adding R06's second gives 49.476%.
  Most of the fixed-M10 gap to B is therefore already present in the first reply. This ablation does not prove
  either component is independently optimal: changing the first reply also changes ranges at the second.
- The late R policies are close together. This panel supports moving to suffix learning, but does not establish
  whether more R meta iterations would eventually help.

The hybrid B-first/R06-second is useful diagnostically, but we have not generated its own optimized attacker.
Selecting it on these fixed columns would risk overfitting this evaluation panel.

## Behavior and reach

'''
for n in ('B','Q08','R06'):
    p=d['action_profiles'][n]
    report+=f"- {n}: first-reply CALL mass {100*p['first_call_probability']:.2f}%; second-reply CALL mass on common contexts {100*p['second_call_probability_on_B_reached_roots']:.2f}%; second P2 decision reached in {100*p['second_reach_vs_M10']:.2f}% of sampled M10 games.\n"
report+='''
First-reply contexts are weighted by M10 openings. Second-reply comparisons use the same M10+B-reached contexts,
so differences in CALL probabilities are policy differences rather than different input distributions.
The reach statistic uses each policy's own first reply. These are descriptive samples, not exact enumerations.

## Reproducibility

- Script: `scripts/compare_cfr69_q_r_policies.py`.
- Local and VM data: `artifacts/cfr69_qr_common_attack_20261025/full/`.
- `metrics.json` includes paired differences and action profiles; per-game win arrays permit paired reanalysis.
- Downloaded archive SHA256: `2ae923f2d8cb4d101ea467469b9975a8f3c222b14750107bd7ff37e574b23664`.
- R continuation building was paused at 286,336 / 864,501 roots in `column_d1_r07`; it remains paused for neural training.
'''
(folder/'2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md').write_text(report,encoding='utf-8')
print('Wrote comparison report and figure')
