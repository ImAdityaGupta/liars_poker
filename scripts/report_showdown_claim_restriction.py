"""Render the compact, reproducible restriction-screen results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'docs/data/showdown_claim_restriction_20261103'
OUT = ROOT/'docs/experiments/showdown_rank6/2026-11-03_03-10-00_claim_restriction_screen.md'
CASES = ['nearest4', 'nearest8', 'nearest12', 'family4']
LABELS = ['Nearest 4', 'Nearest 8', 'Nearest 12', 'Nearest 4\n+ family steps']


def aggregate(data, mode, start=4, seat=None):
    rows = [r for r in data['coverage'][mode].values()
            if r['depth'] >= start and (seat is None or r['seat'] == seat)]
    decisions = sum(r['decisions'] for r in rows)
    raises = sum(r['raise_mass'] for r in rows)
    excluded = {c: sum(r['excluded'][c] for r in rows) for c in CASES}
    return decisions, raises, excluded


def main():
    datasets = {name: json.loads((DATA/name/'results.json').read_text())
                for name in ('2v2', '3v5-hybrid', '5v5-hybrid')}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), constrained_layout=True)
    colors = ['#2563eb', '#0f766e', '#a16207', '#9333ea']
    coverage_rows, score_rows, depth_rows = [], [], []
    for col, (name, data) in enumerate(datasets.items()):
        title = name.replace('-hybrid', '')
        for j, mode in enumerate(('selfplay', 'own_d1')):
            n, r, ex = aggregate(data, mode)
            axes[0, col].bar(np.arange(4)+(j-.5)*.36,
                [100*ex[c]/r if r else 0 for c in CASES], .36,
                label=['Self-play', 'Own D1'][j], color=['#94a3b8', '#2563eb'][j])
            coverage_rows.append(f'| {title} | {mode} | {n:,} | {100*r/n:.2f}% | '+
                ' | '.join(f'{100*ex[c]/r:.2f}%' if r else 'n/a' for c in CASES)+' |')
            for seat in (0, 1):
                sn, sr, sx = aggregate(data, mode, seat=seat)
                total = sum(x['decisions'] for x in data['coverage'][mode].values() if x['seat']==seat)
                # Self-play was run once for each marginalized seat; thus 2N games.
                games = data['games_per_seat'] if mode=='own_d1' else 2*data['coverage_games_per_seat']
                first = sum(x['decisions'] for x in data['coverage'][mode].values()
                            if x['seat']==seat and x['depth']==4+seat)
                depth_rows.append(f'| {title} | {mode} | P{seat+1} | {100*first/games:.2f}% | {100*sn/total:.2f}% |')
        axes[0, col].set_title(title, fontweight='bold')
        axes[0, col].set_ylabel('Late raise probability excluded (%)')
        axes[0, col].set_xticks(range(4), LABELS, fontsize=8)
        axes[0, col].legend(fontsize=8)
        vals = [data['scores'][c+'_after4']['gap_change_pp'] for c in CASES]
        axes[1, col].bar(range(4), [v['mean'] for v in vals], color=colors,
            yerr=[v['ci95'][1]-v['mean'] for v in vals], capsize=4)
        axes[1, col].axhline(0, color='#334155', linewidth=1)
        axes[1, col].set_xticks(range(4), LABELS, fontsize=8)
        axes[1, col].set_ylabel('D1 gap change (percentage points)')
        for ax in axes[:, col]:
            ax.set_axisbelow(True); ax.grid(axis='y', alpha=.22)
            ax.spines[['top', 'right']].set_visible(False)
        for case, score in data['scores'].items():
            delta = score['gap_change_pp']; lo, hi = delta['ci95']
            glo, ghi = score['gap']['ci95']
            score_rows.append(f"| {title} | {case} | {100*score['p1']['mean']:.3f}% | {100*score['p2']['mean']:.3f}% | {100*score['gap']['mean']:.3f}% [{100*glo:.3f}, {100*ghi:.3f}] | {delta['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    fig.suptitle('Restricting raises after the first four public decisions\nFresh unrestricted D1; paired sampling; 95% confidence intervals', fontsize=14)
    figure = ROOT/'docs/figures/showdown_claim_restriction_20261103.png'
    fig.savefig(figure, dpi=170); plt.close(fig)
    text = '''# Late-claim candidate coverage and projection screen

## Result

Simple public candidate restrictions hurt the larger frozen policies. Nearest
eight after four public decisions increases the D1 gap by **1.969 pp** on 3v5
[1.845, 2.093] and **3.423 pp** on 5v5 [3.298, 3.548]. Nearest twelve still costs
1.410/2.528 pp respectively. Adding family steps to nearest four does not rescue
the restriction. Most of the loss is P1. On 2v2 after four decisions the changes
are indistinguishable from zero, but starting after two decisions costs up to
4.989 pp. These are paired effects, not comparisons to historical baseline scores.

Later play is already common for 5v5 P1: 49.96% of sampled self-play games and
42.30% against its own D1 reach P1's third decision. P2's corresponding rates are
21.94% and 3.12%. Thus both game size and opponent/seat materially change reach.
The screen took about six minutes of diagnostic GPU work; the original 5v5
training resumed automatically and was verified advancing at update20849.

## Question and method

Test the [candidate-restriction proposal](2026-11-03_02-10-51_scaling_review_and_late_claim_restriction.md)
without retraining. Frozen policies: 2v2 O4@4250, 3v5 hybrid@31000,
5v5 hybrid@20000. Early four public decisions unchanged. Thereafter project
onto CALL plus nearest 4/8/12 legal raises, or nearest 4 plus the cheapest
legal raise in each family. Additional 2v2 check starts after two decisions.
R3 was not tested: allowing up to two new ranks admits every current claim.

65,536 sampled trajectories per attacker seat/configuration. Defender hands
are marginalized exactly with card removal. Fresh D1 always retains **all**
legal actions, queries the projected defender at hypothetical replies, and
updates its posterior using that defender. Both seats of a profile are projected;
each seat is evaluated separately against its own fresh attacker.
All variants share the original policy's deal/action random streams. Paired
change intervals are more precise than individual absolute-score intervals.
Positive gap change is worse. The gap is 1 - P1 win - P2 win, not true Nash
exploitability. The sampled trajectories and D1 planning horizon are limitations.

Coverage uses the original policy: 8,192 self-play trajectories per marginalized
seat (16,384 total), plus the 65,536 own-D1 trajectories per attacker seat.
It counts actual reached decisions, not D1 planning queries. Excluded raise mass
is reported **conditional on raising**, so frequent CALLs cannot hide it.

## Figure

![Candidate coverage and paired D1 gap changes](../../figures/showdown_claim_restriction_20261103.png)

## Whole-game projection scores

P1/P2 columns are the defender's win probabilities against its own fresh D1.
This is a paired diagnostic, not a replacement for the tracker baselines from
much larger evaluations. Absolute scores have appreciable sampling error at
65,536 games; interpret the paired changes. Full per-seat CIs are in the JSON;
per-game score arrays remain on the VM.

| Game | Projection | P1 wins | P2 wins | D1 gap [95% CI] | Gap change pp [95% CI] |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(score_rows)+'''

## Coverage after four public decisions

This is the proportion of the original policy's late **raise probability**
excluded by each candidate set, on that trajectory distribution.

| Game | Opponent context | Late decisions sampled | Probability of raising | Nearest 4 excluded | Nearest 8 excluded | Nearest 12 excluded | Family + 4 excluded |
|---|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(coverage_rows)+'''

## How often does the suffix matter on these trajectories?

P1's first suffix decision is public decision 5; P2's is public decision 6.
The first percentage is games reaching that player's first suffix decision.
The second is suffix decisions as a fraction of all that player's decisions.
Neither is a guarantee about reach under a stronger attacker or the training
traversal distribution.

| Game | Opponent context | Defender | Games reach first suffix decision | Share of decisions in suffix |
|---|---|---|---:|---:|
'''+ '\n'.join(depth_rows)+'''

## Interpretation

- Simple public nearest-raise/family lists remove strategically important
  probability. Their cost must be measured conditional on the acting hand and
  against attackers, not inferred from frequent calls or short self-play rounds.
- The projection screen tests these frozen policies under a new restriction.
  It does not prove restricted retraining cannot recover, or rule out stronger
  hand-aware candidate construction or exploration-preserving action sampling.
- A stronger attacker could reach later decisions more often. Conversely, it
  cannot force the defender to raise when its policy calls. Reach here is a
  diagnostic of these opponents, not a certificate that rare decisions are safe.
- No policy was promoted and no new training recipe was started.

## Correctness, compute, and artifacts

Two tests pass locally and on the VM: unmodified trajectory scores match the
production tensor evaluator; projected hypothetical action values match an
independent scalar D1 implementation. Tests also verify unchanged early actions,
legal normalized projections, and full attacker action support. Each loaded
policy additionally checks 32 unmodified games against production.

The screen used the 5v5 VM after safely checkpointing its existing run, under
the GPU owner lock, with automatic resumption. Other GPU queues were untouched.
No artifacts were deleted or overwritten outside this diagnostic's outputs.

Code: `scripts/analyze_showdown_claim_restriction.py`,
`scripts/run_showdown_claim_restriction_screen.py`,
`scripts/report_showdown_claim_restriction.py`.
Compact local data: `docs/data/showdown_claim_restriction_20261103/`.
VM raw scores/results: `artifacts/showdown_claim_restriction_20261103/`.
The separate [ReBeL review](2026-11-03_03-10-00_rebel_plan_review.md)
records the design corrections identified during this task.
'''
    OUT.write_text(text, encoding='utf-8')
    print(OUT)
    for row in score_rows: print(row)
    for row in coverage_rows: print(row)
    for row in depth_rows: print(row)


if __name__ == '__main__': main()
