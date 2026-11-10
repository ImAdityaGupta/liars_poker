# Late-claim candidate coverage and projection screen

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
| 2v2 | original | 49.713% | 49.221% | 1.066% [0.633, 1.499] | +0.000 [+0.000, +0.000] |
| 2v2 | nearest4_after4 | 49.721% | 49.221% | 1.058% [0.625, 1.490] | -0.008 [-0.023, +0.006] |
| 2v2 | nearest8_after4 | 49.715% | 49.221% | 1.064% [0.631, 1.496] | -0.002 [-0.014, +0.010] |
| 2v2 | nearest12_after4 | 49.717% | 49.221% | 1.061% [0.629, 1.494] | -0.005 [-0.016, +0.006] |
| 2v2 | family4_after4 | 49.721% | 49.221% | 1.058% [0.625, 1.490] | -0.008 [-0.022, +0.006] |
| 2v2 | nearest4_after2 | 44.689% | 49.256% | 6.055% [5.670, 6.440] | +4.989 [+4.749, +5.229] |
| 2v2 | nearest8_after2 | 46.515% | 49.228% | 4.257% [3.868, 4.646] | +3.191 [+2.977, +3.405] |
| 2v2 | nearest12_after2 | 47.096% | 49.219% | 3.684% [3.286, 4.083] | +2.619 [+2.414, +2.823] |
| 2v2 | family4_after2 | 44.997% | 49.234% | 5.769% [5.378, 6.159] | +4.703 [+4.476, +4.929] |
| 3v5 | original | 38.871% | 59.076% | 2.053% [1.727, 2.380] | +0.000 [+0.000, +0.000] |
| 3v5 | nearest4_after4 | 36.380% | 59.113% | 4.507% [4.203, 4.810] | +2.453 [+2.325, +2.581] |
| 3v5 | nearest8_after4 | 36.861% | 59.116% | 4.022% [3.717, 4.327] | +1.969 [+1.845, +2.093] |
| 3v5 | nearest12_after4 | 37.420% | 59.117% | 3.463% [3.155, 3.771] | +1.410 [+1.290, +1.529] |
| 3v5 | family4_after4 | 36.541% | 59.113% | 4.346% [4.041, 4.650] | +2.292 [+2.164, +2.420] |
| 5v5 | original | 44.439% | 47.793% | 7.768% [7.480, 8.056] | +0.000 [+0.000, +0.000] |
| 5v5 | nearest4_after4 | 39.902% | 47.768% | 12.330% [12.063, 12.598] | +4.562 [+4.432, +4.693] |
| 5v5 | nearest8_after4 | 41.030% | 47.779% | 11.191% [10.920, 11.462] | +3.423 [+3.298, +3.548] |
| 5v5 | nearest12_after4 | 41.928% | 47.776% | 10.297% [10.023, 10.570] | +2.528 [+2.407, +2.650] |
| 5v5 | family4_after4 | 40.057% | 47.766% | 12.178% [11.910, 12.445] | +4.409 [+4.280, +4.539] |

## Coverage after four public decisions

This is the proportion of the original policy's late **raise probability**
excluded by each candidate set, on that trajectory distribution.

| Game | Opponent context | Late decisions sampled | Probability of raising | Nearest 4 excluded | Nearest 8 excluded | Nearest 12 excluded | Family + 4 excluded |
|---|---|---:|---:|---:|---:|---:|---:|
| 2v2 | selfplay | 973 | 7.41% | 78.66% | 55.90% | 34.51% | 74.21% |
| 2v2 | own_d1 | 2,440 | 1.76% | 87.54% | 58.69% | 32.20% | 83.48% |
| 3v5 | selfplay | 9,326 | 38.72% | 77.42% | 56.01% | 38.50% | 74.54% |
| 3v5 | own_d1 | 17,035 | 34.79% | 89.49% | 75.65% | 63.54% | 87.77% |
| 5v5 | selfplay | 14,317 | 42.55% | 70.47% | 48.74% | 34.17% | 67.15% |
| 5v5 | own_d1 | 34,644 | 38.34% | 73.63% | 49.90% | 35.69% | 70.70% |

## How often does the suffix matter on these trajectories?

P1's first suffix decision is public decision 5; P2's is public decision 6.
The first percentage is games reaching that player's first suffix decision.
The second is suffix decisions as a fraction of all that player's decisions.
Neither is a guarantee about reach under a stronger attacker or the training
traversal distribution.

| Game | Opponent context | Defender | Games reach first suffix decision | Share of decisions in suffix |
|---|---|---|---:|---:|
| 2v2 | selfplay | P1 | 5.46% | 3.30% |
| 2v2 | selfplay | P2 | 0.42% | 0.33% |
| 2v2 | own_d1 | P1 | 3.72% | 2.14% |
| 2v2 | own_d1 | P2 | 0.00% | 0.00% |
| 3v5 | selfplay | P1 | 34.55% | 17.60% |
| 3v5 | selfplay | P2 | 14.73% | 9.26% |
| 3v5 | own_d1 | P1 | 20.81% | 10.40% |
| 3v5 | own_d1 | P2 | 3.95% | 3.06% |
| 5v5 | selfplay | P1 | 49.96% | 23.88% |
| 5v5 | selfplay | P2 | 21.94% | 12.88% |
| 5v5 | own_d1 | P1 | 42.30% | 20.10% |
| 5v5 | own_d1 | P2 | 3.12% | 2.51% |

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
