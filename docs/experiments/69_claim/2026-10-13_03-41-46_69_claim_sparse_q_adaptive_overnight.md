# 69-claim sparse-Q overnight run

## Purpose

Test whether the 30-claim cumulative neural CFR+ recipe can train the 69-claim
game when own-action expansion is restricted. There is no best-response evaluation
in this run, so training losses are not evidence of improving exploitability.
Every saved policy can be evaluated later.

## Recipe

- Game: six ranks, four suits, four cards per hand, RankHigh through Quads,
  suit symmetry; 69 legal claims.
- Neural CFR+: cumulative aggregate-then-clip regret targets, 2048×2048 regret
  networks, 1024×1024 online strategy networks, 24/6 fitting steps, batch 4096
  for regret, CPU-backed strategy replay with skip-ahead sampling.
- Own claims: full first decision, two second, two thereafter. At sampled
  decisions, include the highest-regret claim and sample remaining claims
  uniformly without replacement. Always evaluate CALL. Unselected claims use
  the learned action-value baseline and inverse-inclusion correction.
- Label correction, 14 October: the saved schedule is `[4, 2]`, but the full
  first-decision override consumes index zero. The effective schedule is
  **full/2/2/...**, not the previously reported full/4/2. The archived manifest
  and the current GPU indexing establish this reconstruction; the former VM
  is gone. Results and original artifact paths are unchanged.
- Opponent: one sampled reply with recursive Q correction when Q is ready.
  Q256 first fits after 30 measured training seconds, then for 200 Adam steps
  every five measured training minutes, from selected-edge returns. Before Q
  passes its validation gate, the baseline is
  zero; early high-variance updates are a limitation of the run.
- Two per-player regret learning rates start at 1e-3 and adapt from visited-set
  fit movement/error, clamped to [1e-5, 1e-3]. The controller is checkpointed.
- Nominal roots ramp from 1024 to 4096 over 20,000 iterations, split roughly
  0.6K/2.4K between seats. A record-per-root safety cap prevents an iteration
  from intentionally overflowing its 8M-row regret buffers. Each strategy
  reservoir also holds 8M rows per player.
- Save neural current and online-average policies and an O4-refit average every
  30 measured training minutes. Save one atomic rolling full checkpoint hourly
  and on graceful pause. The launch wrapper limits actual wall time to 12 hours.
  No dense policy compilation or BR evaluation runs here.

## Operational checks

The 5090 production-sized one-iteration pilot at nominal K=1024 took 2.70 s,
used 11.41 GiB peak allocated GPU memory, generated 216,905/197,914 regret
records by seat, and wrote a 609 MiB resumable checkpoint. Its first iteration
had a maximum inverse-inclusion weight of 13.1 million and an ESS fraction of
7.0e-5, a serious early-variance warning. Watch regret losses, fit metrics,
Q readiness, maximum weight, and snapshot/checkpoint completion; do not infer
policy quality from a finite loss. The small smoke run also completed O4 policy
serialization and successfully resumed from a checkpoint.

## Results

The run started on Vast instance `55662226` (RTX 5090, $0.591/hour, 200 GB
disk) at 02:43 UTC on 13 October 2026. It reached iteration 36,515 and 422.9
measured training minutes before the instance stopped, rather than completing
the intended 12-hour wall-clock window. All 14 half-hour O4 average snapshots
through 420 minutes are saved, along with current and online-average neural
policies. There was **no BR evaluation**, so exploitability cannot be inferred
from this run. Fixed-opponent matches are reported below.

![69-claim learning rates, regret-weight ESS, and Q validation](../../figures/experiment_cfr69_sparse_q_diagnostics_recovered.png)

| Diagnostic | Observed |
| --- | --- |
| Regret LR | Both players started at `1e-3`; player 1 hit the `1e-5` floor at 2.00 measured minutes, player 2 at 2.20. Both remained near the floor thereafter. |
| Sparse regret-weight ESS fraction | Median 0.00425 at 15-60 minutes; 0.00049 at 240-420 minutes. This is a concentration warning, not an exploitability measurement. |
| Sampled own-claim edges | About 29.0 billion across the run, versus 160.7 billion full edges at visited nodes (18.0%). |
| Q256 | All 85 scheduled fits passed the validation gate. Last held-out selected-edge return MSE was 0.0132, versus 0.857 for a zero baseline. |

The adaptive LR controller chose its minimum almost immediately. It updates
*every iteration*: if post-fit error exceeds pre-fit error (`e > n`), it cuts
LR by 10%, even for a small difference; otherwise, low movement can raise LR
by only 5%. More than about 32% cuts is enough for downward drift even if
every other update raises LR. During the first half-minute, `e > n` occurred
in 81.5% of player 1 and 66.7% of player 2 updates. The rapid descent is a
consequence of this controller reacting to the sparse run's fit metrics, not
an intentional time schedule. These logs cannot distinguish noisy targets,
insufficient fitting, and overshoot as reasons for `e > n`; nor do they test
whether holding a higher LR would improve the policy.
The inverse-inclusion weights also became more concentrated late in training.
For example, the median per-iteration maximum weight rose from about 4,030
at 15-60 minutes to 119,560 at 240-420 minutes. This makes the learned
regret updates vulnerable to a small number of very large corrections. Q's
held-out MSE shows it learned the observed action-return labels; it does not
show that unexpanded actions are calibrated.

## Fixed-opponent head-to-head

We played the saved neural averages against the June 69-claim `0240m` policy
(`artifacts/cfr_plus_69_claim_overnight/r6_s4_h4_hp2ptfhq_ss___20260626-025517/policy_snapshots/0240m`).
The local head-to-head script enumerates all 14,160 legal starting-hand pairs,
swaps seats, averages terminal calls over opponent hands, and repeats with
independent action randomness. The intervals below quantify match sampling
uncertainty, not exploitability. A 50% score means equal performance against
*this particular opponent*.

| New policy | New win rate vs June `0240m` | 95% interval |
| --- | ---: | ---: |
| O4 `0030m` | 0.41567 | [0.41353, 0.41781] |
| O4 `0120m` | 0.45406 | [0.45173, 0.45639] |
| O4 `0240m` | 0.45817 | [0.45643, 0.45991] |
| O4 `0420m` | 0.45907 | [0.45784, 0.46031] |
| Online average `0420m` | 0.45564 | [0.45358, 0.45770] |

The O4 average gained quickly against this reference, then barely changed
between 240 and 420 minutes. At 420 minutes it still lost with either seat
(0.45383 as first player, 0.46432 as second). An independent 10,000-game
ordinary simulator check gave a 0.455 combined win rate. This is evidence of
limited progress against the June policy, **not** a BR result or proof that
the sparse policy's exploitability rose. The 69-claim selector was *uniform*
apart from the guaranteed highest-regret claim; it did not use the learned
risk-guidance network from the separate 30-claim selector experiment.

Recovered logs and neural policy snapshots are in
`artifacts/cfr_plus_69_sparse_adaptive/20261013-024345/`. The rolling
resumable checkpoint remains only on the stopped VM. The next useful test is
a BR evaluation of saved policies and a controlled LR/sparse-budget ablation;
fixed-opponent wins alone cannot choose the most robust snapshot.
