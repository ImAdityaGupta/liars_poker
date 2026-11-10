# 5v5 PBS: belief-weighted learning and stronger search

## Objective and status

User-authorised optimisation followed by approximately 12 hours of self-play
learning on research VM 58333403. Aim: improve balanced head-to-head performance
against the frozen 74,000-update hybrid, without training an exploiter of it.
The hybrid appears only in evaluation. The original research round 59 remains
paused and recoverable. Dashboard: [18810](http://localhost:18810).

**Launched at 05:12:57 UTC, 7 November 2026**, after the finite learning,
efficiency and policy checks below. Tmux: `pbs55_weighted_overnight`. The initial
256-trajectory-per-seat evaluation precedes further training. Twelve hours run
to approximately 17:13 UTC, followed by completion of the current round and
the final evaluation. The VM stays running afterwards.

## Changes and reasons

- Use the specialised depth-two solver from the
  [completed pilot](2026-11-07_04-01-00_5v5_two_action_solver_and_hybrid_initialisation.md).
- Keep the compact 616-input, width-512 value model and full private-hand ranges.
- Use a bounded, zero-sum-preserving value head, selected by the additional
  validation and fresh-learning gate below.
- Fit each seat's values with 90% actual posterior hand weights and 10%
  counterfactual coverage. The latter removes own action reach but preserves
  chance multiplicities and compatibility with the opponent's range.
- Select checkpoints by corresponding weighted validation RMSE. Keep ordinary
  unweighted RMSE as a diagnostic. Earlier fits used unweighted validation and
  all six timing-screen fits reverted to step zero; weighting is a hypothesis
  for better learning, not an established explanation of those rejections.
- Start local searches from zero regrets. No hybrid strategy, games, response
  values or labels enter training.
- Increase depth-two target searches to 1,024 updates, with 2,048 at the opening
  and a quarter of public buckets. Rotate those buckets between rounds. After
  three training hours increase the stronger solves to 4,096, keeping ordinary
  solves at 1,024, and increase deeper teachers from 512 to 1,024 updates.
- Refine a bounded selection of self-play PBSs using all-action depth-three
  early/midgame searches, depth-four later searches, and terminal solves when at most
  seven raises remain. These roots are chosen from self-play, independently of
  the frozen hybrid. Refined labels replace the ordinary label for that PBS
  and receive modest additional replay weight.
- Retain up to eight rounds of replay and persistent Adam, with model and
  optimiser state restored together when choosing a fitting checkpoint.

## Efficiency and correctness

The opening originally retained every CFR iterate even though collection only
uses sampled iterates. The new path draws the desired iterations with
`P(t) = 2t / (T(T+1))`, retains their distinct policies, and uses the inverse
mapping to preserve multiplicity. All CFR updates/value accumulation still run.
Tests compare the selected policies and targets with the full trace exactly.

Collection batches shrink to the next power of two when a public bucket is
small, capped at 16 early, 32 middle and 64 late. This avoids doing neural work
for dozens of padded copies of a single root. Floating-point target trajectories
may differ with numerical batch. Evaluation uses fixed batches of eight to
keep its policy independent of query grouping. Forced final CALL skips CFR.

Correctness checks cover posterior/floor weights, chance/blocker accounting,
actor symmetry, scaling invariance, selected-iterate retention, and deeper
shared-payoff backups against generic backups. All legal actions are retained.

## Finite learning pilot

1. Collect 256 self-play trajectories with the new 1,024/2,048 search schedule.
2. Refine up to six roots using bounded deeper searches.
3. Compare belief-weighted Huber at learning rates 1e-4 and 3e-5, and weighted
   MSE at 1e-4, for 2,500 fitting updates on identical data and minibatch seeds.
4. Choose by held-out weighted error, without looking at hybrid scores.
5. Collect again with the selected network, refit, and verify another accepted
   learning update. Preserve the selected model, Adam state, and replay.

The model starts from `artifacts/pbs55_speed_20261107/compact616.pt`, trained on
earlier self-play targets. The frozen hybrid does not initialise this model.

## Pilot findings

The initial two learning cycles completed at **04:55:24 UTC**. All three fitting
candidates accepted a new checkpoint; low-rate weighted Huber was selected
using held-out targets alone.

| Fit | Initial weighted RMSE | Selected weighted RMSE | Improvement | Selected updates |
|---|---:|---:|---:|---:|
| Huber, LR 1e-4 | 0.247061 | 0.243398 | 1.48% | 250 |
| MSE, LR 1e-4 | 0.247061 | 0.244615 | 0.99% | 250 |
| Huber, LR 3e-5 | 0.247061 | **0.240586** | **2.62%** | 250 |
| Selected recipe on next fresh collection | 0.255034 | **0.248546** | **2.54%** | 250 |

The last row uses different targets, so compare its before/after pair rather
than comparing its absolute loss with the preceding rows. Fresh-data error in
that second fit fell from 0.254783 to 0.235343. Unweighted error increased; the
new objective allocates approximation capacity differently. These are learning
checks against bootstrap labels, not proof of stronger play.

The 2,500/3,000-step fits selected early checkpoints. The overnight fitter will
therefore check every 100 updates and stop after 800 updates without improvement
once at least 1,000 steps have run. It still restores the best model and matching
Adam state, and retains the larger maximum when fitting continues improving.

Six deeper refinements took about 12.7 seconds per collection at 256 updates.
At latest claim 28, depth-three labels differed from depth-two labels by around
0.27–0.31 weighted RMS on two roots. This establishes that depth changes the
training targets materially; it does not establish which approximate labels
are closer to equilibrium. One/two-raise terminal roots are now excluded from
refinement because ordinary depth two already covers their entire game.

The first 128-trajectory/seat sanity check of the selected network, using
1,024 search updates and fixed batches 16/32/64, took 165.6 seconds:

- P1: **48.290% [46.345, 50.235]**.
- P2: **46.122% [44.431, 47.813]**.

This small fixed-opponent screen detects gross problems and does not establish
an improvement. The overnight evaluation uses fixed batch eight, which the
earlier real-group sweep favoured; its own initial evaluation supplies the
corresponding reference point.

## Overnight schedule

- Approximately 12 hours, finish a complete round and a final evaluation, save
  everything required to resume, and leave the VM running.
- Adapt collection episodes toward about eight minutes per collection; keep
  the per-round change bounded and memory bounded.
- Up to 32 deeper teacher roots, around 20% of collection time, with a
  150-second cap checked between roots. Later, or on repeated rejected fitting,
  allow 30% and a 210-second cap. A started teacher completes.
- Up to 3,000 fitting updates, batch 1,024; validate every 100, and stop after
  800 updates without improvement once at least 1,000 have run. On repeated rejected fits, lower the
  learning rate and allow 4,000 fitting steps and more teacher candidates.
- Quick checks: 256 public trajectories per seat every 45 training minutes.
- Larger checks: 1,024 per seat every three training hours, plus a small
  separate 2,048-CFR-update search comparison.
- Final check: 2,048 trajectories per seat. Evaluation always uses independent
  streams, exact hand integration and independently frozen control coefficients.
- Primary learning curve uses a fixed 1,024-update evaluation policy. All
  intervals describe trajectory sampling, not exploitability or value error.
- Evaluation is budgeted against accumulated training time, aiming around
  10–20% overall. Checkpoints and raw evaluation pools allow recovery.

Cheap checks detect gross regressions; their intervals will not establish small
improvements. Evaluation scores are not used to train a best responder.

## Final optimisation and model checks

### Occupancy and opening storage

With the same seed, initial network, 256 trajectories and 1,024/2,048 update
schedule, the adaptive collection path took **103.48s versus 202.62s** for the
padded path: **1.958x faster**, with 331 targets in each case. Equal counts do not
imply identical floating-point trajectories. The test also retained only the
sampled opening iterates and bypassed forced-CALL solves.

### More updates on the frozen network

At 128 trajectories per seat, increasing evaluation from 1,024 to 2,048 updates
changed P1 from 48.290% to **48.527% [46.736, 50.319]**, and P2 from 46.122% to
**45.775% [44.137, 47.413]**. Runtime rose from 165.6s to 309.6s. This does not
establish a benefit from doubling all frozen-network solves. Therefore ordinary
overnight searches stay at 1,024; extra compute goes to rotating 2,048/4,096-update
searches and deeper teachers, while the main evaluation budget remains fixed.

### Early deeper teachers

All-action depth-three searches at 512 updates took:

| Latest claim (zero-based) | Public nodes | Seconds | Weighted change from ordinary target |
|---:|---:|---:|---:|
| 8 | 36,051 | 9.85 | 0.277 |
| 18 | 20,876 | 7.91 | 0.147 |

Peak allocated memory in this two-root check was 1.08 GiB. This justified
including early PBSs in the teacher allocation, not only middle/late positions.
The weighted changes are differences between approximate labels, not errors
against ground truth.

### Bounded values and continued learning

The unbounded network predicted values outside [-1,1] on about **3.4–3.7% of
posterior hand probability mass**, averaged over sampled PBSs. Saved targets
exceeded those bounds on about 0.17–0.23% of that mass. Neither number is a
whole-game frequency.

The new head first performs the usual zero-sum centering, clips each conditional
value to [-1,1], computes the remaining common expectation offset `c`, and returns
`(clipped_value - c) / (1 + abs(c))`. This keeps both heads within payoff bounds
and restores their zero-sum expectation. It leaves already feasible centered
outputs unchanged up to rounding. This is a cheap feasibility transform, not
a claim of the nearest weighted projection or an equilibrium guarantee.

On the existing replay, bounded outputs reduced weighted error from 0.248546
to 0.244425 before fitting, then to **0.243586** after the selected fit. A fresh
256-trajectory collection took **114.87s** and yielded 344 targets. Eight deeper
refinements took 36.47s. Its subsequent fit improved weighted held-out error
from **0.260315 to 0.247139 (5.06%)**, selecting step 300. The larger absolute
starting error reflects new targets and ranges; this is not a common test set.

This passed the continued-learning gate, so the overnight run uses
`BoundedCompactValue`, weighted Huber, LR **3e-5**, and persistent Adam. Starting
state: `artifacts/pbs55_learning_20261107/bounded_resume.pt`. No hybrid scores
were used to select this value model.

**22 local/remote correctness tests passed** before launch. They include the
whole-game equality of sampled-opening-trace versus full-trace evaluation on
the small test game, exact forced-CALL values, boundedness/zero-sum checks, and
agreement between training forward values and search counterfactual values.

## Initial overnight baseline

The actual overnight deployment policy (bounded model, fixed batch eight,
1,024 CFR updates) completed its first 256-trajectory-per-seat evaluation at
**05:16:10 UTC**, taking 185.9 seconds:

| P1 win | P2 win | Balanced win |
|---:|---:|---:|
| 48.678% [47.266, 50.090] | 44.651% [43.329, 45.973] | 46.664% [45.697, 47.632] |

This is the starting point for the overnight learning curve. It does not yet
beat the hybrid. The gate and initial evaluations have different seeds and, in
some cases, different models/batches, so their differences should not be treated
as a clean paired estimate. Subsequent main-curve evaluations retain this
deployment budget while the value network learns.

## First full training round verified

Round 1 completed and saved at approximately **05:20 UTC**; round 2 then
started automatically. GPU utilisation was 100%, with **95 GiB free** on disk.

| Component | Result | Time |
|---|---|---:|
| Self-play collection | 512 trajectories, 690 PBS targets | 208.9s |
| Deeper teachers | Nine selected roots; depth 3, 4 or terminal | 46.1s |
| Fitting | 3,000 attempted updates; selected update 2,400 | 24.1s |
| Total training | Accepted model update | **279.1s** |

Held-out belief-weighted RMSE fell **0.276053 → 0.254405 (7.84%)**. On fresh
held-out rows it fell 0.311221 → 0.266547. Unweighted RMSE slightly increased,
0.342600 → 0.344111, so this is evidence of learning the chosen weighted
objective, not yet evidence of improved playing strength. Predictions remained
within the payoff bounds. The scheduled matches will assess playing strength.

Verified saved artifacts: `checkpoint.pt` (39 MiB, including optimizer/replay),
`round0001.pt` (21 MiB), and `targets0001.pt` (2.7 MiB).

## Interim review — 7 November, 11:40 UTC

33 rounds completed; round 34 collecting/refining targets. Approximately 6.3
hours elapsed, including 5.68 training hours and 0.62 evaluation hours. Evaluation
has used about 9.8% of measured training-plus-evaluation time. No run settings
changed during this review.

### Playing strength

All entries below use the same 1,024-update deployment search, against frozen
hybrid74k. Percentages are research-policy wins in the stated seat. Intervals
are 95% sampling intervals, not exploitability bounds.

| Round | Trajectories/seat | P1 win | P2 win | Balanced win [95% CI] |
|---:|---:|---:|---:|---:|
| 0 | 256 | 48.678% | 44.651% | 46.664% [45.697, 47.632] |
| 6 | 256 | 49.911% | 43.780% | 46.845% [45.847, 47.844] |
| 11 | 256 | 49.438% | 43.544% | 46.491% [45.390, 47.592] |
| 16 | 256 | 50.918% | 42.489% | 46.703% [45.642, 47.765] |
| 21 | 1,024 | 50.861% | 43.463% | 47.162% [46.668, 47.656] |
| 26 | 256 | 50.510% | 39.754% | 45.132% [43.981, 46.283] |
| 31 | 256 | 51.622% | 44.850% | 48.236% [47.350, 49.121] |

Latest per-seat intervals: P1 [50.395,52.849], P2 [43.572,46.127]. The clearer
progress is in P1; P2 remains unstable and is near its starting score in the
latest check. Balanced performance still trails the hybrid. Many snapshots
were inspected, so selecting the best observed point requires confirmation.

At round 21, the separate 2,048-update check gave P1 50.226%, P2 45.571%, and
balanced **47.899% [46.960,48.838]** on 256 trajectories/seat. Its P2 improvement
is encouraging, but this small comparison does not establish an overall gain
from doubling search everywhere.

### Learning and remaining error

All 33 rounds selected an updated network. Mean within-round reduction in
weighted validation RMSE was 4.46%. Collection produced 51,263 PBS rows, of
which 613 received deeper teacher labels. These are PBS vectors with values
for both players' hands, not 51,263 scalar outcomes.

Round 33 weighted validation RMSE decreased 0.200904 to **0.193312**; fresh-row
error decreased 0.184886 to **0.166935**. Breakdown after fitting:

| Latest-claim bucket (zero-based) | Weighted RMSE |
|---|---:|
| Early, <23 | 0.104336 |
| Middle, 23–45 | 0.211191 |
| Late, >=46 | 0.317880 |
| All | 0.193312 |

Unweighted diagnostic RMSE is 0.305831. It also uses a different PBS-row
aggregation, so the difference is not a pure hand-weighting ablation. These
errors compare against approximate search-generated labels, not oracle values.
The payoff scale is [-1,1]; 0.193 RMSE corresponds to about 9.7 percentage points
on the linearly transformed win-probability scale. The labels and replay mix
change between rounds, so falling absolute loss is not a fixed-test-set result.

Sources of nonmonotonic play include sampling uncertainty, changing self-play
ranges and bootstrap labels, eight-round replay turnover, and finite search
exploiting value-approximation errors. The target-search schedule strengthened
at round 20. Local CFR regrets restart on each solve; cross-round memory is in
the network/replay/Adam state, not one persistent full-game CFR average. A better
weighted validation fit therefore does not guarantee a stronger whole policy.
The large P2 dip and rebound should not be dismissed as sampling noise alone.

Training time so far: collection 15,819s; deeper teachers 3,998s; fitting 623s.
Fitting is about 3% of training time. Stronger target quality, relevant coverage
and decision-sensitive validation remain plausible priorities; simply extending
fits is not yet supported because many select earlier validation checkpoints.

Evidence snapshot: `artifacts/pbs55_weighted_dashboard_latest.json`.

## Credit interruption and results — 7 November, 15:19 UTC

The worker stopped during round 46 at 14:12 UTC. The rolling checkpoint retained
45 completed rounds, 66,045 targets and all 45 accepted fitting updates. After
the user's top-up, the existing research VM was running but had no Python worker.
The same runner and dashboard were restarted at 15:16 UTC; round 46 is recollected
from its deterministic seed. Approximately 3.2 hours of the original runtime
budget remained at restart, followed by the final evaluation. No recipe changed.

Additional completed evaluations:

| Round | Search updates | Trajectories/seat | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 36 | 1,024 | 256 | 51.067% [49.493,52.641] | 44.557% [43.288,45.827] | 47.812% [46.801,48.823] |
| 41 | 1,024 | 1,024 | 51.159% [50.562,51.756] | 39.346% [38.387,40.305] | 45.253% [44.688,45.817] |
| 41 | 2,048 | 256 | 51.034% [49.778,52.290] | 44.113% [42.620,45.607] | 47.573% [46.598,48.549] |

P1 holds its improvement, but P2's regression appears again in a larger
evaluation. Doubling search at the same network substantially improves its
measured P2 performance; this suggests finite-search sensitivity is material,
without establishing that search convergence alone explains the weakness.
Both deployment budgets still trail the hybrid in balanced performance.
Round45 fitting reduced weighted validation RMSE0.201885 to0.194816; fitting
progress is not translating into reliable whole-policy improvement.

The original hybrid5v5 VM also became reachable and its existing training was
resumed from checkpoint81,517, with updates verified advancing. The research
reference remains frozen at74k so evaluation comparisons are preserved.
Evidence: `artifacts/pbs55_weighted_results_after_credit_20261107.json` and
`artifacts/pbs55_hybrid_credit_recovery_20261107.json`.

## Artifacts and implementation

On 7 November at 16:05 UTC, requested a safe pause for the
[round49 search-budget comparison](2026-11-07_16-09-00_5v5_round49_search_budget_comparison.md).
Round49 was already saved; round50 completes and saves too. The new comparison
freezes round49 throughout and tests 1,024 / 2,048 / 4,096 CFR+ updates with
common random streams. Research training stays paused pending discussion.

- Pilot: `artifacts/pbs55_learning_20261107`.
- Overnight: `artifacts/pbs55_weighted_overnight_20261107`.
- `scripts/pbs55_weighted_learning.py`: losses and fitting selection.
- `scripts/pbs55_bounded_value.py`: bounded value head.
- `scripts/pbs55_mixed_collection.py`: collection and deeper targets.
- `scripts/run_pbs55_weighted_overnight.py`: resumable runner.
- `scripts/monitor_pbs55_weighted.py`: dashboard.
- `tests/test_pbs55_weighted_learning.py`: correctness checks.
- Local verified preparation-results archive:
  `artifacts/pbs55_learning_preparation_results_20261107.tgz` (about 24 KiB),
  SHA-256 `3be748be4e83fb3c3007b7a5d5e33423dede524e5865e111760c637dd1a9bfa5`.
- Verified deployed-code archive: `artifacts/pbs55_overnight_launch_20261107.tgz`,
  SHA-256 `043812457a06616f5b83ffc51bc7b04b2fe5357100e3f64ee8617393dc02cdff`.

No old artifacts are deleted. Disk guard is 10 GiB. Rolling resumable state,
per-round model snapshots, targets, logs and completed evaluation pools remain.
