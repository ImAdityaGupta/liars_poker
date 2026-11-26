# Stronger-target runs: timing, latest hybrid reference and storage

## Status and purpose

Finite benchmarks **complete** on the two retained RTX 5090s. Following user
approval, the specified cleanup is complete and **both new cold learners are
running indefinitely**, launched around 03:43 UTC on 12 November. The previous
learners remain paused at A58 and B53. Twelve hours is a review horizon, not a
stopping condition.

This follows the [frozen target-budget diagnostic](2026-11-12_01-58-32_5v5_frozen_target_budget_diagnostic.md).
That test established substantial early action/target changes with more local
updates, not that the proposed training recipe improves whole-game strength.

## Proposed common recipe

- Cold network, Adam state and replay; retain the 2,664-input CALL-residual
  representation, fixed P1/P2 heads, modified CFR-AVG and refresh interval four.
- Shared full four-ply opening: 4,096 updates per collection/evaluation.
- Later local roots: 4,096 updates with latest zero-based claim index below 23;
  2,048 at indices 23–47; 512 from 48 onward. These are compute allocation
  boundaries, not additional state abstraction.
- A: broad adaptive depth, as in the previous A run. B: complete two-ply search
  plus selected two-ply extensions, guided by **hybrid152k**. All legal actions
  remain available.
- Replay capacity 300,000 rows, including 75,000 recent rows; internal-query
  labelling time budget up to 50% of collection time, old-label refresh up to
  10%, and capture at 16 sampled neural-refresh points per local solve.
- Persistent Adam and validation-selected fitting. Do not reuse the old
  15-minute total-collection controller: the stronger shared opening alone
  exceeds that budget, so it would unnecessarily shrink trajectory counts.
- Evaluate both against **hybrid152k**, with sampled linear iterates, matching
  average-belief handoff, and fixed-coefficient rollout controls. Historical
  scores against hybrid74k are a different comparison.

## Latest hybrid reference

Published policy is **152,000 updates**, not the 152,517-update resumable state.

- A: `artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00152000i/average_policy`.
- B: `artifacts/reference_hybrid152k/average_policy` (VM-to-VM copy).
- Approximately 696 MiB including compressed tabular prefix components.
- Each benchmark checks both policy roles, finite probabilities and normalized
  rows, and records per-file SHA256 hashes in its manifest. All seven policy
  file hashes match between A and B.
- A verified laptop archive already contains the final policy, resumable state
  and logs: `artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst`
  (2.760 GiB, SHA256
  `9dba8baa57834e2444c10537d95ee9d8498dac76d8351eb7cd5572bcc27e6357`).

GPU B's direct IP changed during setup to `179.255.127.236:41237`; its Vast
proxy `ssh3.vast.ai:29368` remains usable. The connection delay was not a GPU
failure or a failed reference copy.

## Measurement method and validation

`scripts/probe_pbs_strong_round.py` uses actual saved beliefs and trained
networks, rather than assuming the unusually CALL-heavy cold first round is
representative. B uses genuine saved public histories for its proposal.

1. Warm a full four-ply opening, time 64 updates, project its 4,096-update cost.
2. Sweep batches at representative early, middle and late roots, with 64/128
   updates and peak-memory measurements. Repeated saved rows in a large batch
   are throughput probes, not additional independent training data.
3. At the fastest tested batch, measure the old and proposed **full** update
   counts. This checks the projection beyond a short kernel benchmark.
4. Exercise collection, internal-query labelling and both-seat matches against
   hybrid152k end to end at a capped 64 updates. These are correctness/timing
   smokes; their win rates are not strength results for the proposed agent.
5. Apply measured budget ratios to the last five actual collection workloads,
   showing 4,096- and 8,192-trajectory alternatives. Add the query/refresh budget
   allowances and one minute for fitting, based on the existing recipe.

`StrongSchedule` explicitly applies the intended budget to both the specialised
two-ply path and deeper forests. Two unit tests cover the previous deep-update
cap and the specialised path. The finite driver does not start a learner.

### A: completed measurements

| Component | Measurement |
|---|---:|
| Four-ply opening, 64 updates | 30.32 s |
| Projected opening, 4,096 updates | 32.34 min |
| Early batch 8, 1,024 → 4,096 updates | 3.56 → 13.89 s (3.90×) |
| Middle batch 32, 1,024 → 2,048 | 4.19 → 8.21 s (1.96×) |
| Late index 54, batch 512, 512 updates | 47.91 s |
| Latest index 62, batch 512, 512 updates | 4.87 s |

Early batches 8 and 16 have essentially equal throughput; 32 is slower.
Middle batch 32 is about 13% faster per row than 16. At index 54, batches
128–512 are essentially tied, so a larger batch is not a large speedup.
At index 62, 512 provides materially better throughput than 128.

| A trajectories per round | Collection projection | With full query/refresh allowances and fitting |
|---|---:|---:|
| 4,096 | 42–44 min | 68–71 min |
| 8,192 | 52–54 min | 84–87 min |

These are **workload projections, not measured cold full rounds or statistical
confidence intervals**. Policy changes alter visitation; labels may hit their
row cap before using their time budget. Repeating more trajectories also changes
batch occupancy. Fitting was not separately retuned in this timing exercise.

A's reduced-budget smoke completed 512 collection episodes in 69.73 s and
32 evaluation trajectories per seat in 42.48 s, including a 35.05 s opening.
It generated 512 query labels in 3.71 s; the easy sampled query distribution
should not be treated as the cost of arbitrary early queries. No impossible
joint beliefs were reported. There were 21 logged fallback events, as exposed
by the existing collection instrumentation; this smoke does not establish that
belief-handling fallback frequency will be zero in the stronger learner.

### B: completed measurements

B finished at 03:10:56 UTC with the hybrid152k proposal and evaluation opponent.

| Component | Measurement |
|---|---:|
| Four-ply opening, 64 updates | 29.70 s |
| Projected opening, 4,096 updates | 31.68 min |
| Early batch 64, 512 → 4,096 updates | 57.82 → 446.64 s (7.72×) |
| Middle batch 256, 512 → 2,048 | 65.81 → 255.79 s (3.89×) |
| Late index 54, batch 512, 512 updates | 39.85 s |
| Latest index 62, batch 512, 512 updates | 5.39 s |

Early batch 64 improves throughput about 16% over 32. Batch 128 exhausted GPU
memory; the finite benchmark caught that failure, released its allocations and
completed the remaining tests. Do not choose 128 for this early forest.
Middle batch 256 improves throughput about 19% over 64; late 512 works.
The existing node-count-based batching rule already chooses 64 near index 10
and 256 near index 35, so this confirms useful operating points rather than
revealing a large unused batching speedup.

| B trajectories per round | Collection projection | With full query/refresh allowances and fitting |
|---|---:|---:|
| 4,096 | 98–99 min | 158–160 min |
| 8,192 | 165–166 min | 265–266 min |

The extra selected branches make B genuinely more expensive than A's two-ply
search at early non-opening roots. At the early probe, proposal inference took
0.18 s and forest preparation 1.09 s, against 446.64 s for the full solve.
Repeated CFR/value computation dominates, not asking hybrid152k for guidance.

B's reduced-budget pipeline completed 512 collection episodes in 157.94 s and
32 evaluation trajectories per seat in 58.79 s, including a 34.13 s opening.
It labelled 127 query positions in 76.10 s despite a nominal 30 s cap: the
time budget is checked between batches, so the final full-budget batch can
overshoot. Production budgeting must allow one such batch, or size the final
batch using measured time per root. There were 18 fallback events and one
rejected impossible joint belief. The sampler explicitly rejects impossible
joint support after exploratory paths; it did not pass that position to the
network as a valid posterior. These are not zero-fallback parity claims.

### Timing conclusions and evaluation allowance

Suggested starting allocation: **A 8,192 trajectories, B 4,096**, rather than
spending over four hours on each B round immediately. More trajectories on A
amortise its shared opening; B already spends most collection time after it.

These estimates include upper time allowances for query/replay relabelling,
not a guarantee those allowances will be fully used. A reasonable planning
number is about **1.5 hours per A round and 2.5–3 hours per B round**, excluding
evaluation. First cold rounds and changed visitation can differ substantially.

Evaluation is not free with these budgets: it needs another shared opening
(about 32 minutes). The reduced-budget test validates the new opponent and
scoring path, not a production-duration match. On B, scaling each measured
post-opening 64-update group by its intended update count gives about 15
minutes for those same 32 trajectories per seat; naively quadrupling this
gives another 60 minutes at 128/seat. That is only a planning estimate: it
multiplies fixed setup costs too, and ignores improved batch occupancy and
changed play. Do not promise sub-hour 128/seat B evaluations from this smoke.

Keep the first fitted-policy evaluation, then use measured evaluation time to
maintain approximately 10–20% evaluation share. That likely means evaluating
every few rounds rather than every round. The number of rounds within twelve
hours will consequently be small, especially on B; neither learner should have
a twelve-hour deadline. A future launch must update all opponent labels from
74k to 152k and retain a bounded replay/checkpoint scheme.

## Storage review and approved cleanup

At inspection, A has **8.15 GiB free of 120 GiB**; B has approximately
**76 GiB free of 150 GiB** after receiving hybrid152k.

A's older `showdown_rank6_hybrid34_20261029` experiments occupy approximately
100 GiB, overwhelmingly saved intermediate tabular policy exports. The current
PBS learner is not responsible for most of that usage.

The following candidate thinning keeps the first, latest two and best saved
D1 policy for every game, plus 74k and 152k 5v5 references. **All resumable
checkpoints, logs, evaluations and other experiment files remain.** Counts
account for hard links; the precise candidate directory names are recorded in
`artifacts/pbs_strong_timing_20261112/A/storage_audit.json` on the laptop.

| Intermediate snapshot group | Recoverable GiB | Retained update numbers |
|---|---:|---|
| 3v4 hybrid | 18.95 | 500, 22,000, 22,500 |
| 4v3 hybrid | 14.68 | 500, 33,500, 34,000 |
| 5v3 hybrid | 5.01 | 500, 30,500, 31,000 |
| 3v5 hybrid | 13.80 | 500, 30,500, 31,000 |
| 5v5 hybrid | 24.61 | 500, 74,000, 146,000, 150,000, 152,000 |
| **Snapshot total** | **77.04** | |
| Duplicate verified `archive_receipts/hybrid152k_20261110.tar.zst` on A | **2.76** | Laptop copy already verified |
| **Recommended total candidates** | **79.80** | |

This would raise A's free space to approximately **88 GiB**. Removing
intermediate snapshots loses the ability to replay those exact intermediate
policies; their historical scores and training logs remain. The 146k snapshot
is retained because it has the smallest saved D1 estimate, even though 152k is
the latest and is the requested reference. No claim that their tiny score
difference is statistically meaningful.

**Executed after explicit user approval:** 79.803 GiB reclaimed; measured free
space increased from 8.148 to **87.952 GiB**. The duplicate archive's SHA256 was
rechecked before removal. Every audited retained file/checkpoint was checked
afterward for existence and unchanged size; both reference-policy smoke loads
also passed. No files outside the listed snapshot directories and single
duplicate archive were removed. Receipt:
`artifacts/pbs_strong_timing_20261112/approved_cleanup.json` on A.

B needs no immediate cleanup. Its old hybrid/meta/PBS artifacts can remain
while the new bounded learner runs; there is no reason to delete them merely
to make both disks equally empty.

### New-run storage budget

A 300k-row replay with four 246-element float32 vectors per row uses about
1.10 GiB for those tensors, plus small metadata. Allow a second checkpoint
copy during atomic replacement, optimizer/network state, compact model slots
and evaluation records: reserve approximately **4–5 GiB per new learner**.
This is an estimate, to be verified from the first full checkpoint. Retain a
bounded number of model slots rather than full replay snapshots every round;
scores and small logs can continue accumulating indefinitely.

## Artifacts

- Local A report bundle: `artifacts/pbs_strong_timing_20261112/A_results.tar.gz`;
  SHA256 `fd32a146f36500c125535b0c6c1777d57c803fda34f2bd1f321ae1e3aa7b34a1`.
- Local B report bundle: `artifacts/pbs_strong_timing_20261112/B_results.tar.gz`;
  SHA256 `d63d6e013e3dac1b00240d2df494266d81855d3dd61bac9f0f95e46f220b3bc3`.
- VM outputs on each GPU: `artifacts/pbs_strong_timing_20261112`.
- Scripts: `probe_pbs_strong_round.py`, `pbs_strong_search.py`,
  `summarize_pbs_strong_timing.py`, `audit_pbs_strong_storage.py`.

Both timing bundles are downloaded and SHA256-verified.

## Indefinite launch: 12 November, approximately 03:43 UTC

| | A | B |
|---|---|---|
| Output directory under `artifacts/` | `pbs_strong_A_20261112` | `pbs_strong_B_20261112` |
| tmux worker session | `pbs_strong_A` | `pbs_strong_B` |
| Dashboard | [localhost18805](http://localhost:18805) | [localhost18810](http://localhost:18810) |
| Fixed trajectories per round | 8,192 | 4,096 |
| Search | Broad adaptive depth | Selective deeper forests |
| Reference | hybrid152k, evaluation only | hybrid152k, proposal and evaluation |
| Replay capacity / recent rows | 300,000 / 75,000 | 300,000 / 75,000 |
| Initial confirmed opening progress | 64/4,096 in 30.87 s | 64/4,096 in 29.68 s |
| GPU utilisation at that check | 100% | 100% |

Both start from fresh weights, optimizer and replay; smoke states are kept in
separate directories and are **not** used to initialise production. Both use
seed 8111217 for training, modified CFR-AVG, refresh4, the same 2,664-input
CALL-residual representation, and the proposed 4096/2048/512 schedule throughout
collection, query labels and evaluation. The old fifteen-minute trajectory
controller is disabled for this profile. Persistent Adam uses base LR1e-4,
up to16k fit steps with existing held-out selection/early stopping.

Evaluation uses128 independent public trajectories per seat with private hands
integrated and1024 cheap rollout-control trajectories per queried action.
Historical independent-pilot control coefficients remain fixed. First evaluate
after round1; subsequently require at least four times the previous evaluation
duration in additional training, with a one-hour minimum. This targets at most
about20% evaluation time after the initial check; actual share is displayed.
These are fixed-opponent wins, not an exploitability measure. No twelve-hour
deadline, round cap or score-based stopping rule is configured.

Validation before launch:

- Five budget/configuration/dashboard tests passed on each VM (local execution
  passed four and skipped the dashboard dependency test because local Plotly
  is absent).
- Both real GPU smoke runs completed collection, query labelling, fitting and
  both-seat matches against152k: A56.17s training+20.31s evaluation;
  B86.95s+21.32s. Their four-trajectory/seat scores are not strength estimates.
- Checkpoints reloaded the learned model, all eight Adam parameter entries and
  replay:2,071 rows on A;1,064 on B.
- Production confirmed8192/4096 episodes,4096 opening updates and full GPU use.
- Both subsequently advanced to320/4096 updates (A150.69s, B147.55s).
- Live browser checks passed on both dashboards: no JavaScript errors,
  working zoom, valid progress labels and clock-skew display. Small launch
  evidence bundles were downloaded and hash-verified under
  `artifacts/pbs_strong_launch_20261112/{A,B}_evidence.tar.gz` on the laptop.
- A tmux shutdown race while replacing the final old dashboard was corrected
  by starting the new worker before stopping that monitor. Neither failed
  launch had started a learner; both subsequent launches are active.

Each learner writes a rolling atomic checkpoint, up to64 compact model slots,
per-round scores and small JSON logs. The existing retry supervisor permits
four attempts after process failures; PAUSE and the3GiB disk guard still stop
cleanly. The experiment is indefinite, not immune to VM/credit outages.
All prior training runs remain paused and their artifacts are retained.

## Progress review: 12 November, approximately 15:25 UTC

Both runs remain healthy. A has completed seven learning rounds and is evaluating
round7; B has completed four and is collecting round5. Both have spent about
9.8hours on completed training, plus evaluations. Disk remains approximately
88GiB free on A and76GiB on B. Review inputs were saved locally under
`artifacts/pbs_strong_review_20261112/{A,B}.json`.

### Completed fixed-opponent evaluations

All against hybrid152k,128 independent public trajectories per seat, integrated
private hands and fixed-coefficient rollout controls. Intervals below are95%
sampling intervals; they do not measure full exploitability.

| Policy | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---|---|---|
| A1 | 50.315 [49.254,51.376] | 46.963 [45.820,48.106] | 48.639 [47.859,49.419] |
| A3 | 51.048 [50.290,51.805] | 49.320 [48.736,49.903] | 50.184 [49.705,50.662] |
| A5 | 52.029 [51.217,52.841] | 48.726 [48.074,49.377] | 50.377 [49.857,50.898] |
| B1 | 49.606 [48.532,50.679] | 46.931 [45.926,47.937] | 48.268 [47.533,49.004] |
| B3 | 50.780 [49.840,51.720] | 49.242 [48.489,49.994] | 50.011 [49.409,50.613] |

Both branches show approximately1.7percentage-point improvement from their
first to latest evaluated policies. Neither latest balanced interval excludes
50%. A3 and B3 are statistically indistinguishable on this evidence, while A
reached round3 with substantially less training time. A3-to-A5 adds only0.194pp
balanced: not an established further gain. Individual seat scores need not
equal50% for equal-strength policies because first/second mover advantages can
differ; the balanced comparison is the appropriate overall fixed-opponent test.

### Learning and compute

- A has85,241 stored labelled positions; B38,333. Neither has filled its300k
  replay, so the increased capacity has not yet affected retention.
- A's held-out weighted RMSE in rounds4–7 decreases0.1611→0.1527→0.1425→0.1348.
  Early-position RMSE decreases0.1320→0.1155→0.1002→0.0912. Middle positions
  remain harder (0.1644 at round7).
- B's weighted RMSE rounds2–4 is0.1515→0.1538→0.1556, while early-position
  error improves0.1925→0.1532→0.1461. Global scores mix changing positions and
  targets, so this is not proof that its network is becoming intrinsically worse.
- All fits selected an updated model. Recent fitting takes roughly29–60seconds,
  selecting3k–7.5k steps before validation stopping. On A7 the train diagnostic
  is~0.067/0.079 per seat versus held-out~0.116/0.165; on B4~0.065/0.065 versus
  ~0.129/0.179. This points toward generalisation/coverage and target quality
  as concerns, rather than simply hitting the fitting-step cap. These are
  bootstrap-target errors in signed utility, not errors against exact game values.
- Recent A rounds cost about100–111minutes; B4 cost about230minutes, above the
  initial158–160minute projection. B4 collection alone took152.6minutes, query
  labelling77.1minutes and fitting0.48minutes. More non-opening positions are
  being reached as play changes; B's selected forests make them costly.
- A consistently hits the8,192-query-label row cap before spending its full50%
  time allowance; B4 instead exhausted that allowance after6,534 labels. Thus
  additional affordable query labels are a possible A-side lever. No cap was
  changed during this review. B's old-label refresh is zero through round4
  because the existing refresh rule requires labels older than three rounds;
  it becomes eligible at round5.
- Evaluation takes35.6–36.3minutes on A and56.9–58.2minutes on B. Completed-work
  evaluation share is about15.5%/16.5%, within the intended budget. The controls
  reduce observed variance roughly7–18.5times relative to the unadjusted
  integrated-hand scorer in these evaluations.

Interpretation: the stronger-target recipe is learning and has recovered to
roughly parity with the latest hybrid. A currently gives more labelled data
and comparable observed strength per GPU-hour. No demonstrated payoff from B's
extra selective depth yet, and no basis yet to claim continued rounds beat the
hybrid decisively or reduce exploitability. A7's pending evaluation is useful
because fitting has improved since A5 without another recipe change. Leave
both runs intact while obtaining that next evidence. Historical74k scores are
not directly comparable to this152k benchmark.

## Progress review: 12 November, approximately 19:10 UTC

A7 is now evaluated. A has completed round8 and is collecting round9; B is
labelling internal queries for round5, with no new completed evaluation since
B3. Both dashboard feeds are live. No recipe or process changes were made.
Read-only report snapshots are saved locally under
`artifacts/pbs_strong_review_20261112_evening/{A,B}.json`.

| Policy | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---|---|---|
| A5, previous | 52.029 [51.217,52.841] | 48.726 [48.074,49.377] | 50.377 [49.857,50.898] |
| A7, new | 51.136 [49.992,52.279] | 48.490 [47.821,49.160] | 49.813 [49.151,50.476] |

These remain128 public trajectories per seat against hybrid152k with private
hands integrated and fixed pilot controls. The round-specific evaluation seeds
are independent. A7 minus A5 is -0.564 percentage points, with approximate95%
sampling interval[-1.407,+0.278]. This does not establish regression. It also
provides no evidence that the improved reported fitting errors have produced
additional strength. The A3/A5/A7 results remain compatible with a plateau near
50%, rather than continuing measurable improvement after the initial recovery.

A8 has98,364 replay rows. Its fit improves that round's held-out weighted RMSE
0.1432 to0.1383; early and middle errors reach0.0882 and0.1604. Overall error is
slightly above A7's0.1348, and fresh-position error is0.1509 versus0.1366. Since
the held-out positions and bootstrapped targets change, these cross-round
figures are descriptive, not a fixed-test-set comparison. They still show that
the network is learning its supplied targets, while policy strength need not
track aggregate prediction error. A8 is not yet evaluated.

A8 cost about112minutes of training, of which38seconds were fitting. B5's
collection took about158minutes; query labelling was still in progress after
about64minutes of its79minute allowance. B's later result is still needed to
judge selective depth; its present compute cost remains substantially higher.

Interpretation: stronger local solves plus more training data have reached
competitive fixed-opponent play, but have not yet solved the compounding-
improvement problem. Averaging inside each local CFR solve does not average
the successive neural models, and each round changes the bootstrapped leaf
values and resulting PBS distribution. More rounds therefore have no simple
monotonic-strength guarantee. Further local iterations can solve an inaccurate
leaf game more precisely; they cannot alone establish that its values are
correct. The latest result supports investigating decision-relevant target
accuracy and generalisation, rather than automatically increasing the solver
budget again. Leave the runs unchanged pending A9 and B5 evaluations.

## Progress review: 13 November, approximately 00:30 UTC

New results improve the assessment: both branches now have a latest balanced
score whose nominal95% sampling interval is above50% against hybrid152k.
This is evidence of a modest head-to-head advantage, not lower exploitability
or a large, reliably monotonic improvement. These intervals are per evaluation;
they are not adjusted for inspecting multiple checkpoints.

| Policy | Training hours at evaluation | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---:|---|---|---|
| A9 | 13.37 | 51.401 [50.751,52.050] | 49.050 [48.460,49.641] | 50.225 [49.787,50.664] |
| A11 | 16.91 | 52.463 [51.534,53.392] | 49.103 [48.449,49.757] | 50.783 [50.215,51.351] |
| B5 | 13.82 | 51.792 [50.965,52.620] | 49.637 [49.085,50.189] | 50.715 [50.217,51.212] |

A's evaluated sequence after A5 is49.813%,50.225%,50.783%; B's is48.268%,
50.011%,50.715% for rounds1,3,5. A7's dip did not persist. Nevertheless, the
improvement from A5 to A11, or B3 to B5, is not individually resolved by the
sampling intervals on the differences. The strongest claim is recovery from
the initial losing policies and encouraging evidence of a small edge now.

The earlier provisional preference for A on compute efficiency is less clear.
B5 reached essentially the same latest measured score as A11 with13.82 versus
16.91 completed training hours, despite longer individual rounds. At closer
matched compute, compare B5 to A9: the observed difference favours B by0.489pp,
but its approximate independent-sampling95% interval is[-0.174,+1.152]pp. Neither
branch has established a lead. Label throughput alone is not the correct
efficiency metric when B invests more search in each label and in played moves.

A11's weighted held-out RMSE is0.1273, fresh-position0.1124, early0.0823 and
middle0.1503. B6, not yet evaluated, reaches0.1463 overall, fresh0.1394,
early0.1194 and middle0.1835. A and B have different search-generated targets
and position distributions; these numbers cannot rank their value accuracy on
a common test. Within-run held-out sets also evolve. Both models still fit
their provided targets better, and B's improving early/middle diagnostics are
consistent with continued learning despite its fewer rounds.

At this check A has137,581 replay rows and is collecting round12; B has57,019
and is collecting round7. Both dashboards are live. A11 training took about
98minutes, B6 about225minutes; fitting was20seconds and52seconds respectively.
No processes, configuration or schedules changed during this review. Continue
the existing runs to see whether the small head-to-head edge persists before
introducing another recipe change. Review inputs saved under
`artifacts/pbs_strong_review_20261113/{A,B}.json`.

## Independent confirmation: 13 November overnight panel

The [completed frozen comparison](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md#11-complete-overnight-panel--13-november-1330-utc-review)
qualifies the optimistic latest128-sample results above. A11/H152 confirms at
50.701% [50.473,50.930] on384 fresh trajectories/seat. B5/H152 is50.252%
[49.970,50.533] on384 fresh trajectories/seat. These are the same frozen
checkpoints; the lower B estimate is not a training regression. Direct A11/B5
is50.400% [50.055,50.745], suggestive across the multi-comparison panel;
A11/legacy30 is50.104% [49.803,50.405], unresolved. The old depth2 policy remains
a serious benchmark. There is no demonstrated large general strength gain.

Latest completed training is A12/B7: weighted held-out RMSE0.1212/0.1442 on
their respective evolving target sets; replay150,708/65,339 rows. A12 took113min,
B7 took255min, with only26/31seconds fitting. After the successful evaluations,
a tmux session-prefix bug prevented automatic resumption. It was corrected and
both learners restarted around13:30UTC: A collecting13, B evaluating7 before
continuing. Full numerical scores, CIs, timing, a matrix figure and repair
details are in the comparison report.

## Overnight review: 14 November, approximately 11:00 UTC

Both runs remained active overnight after the reporting reload. At review A
had completed round21 and was evaluating it; B had completed round12 and was
collecting round13. Latest completed evaluations were A19 and B11. Live GPU
utilisation was94%/92%, with87/75GiB free. No new matches, searches or recipe
changes were made for this review: the analysis uses compact dashboard exports
and the opening telemetry saved by searches already scheduled.

![Overnight strength, fitting, opening behaviour and compute](../../figures/pbs55_strong_overnight_20261114.png)

### Fixed-opponent results

All rows below are the ordinary128-trajectories-per-seat evaluations against
hybrid152k, using integrated private hands and frozen pilot control coefficients.
Balanced means the arithmetic average of the agent's win rates in the two seats.
Intervals are nominal95% sampling intervals, not corrected for checkpoint
selection. These are fixed-opponent scores, **not exploitability**.

| Policy | Training hours | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---:|---|---|---|
| A11, earlier | 16.91 | 52.463 [51.534,53.392] | 49.103 [48.449,49.757] | 50.783 [50.215,51.351] |
| A15, before overnight | 24.29 | 52.004 [51.124,52.884] | 49.514 [48.953,50.075] | 50.759 [50.237,51.281] |
| A17 | 28.26 | 52.079 [51.269,52.890] | 49.415 [48.844,49.987] | 50.747 [50.251,51.243] |
| A19 | 32.15 | 51.606 [51.060,52.152] | 49.747 [49.192,50.302] | 50.676 [50.287,51.066] |
| B5, earlier | 13.82 | 51.792 [50.965,52.620] | 49.637 [49.085,50.189] | 50.715 [50.217,51.212] |
| B9, before overnight | 29.11 | 51.219 [50.549,51.889] | 49.754 [49.058,50.450] | 50.486 [50.003,50.970] |
| B11 | 36.37 | 51.796 [51.148,52.444] | 49.328 [48.740,49.917] | 50.562 [50.125,51.000] |

A19 minus A15 is-0.083pp, approximate independent-sampling95% interval
[-0.734,+0.568]. B11 minus B9 is+0.076pp[-0.576,+0.728]. Neither establishes
overnight improvement or regression. A19 versus A11 is-0.107pp[-0.795,+0.582];
B11 versus B5 is-0.152pp[-0.815,+0.510]. The B5 independent confirmation in the
previous section was lower than its ordinary evaluation, so its optimistic
ordinary estimate should not be treated as an established peak.

The stronger conclusion is a sustained, modest advantage over hybrid152k for A
and evidence of a small advantage for recent B checkpoints. There is no clear
continued compounding gain, nor a demonstrated advantage from B's more costly
selective depth. Lower P2 than P1 win rates alone do not establish weaker P2
play: the seats can have different inherent advantages.

### Behaviour now available without extra games

The reporting observer retains the full4096-iterate linear opening marginal
weighted by exact deal probabilities. Collection rows refer to the *frozen
network used to collect*, not the round being trained. The opening tree and
budget are the same in collection and evaluation. These category percentages
have no sampled-match uncertainty; they still describe a finite, approximate
search driven by the value network.

| Frozen model | Capture | High-card openings | Pair openings | Mean claim index |
|---|---|---:|---:|---:|
| Hybrid152k | Previous exact table | 60.467% | 36.400% | 6.57 |
| A11 | Previous exact table | 54.635% | 45.010% | 5.85 |
| A17 | Evaluation | 64.888% | 34.774% | 5.11 |
| A18 | Collection | 48.998% | 50.653% | 6.32 |
| A19 | Evaluation | 54.467% | 45.142% | 5.81 |
| A20 | Collection | 65.308% | 34.313% | 4.87 |
| B5 | Previous exact table | 65.833% | 33.608% | 5.45 |
| B10 | Collection | 59.272% | 40.226% | 5.77 |
| B11 | Evaluation | 62.542% | 36.988% | 5.63 |

A's opening behaviour is moving substantially even while its benchmark scores
remain similar. There is **no monotonic march towards pairs** like the earlier
4v4 M-series. In A20,1-high alone has24.41% of opening probability, versus16.14%
in A19. Mean claim also oscillates, so a single label such as "more aggressive"
does not capture the trajectory. Conditional opening entropy remains substantial:
A17/A18/A19/A20 are3.106/3.207/3.145/3.079bits; B10/B11 are3.302/3.296bits.
This is not rapid collapse to one deterministic opening.

The swings are real changes in these computed policies. They do not by themselves
show distance from equilibrium: multiple opening mixtures could have similar
values. They are also consistent with small changes in learned relative action
values being amplified by search. Distinguishing those explanations requires
action-value/response evidence, not category frequencies alone. The telemetry
covers the opening only; this review does not establish changes to later calls,
raises or game length.

### Learning quality

| Diagnostic | A11 | A21 | B5 | B12 |
|---|---:|---:|---:|---:|
| Weighted held-out RMSE | 0.1273 | 0.1190 | 0.1533 | 0.1252 |
| Early-position RMSE | 0.0823 | 0.0661 | 0.1287 | 0.0930 |
| Middle-position RMSE | 0.1503 | 0.1288 | 0.1999 | 0.1519 |
| Late-position RMSE | 0.1242 | 0.1227 | 0.1387 | 0.1173 |

These are signed-utility errors against supplied bootstrap labels on evolving
held-out data. A and B do not share a fixed test distribution or identical
teachers. They cannot be ranked on raw RMSE alone. Within those limits, both
continue learning, particularly early/middle values. A's aggregate error has
flattened recently:0.1137 at17,0.1163 at18,0.1158 at19,0.1164 at20,0.1190 at21.
Fresh-position errors fluctuate too, rather than improving uniformly.

The train/validation gap remains: latest A seat-wise train errors0.067/0.093
versus validation0.090/0.142; latest B0.061/0.075 versus0.095/0.157. Fits are
selecting updated weights and stopping by validation, far before the16000-step
ceiling. A21 selected2700 steps; B12 selected1700. This gives no evidence that
simply increasing the fitting-step cap would fix the strength plateau. Generalising
to decision-relevant PBSs, changing bootstrap targets, and relative action-value
accuracy remain plausible limitations.

### Compute and interpretation

Recent median training rounds take about121min on A and222min on B. Component
medians are A:88min collection,26min extra query labels,7min old-label refresh,
20seconds fitting; B:142min,66min,14min and23seconds. Component medians need not
sum to the median total. Evaluations take about36-37min/60min; cumulative recorded
evaluation shares are14.3%/12.7%, excluding separate historical diagnostics.
Replay has271494/118675 rows: neither300k capacity is full yet.

My assessment: this is a stable small head-to-head improvement, with substantial
continued policy movement but weak evidence of further strength improvement.
More rounds are adding data; they are not currently giving the reliable monotonic
benefit we wanted. Local CFR averaging averages iterates within a solve, not
successive fitted networks; changing leaf estimates can change the game being
solved. Lower label RMSE therefore need not improve strategic action rankings.

The most informative next diagnostic would hold a small set of actual early
search PBSs fixed and inspect how successive networks change action values and
opening decisions, alongside stronger-search labels. That would distinguish
poor generalisation, moving targets and nearly indifferent actions more directly
than another global RMSE or a larger search budget everywhere. This is a
recommendation only; both existing runs continue unchanged.

Evidence: local `artifacts/pbs_{A,B}_overnight_20261114.json`, derived
`artifacts/pbs_overnight_analysis_20261114.json`; plotting/summary driver
`scripts/analyze_pbs_strong_overnight.py`. No network checkpoints were loaded
on the laptop. Figure and numeric results use latest completed scores A19/B11;
A21's evaluation was still underway.
