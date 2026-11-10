# 5v5: repeated learning from the cold feature candidate

## Question

The cold all-feature, CALL-residual network fit historical targets much better
than the original network, but immediately played worse. It had never generated
new training data under its own evolving policy. Does giving it repeated rounds
of self-play, query labelling and fitting recover that loss and eventually
outperform the warm continuation?

This tests the **saved candidate**, including its residual output head. The warm
candidate has the same input features and width, but a transferred bounded head
and a different training history. It is not an isolated test of random versus
warm initialization, nor a clean comparison of total lifetime compute.

Parent research and frozen screens:
[pipeline research](2026-11-09_01-15-00_5v5_pbs_pipeline_research.md).

## Starting evidence

The existing paired frozen-model screen used 256 public trajectories per seat,
4,096 local CFR+ updates and refresh four, against frozen hybrid74k:

| Candidate before fresh learning | Historical-label RMSE | Balanced wins [95% CI] |
|---|---:|---:|
| Original round43 | 0.18291 | 49.057% [48.167, 49.948] |
| Warm all features | 0.16559 | 48.931% [48.069, 49.793] |
| **Cold all features + CALL residual** | **0.13456** | **46.394% [45.463, 47.325]** |

The cold candidate's paired change from the original was -2.663 percentage
points [-3.811, -1.516]. This establishes an immediate regression after fitting
old labels; it does not establish the outcome after repeated learning.

The warm continuation's first six active hours finished at round14, with
166,028 new labels. Its independent 512-per-seat final assessment was 49.056%
[48.490, 49.622], with P1 50.540% and P2 47.572%. It subsequently continued;
the dashboard retains that entire curve, but the first six-hour segment is the
primary compute-budget comparison for this experiment.

## Initialization and data

- Exact saved model: `artifacts/pbs55_pipeline_20261109/model_cold_all_residual.pt`.
  Preserve its fitted weights and Adam moments. Do not randomly reinitialize it.
- Features: original full likelihood factors and summaries, square roots,
  full blocker-corrected marginal vectors, and exact conditional CALL values;
  2,092 input numbers, width512, CALL-residual output head.
- Seed replay from `artifacts/pbs55_fresh_data_20261108/checkpoint.pt`, the same
  original round43 200k-row replay used to initialize the warm continuation.
  Retain validation-group membership and shift birth-round ages consistently.
  Do not seed from the warm branch's newly generated replay.
- The cold candidate then generates its own self-play/query positions and
  targets. Old labels are refreshed in place. Hybrid74k is used only for
  evaluation, never as a training opponent or label source.
- Hash the model, replay and relevant code in `input_manifest.json` before
  starting; retain separate output/checkpoint paths for both branches.

## Recipe

Reuse `run_pbs55_feature_learning.py` without changing its learning algorithm:

| Setting | Value |
|---|---|
| Local search | Depth2; exact terminal CALL, neural continuation leaves |
| Training updates | 1,024 ordinarily; 2,048 at opening |
| Neural refresh | Every4 updates |
| Self-play trajectories | Start2,048; adapt up to4,096 toward15min collection |
| Additional query labels | 35% of collection wall time |
| Old-label refresh | 10% of collection wall time, maximum1,024 rows/round |
| Replay | 200,000 rows; existing recent/source sampling weights |
| Fitting | Persistent Adam, LR1e-4, batch1,024, up to16,000 updates |
| Selection | Best held-out score; stop after800 updates without improvement |
| Loss | Existing Huber loss;90% posterior /10% counterfactual hand weighting |
| Query coverage | Same warm schedule: both alternating half-steps from round2 |
| Starting training batches | 8 /16 /128, early/middle/late; resweep after round2 |
| Evaluation | Depth2,4,096 updates, refresh4, linear private-iterate sampling |
| Evaluation batches | 8 /16 /64 |
| Active budget | Six hours including pilot and evaluations; round boundaries may overshoot |

Training seed is the same as the warm branch, 8110901. Different network
predictions produce different trajectories, and time-limited query collection
can produce different label counts. Compare both training time and label count;
do not describe this as identical training data or a perfectly controlled
initialization ablation.

## Evaluation and interpretation

- Reuse the existing frozen-model score as the round-zero reference; it used
  uniform batch8 rather than the subsequently tuned evaluation batches.
- After round1:128 trajectories per seat, then automatically continue training.
  This reproduces the warm branch's pilot schedule without waiting for approval.
- After45 training minutes:128/seat.
- Every two cumulative training hours:256/seat.
- Final:512/seat on the same final-stream family as the warm continuation,
  separate from periodic checks. Preserve per-trajectory observations for a
  paired final comparison.
- Report P1, P2 and balanced head-to-head scores with95% sampling intervals.
  These are not exploitability measurements. Repeated evaluations of changing
  policies are not pooled into a final-policy estimate.

**Evidence supporting the hypothesis:** the cold candidate's fresh-query errors
and whole-game score both improve, recovering the initial regression. Matching
or beating the warm curve after comparable compute would strengthen the case.

**Evidence against a simple data-coverage explanation:** prediction improves
while play remains clearly worse after the full repeated-learning budget. That
would motivate checking target/search consistency and decision-relevant errors;
it would still not prove that this architecture can never work.

## Execution and monitoring

Research VM58333403 only. The separate hybrid trainer is unchanged.

At11:15 UTC the warm branch was collecting round20. Requested its existing
checkpoint-boundary pause with its `PAUSE` file, so that round finishes and is
saved. The cold wrapper waits for the saved pause and the GPU owner lock to be
free. It does not overlap the two training jobs or kill the in-flight round.

- Output: `artifacts/pbs55_cold_features_20261109`.
- Wrapper: `scripts/run_pbs55_cold_continuation.py`.
- tmux: `pbs55_cold_learning`.
- Dashboard: [18810](http://localhost:18810), now overlays warm and cold curves.
- Monitor: `scripts/monitor_pbs55_feature_comparison.py`.
- Warm artifacts remain in `artifacts/pbs55_call_features_20261109`.
- Wrapper records `runner_status.json`, `runner.log` and input/code hashes;
  three attempts per stage, existing12GiB disk guard and shared owner lock.
- No artifacts deleted. Approximately86GB disk free at setup.

Checks before production: CPU resume/config and dashboard-data tests; cold
residual model validation; both-seat CUDA policy/target/RNG parity for query
capture; then the existing end-to-end collection, query labelling, fitting and
checkpoint smoke. The smoke restores the exact initial weights, and the
production optimizer is restored from the saved cold candidate afterward.

## Results

At11:20:32 UTC, the durable handoff queue was launched. Its status correctly
reports `waiting_for_warm_checkpoint` while round20 collection continues.
Four CPU tests passed both locally and on the VM. Browser checks verified both
candidate curves, numerical results, log/linear axis changes and no JavaScript
errors. CUDA checks and the training smoke are scheduled automatically after
the warm round is saved; no cold-learning score is available yet.

Uploaded launch package SHA-256:
`0ad8aff2b2a0654dc484e8b8cdf8aeef3c6311fbf84e612e6b293ac601858848`.

### 13:19 UTC: four rounds complete

Warm learning saved round20 and paused at11:34:58 UTC. The cold branch passed
its handoff and is collecting round5; GPU utilization was100% at inspection.
Four completed rounds used80.1min training and11.5min evaluation, generated
46,075 fresh labels (26,205 query labels), and retained the200k-row replay.

Scores against the frozen74k hybrid, with95% sampling intervals:

| Cold candidate | Trajectories/seat | P1 win | P2 win | Balanced win |
|---|---:|---:|---:|---:|
| Before fresh learning |256|47.221%|45.567%|46.394% [45.463,47.325]|
| Round1 |128|47.987% [45.971,50.002]|45.460% [43.975,46.945]|46.723% [45.472,47.975]|
| Round3 |128|49.605% [47.477,51.734]|46.203% [44.749,47.656]|47.904% [46.615,49.193]|

The point estimate has recovered1.51pp from the initial cold score, but these
early intervals do not establish a gain. These are fixed-opponent matches,
not exploitability. Round4 has not yet been evaluated. Its fitting reduced
held-out belief-weighted RMSE from0.14921 to0.14739; fresh-row RMSE fell from
0.15290 to0.14801. This measures agreement with search targets, not true values.
The existing six-hour run and evaluation schedule continue unchanged.

Read-only evidence retrieved to `artifacts/pbs55_cold_latest_summary.json`.

### 15:04 UTC: eight rounds saved; latest evaluation is round six

Read-only process/status checks confirm round nine is collecting, with GPU
utilization 100% and approximately 4.0GiB allocated according to nvidia-smi.
No code, training settings, budgets or remote processes were changed.

Eight completed rounds generated **93,481 new labels**, including 50,904
additional query labels; replay remains 200,000 rows. Training took170.6min,
evaluation24.2min, and total elapsed195.8min. The existing six-hour active
budget and final independent512-per-seat check remain in place.

| Latest completed assessment | Trajectories/seat | P1 wins [95% CI] | P2 wins [95% CI] | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|
| Cold round6, after126.7 training min |256|50.584% [49.177,51.990]|46.516% [45.460,47.572]|48.550% [47.670,49.429]|

Relative to the pre-learning cold candidate, point estimates rose **3.362pp
as P1,0.949pp as P2, and2.156pp balanced**. These are changes of estimates,
not a paired confidence interval. The pattern supports recovery through fresh
learning, particularly for P1. The round6 balanced interval still lies below50%.
It overlaps both the previous fresh-data final result48.909%[48.491,49.328]
and the warm continuation49.056%[48.490,49.622]; superiority over those policies
has not been established. Round8 has not yet been evaluated.

#### What the fitting evidence says

All eight fits accepted a change. At round8, held-out belief-weighted RMSE
went0.13994→0.13869 during fitting, and fresh-row error0.15123→0.14656.
Validation errors by seat were0.11216 /0.16607. These compare predictions
with approximate search labels, not exact values, and P2 remains harder to fit.

On the same256 diagnostic rows with unchanged old labels, error went0.17045
before learning→0.15701 afterround2→0.16366 afterround8. Thus agreement with
those fixed labels is not monotonically improving even while the observed
match curve recovers. This can reflect distribution/target changes or forgetting;
the current measurements do not distinguish them. It argues for judging the
candidate by fresh independent play as well as fitting loss.

Round8 selected1,400 fitting updates out of2,200 attempted; round2 had selected
12,000. There is no evidence here that simply forcing every fit to16k updates
would help. The saved checkpoint/Adam correspond to the selected fit.

#### Runtime through round eight

| Component | Minutes |
|---|---:|
| Self-play and local target solves |112.8|
| Additional query labels |38.8|
| Refreshing older labels |11.4|
| Network fitting |7.1|
| Other training overhead |0.5|
| Evaluation |24.2|

Evaluation is12.4% of training plus evaluation. Fitting is4.2% of training;
search and label generation dominate. Later complete rounds take roughly20–24min.
Continue the current experiment as requested; the next
[adaptive-depth CFR-AVG experiment](2026-11-09_15-04-17_5v5_adaptive_depth_cfr_avg_plan.md)
is documented but neither implemented nor launched by this review.

Evidence: [summary retrieved at15:04UTC](../../data/pbs55_cold_review_20261109_1504.json).

### 18:15 UTC: six-hour results and continuation

The original segment completed normally at17:48:17 UTC after14 rounds:
169,901 new labels, including91,953 query labels, with200,000 replay rows.
Training took310.1min and evaluation61.3min; total recorded active elapsed
was372.7min including overhead. All14 rounds accepted fitted updates.

| Assessment vs hybrid74k | Trajectories/seat | P1 wins [95% CI] | P2 wins [95% CI] | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|
| Round11, periodic |256|50.906% [49.513,52.299]|47.303% [46.442,48.163]|49.104% [48.286,49.923]|
| Round14, independent final |512|50.099% [49.221,50.977]|46.770% [46.060,47.479]|48.434% [47.870,48.998]|

Round14 remains2.040 percentage points above the original frozen cold model's
46.394% balanced estimate. It is0.670pp below round11; these intervals overlap,
and a definitive regression is not established. Improvement over the old
fresh-data or warm-continuation policies is also not established. These remain
fixed-opponent matches, not exploitability measurements.

At the user's request, resumed from round14 at18:15 UTC with the same model,
persistent Adam, replay, tuned batches, search and fitting settings. The sole
configuration change extends the budget from6 to12 **total active hours**, giving
approximately another6h including evaluation and round-boundary variation.
Round15 collection and100% GPU utilization were verified;84GiB disk space was
available. Dashboard remains <http://localhost:18810>.

Periodic256-per-seat evaluations every2 training hours continue; the new final
evaluation uses512/seat and a round-qualified label, preserving round14's result.
The durable launcher retains its three-attempt retry limit, owner lock and12GiB
disk guard. No new method is mixed into this continuation. The first segment's
summary is preserved remotely as`summary_at_6h.json` and locally as
`artifacts/pbs55_cold_completed_6h_summary.json`.

### 21:26 UTC: learning-progress review

Read-only inspection:21 rounds saved, round22 collecting/refreshing targets,
GPU100%,83GiB free. No settings, processes or GPU workloads changed. Completed
training generated258,366 new labels (141,230 query labels), with200k replay
rows. Training465.6min, evaluation73.4min. Latest completed assessment is
round17; rounds18-21 have not yet been scored. The next periodic assessment is
due after480 training minutes.

| Assessment vs hybrid74k | Trajectories/seat | P1 wins [95% CI] | P2 wins [95% CI] | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|
| Round17, periodic |256|48.769% [47.393,50.145]|47.233% [46.307,48.159]|48.001% [47.172,48.830]|

Periodic rounds11 and17 share evaluation streams. Reused their four saved pool
files to calculate paired differences, with the same fixed pilot control
coefficients; no new evaluations were run. Round17 minus round11:

- P1: **-2.137pp [-3.982,-0.292]**.
- P2: **-0.070pp [-0.974,+0.835]**.
- Balanced: **-1.103pp [-2.131,-0.076]**.

These are descriptive95% intervals. Round11 is a retrospectively selected high
point, so they do not account for peak selection/multiple comparisons. The
apparent decline deserves attention and is concentrated in P1; it should not
be dismissed solely because the individual score intervals overlap.

Fitting is still making progress against its own approximate targets. Weighted
held-out RMSE was0.14060 at round11,0.12847 at17, and0.13189 at21. The datasets
and weights change, so this is not a fixed-test-set comparison. Within round21,
held-out error fell0.13349 to0.13189 and fresh-row error0.12663 to0.12213.
All21 fits accepted updates. Round21 selected3,800/4,600 attempted fitting
steps, below the16k cap. Fixed256 old-label diagnostic error has mostly stayed
around0.160-0.165 after round3; those labels are not equilibrium ground truth.

Interpretation: the leading concern is the closed loop of shallow search,
bootstrapped labels and changing PBS distributions, rather than an observed
failure to optimize the supervised loss. More rounds preserve the network and
replay, but local CFR regrets and policy averages start over at each solve;
there is no game-wide average over learning rounds. Replay gives25% weight to
fresh rows,50% to the latest20k nonfresh rows, and25% to older rows. This helps
adaptation but can also cause drift; forgetting is a hypothesis, not established
by these logs. Only14,765 older labels were refreshed across21 rounds, versus
258,366 newly generated labels (refreshes can revisit the same rows).

The current two-ply/1,024-update teachers still rely on neural leaf values;
4,096-update evaluation improves the local solve without removing leaf bias.
Prior frozen-model deeper-search probes showed material target differences,
but did not test this current round21 model. The planned deeper/CFR-AVG work is
therefore motivated, not validated by this review. Fixed-hybrid match strength
also cannot establish whether true exploitability improved or worsened.

Evidence: local`artifacts/pbs55_cold_review_20261109_2126.json` and
`artifacts/pbs55_cold_progress_review_20261109/` (pool files, analysis script,
paired results). Training continues unchanged.

## Final round28,10November00:16UTC

The requested12-active-hour continuation finished normally at round28, with
339,734 newly generated labels (184,457 internal-query labels),10.34h training
and1.87h evaluation. Its final512 independent trajectories per seat against
frozen hybrid74k gave:

| Seat | Win rate | 95% sampling CI |
|---|---:|---:|
| P1 | 50.840% | [49.942,51.737]% |
| P2 | 48.049% | [47.450,48.648]% |
| Balanced | 49.444% | [48.905,49.984]% |

Final evaluation took25.73min. These are fixed-opponent matches with integrated
private hands and fixed control coefficients, not exploitability. This final
result does not establish an overall win over the hybrid. The model, Adam,
200k replay, scores and logs remain saved in the existing run directory.

The user subsequently authorized two indefinite fixed-seat/no-square-root
branches, starting from a common approximate migration of this model and its
replay. See [the10November implementation and launch report](2026-11-10_00-40-47_5v5_fixed_seat_dual_research.md).
