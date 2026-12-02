# Current six-ply average: four-opponent closeout evaluation

## Objective and authorization

On 1 December the user authorized pausing current training at a complete
checkpoint, evaluating the current saved average against **2x2_50, H152,
own D1 and min-raise twice then own D1**, then stopping the current GPU while
retaining its disk. No training continuation or new model fit is scheduled.
The older research GPU remains stopped.

## Frozen policy

- Production instance **63415361**, RTX 5090 / 1 TB.
- Graceful pause completed **18:32:42 UTC**, at **update 4,685**.
- Full resumable checkpoint: **190,557,927,037 bytes**, saved in **126.49 seconds**.
- Played linear average: updates **2,263–4,685**, **2,423 averaged updates**.
- Same 164,617,244-edge tree, frozen original 2×2 matrix bank, regret state and
  averaging clock. No reset, growth, refitting or replay.
- A separate immutable hard-linked checkpoint is retained in the evaluation
  directory. It survives future rolling-checkpoint rotation without an initial
  second copy of the large data file.

This is substantially later than **source2580**, which had only 318 updates
in the restarted average. It directly addresses the main qualification in
the [research retrospective](../../explainers/showdown_rank6_5v5_research_journey.md#10-uniform-six-ply-a-working-large-solver-without-a-demonstrated-strength-jump).

## Method and allocation

Use the validated exact-prefix evaluator from the
[earlier frontier study](2026-12-01_03-45-00_six_ply_frontier_refitting.md).
The policy commits to its stored plan until the frontier; its normal later
resolver remains part of the policy. Evaluation does not change its search budget.

| Opponent | Initial residual paths / seat | Final residual paths / seat |
|---|---:|---:|
| Own D1 | 32 | 128 |
| Min-raise twice, then own D1 | 32 | 192 |
| H152 | 32 | 128 |
| 2x2_50 | 32 | 128 |

The two D1 pilots run while the verified fixed opponents upload from the laptop.
If uploads are still running afterward, requested D1 top-ups use that time;
otherwise all four initial cohorts precede the larger top-ups. Final sample counts
are fixed in advance, rather than stopping on a favorable result.

- Integrate compatible private hands and an opening prefix exactly, with
  at most 60 seconds of prefix expansion per seat and a six-ply limit.
- Small-mass and unexpanded branches remain in the residual distribution;
  no probability is discarded.
- Use the same fixed matrix/action controls and centered conditional-start
  control as before. No coefficient is selected using these evaluation outcomes.
- Score only the completed contiguous IID prefix. Fast out-of-order finishes
  remain visible in progress but do not enter the estimate early.
- Cache later plans by immutable policy identity and reuse them across top-ups.
- Verify integrated D1 choices against independent direct queries. The attacker
  sees the complete behavioral average, not a sampled hidden CFR iterate.

Report both seat scores and their balanced mean with 95% sampling intervals.
The attacker panels measure discovered weaknesses, not true exploitability.
Historical source2580 results are displayed separately, never pooled with this policy.

## Preservation and shutdown

Before evaluation, check every saved tensor hash using bounded-memory reads,
verify regret/averaging counters, and query legal normalized policy rows at early
and deep histories. Save the exact frozen-runtime resume command. Resumption
uses the checkpoint directly: it needs no historical CFR replay.

After all **1,152** residual records finish, download and verify scores, records,
provenance and resume instructions. Then stop **63415361**, retaining its disk.
The large checkpoint and playable average stay on that disk; the small laptop
report backup is not a complete off-VM checkpoint backup. Never destroy a VM.

Outputs: `artifacts/pbs_six_closeout_20261201/` on the VM and laptop.
Dashboard: **http://localhost:18115/** while evaluation is running.
Production dashboard 18114 remains the training history and will show the pause.

## Work log

### 18:38 UTC — checkpoint gate passed; scoring started

Training exited normally after its full checkpoint. All stored tensors passed
their hashes; the CPU reader checked the saved policy without CUDA or replay.
The evaluation runtime is isolated from the frozen production runtime. Own-D1
prefix integration and the initial residual cohort are running. Opponent uploads
continue independently; the older research machine has not been restarted.

No strength result is yet claimed from this newer average.

### 18:50 UTC — first D1 cohort complete; all four panels queued

Own D1 has completed 32 residual trajectories per seat. Preliminary policy
win rates are **50.177% [50.072, 50.282] as P1** and
**50.682% [50.621, 50.743] as P2**; balanced **50.429% [50.369, 50.490]**.
These are sampling intervals for this restricted attacker, not an equilibrium
certificate. The scheduled top-up to 128 per seat remains unchanged.

Min-raise-twice scoring is running. Its much larger residual mass means its
initial intervals are wider; do not compare incomplete cohorts as final results.
H152 and 2x2_50 require a verified 3.98 GB asset transfer from the laptop, which
continues independently. D1 top-ups fill this waiting time. No new opening
construction is needed, and completed prefix integrals, trajectories and later
plans survive supervisor restarts.

The detached disconnect watcher and laptop completion guard are active. The
guard will verify all four panels, download and hash-check the compact result
archive, then stop instance 63415361 with its disk retained. The older research
instance stays stopped. Approximately 628 GiB is free on the evaluation VM.

### 20:06 UTC — interpretation before fixed-opponent top-ups finish

The first complete 32-path-per-seat fixed-opponent cohorts show a clear advantage
over H152 (51.771% balanced, CI 51.019–52.523), but no resolved advantage over
2x2_50 (50.023%, CI 49.715–50.331). Both are scheduled for 128 paths per seat.
This supports competitiveness, not a large strength gain from the much larger
opening. Source2580 already beat H152 and tied 2x2_50; these data do not yet show
that additional convergence/averaging has changed that overall conclusion.

The completed N0 panel scores 50.479% balanced. A positive score against this
target-specific attacker means the raw `1 − (P1 + P2)` diagnostic is negative;
it cannot be interpreted as negative exploitability or a Nash certificate.
The precision of the interval does not fix the attacker's limited strength.

N2 is more informative by seat: the candidate wins 53.625% as P1 but 49.372%
as P2. The latter interval, 48.459–50.285, includes 50%, so it does not establish
a below-50% P2 result. Nonetheless, N2's P2 point estimate is 1.283 percentage
points below ordinary D1's: forced early raises remain a useful stress test.
The favorable balanced N2 score should not hide this asymmetry. A seat's Nash
value is not assumed to equal 50%.

The [consolidated matchup matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md)
now includes **S6-2580** and **S6-4685** separately. Unmeasured cross-matches
remain blank; neither the two snapshots nor target-specific attackers are pooled.
The local publisher follows the current queue through its verified result backup.

<!-- closeout-current-scores:start -->
## Latest evaluation scores

Read at **2026-12-01T22:14:02Z**; queue stage: `completed_and_backed_up`.

Win percentages for S6-4685, with nominal 95% sampling intervals. Each seat uses its completed contiguous IID prefix; counts can differ during top-ups. Fixed-opponent cells are also in the [consolidated matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md).

| Opponent | P1 | P2 | Balanced | Residual paths / seat |
|---|---|---|---|---:|
| H152 | 51.263 [50.928, 51.598] | 51.655 [50.917, 52.393] | 51.459 [51.054, 51.864] | 128 (target 128) |
| 2x2_50 | 50.177 [49.995, 50.359] | 49.942 [49.684, 50.199] | 50.059 [49.902, 50.217] | 128 (target 128) |
| N0 | 50.303 [50.217, 50.389] | 50.655 [50.634, 50.676] | 50.479 [50.435, 50.523] | 128 (target 128) |
| N2 | 53.625 [52.523, 54.726] | 49.372 [48.459, 50.285] | 51.498 [50.783, 52.214] | 192 (target 192) |

The N0 and N2 attackers are target-specific and therefore do not enter the fixed-opponent matrix. Positive balanced scores against them do not establish low true exploitability. The N2 seat asymmetry matters: a strong P1 result must not conceal a weaker P2 result.
<!-- closeout-current-scores:end -->
