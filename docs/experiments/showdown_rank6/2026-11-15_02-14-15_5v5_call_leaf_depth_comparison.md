# 5v5: two versus four free plies with exact CALL leaves

## Main results: each policy's win rate

**Complete 15 November, 03:36 UTC.** The primary results are each policy's
**P1 win rate and P2 win rate against hybrid152k**, with a separate 95% CI for
each seat. Precision should be judged on those individual intervals. The
seat-balanced average and paired depth gain are secondary summaries.

| CALL-leaf policy | Scoring method | P1 win rate, 95% CI | P2 win rate, 95% CI | Trajectories per seat |
|---|---|---:|---:|---:|
| **Two free plies, 512 updates** | **Action controls; complete** | **45.860% [44.863, 46.857]** | **50.166% [49.468, 50.864]** | 256 |
| **Four free plies, 512 updates** | **Action controls; complete** | **49.236% [48.923, 49.548]** | **49.439% [48.994, 49.885]** | 256 |

![Individual P1 and P2 win rates against hybrid152k, with numerical estimates and 95% confidence intervals](../../figures/pbs_call_depth_20261115.png)

The figure shows individual win rates only. Both policies now use the completed
action-controlled scores, with the same horizontal scale for both seats.

“P1 win rate” means this policy plays first against hybrid152k playing second;
“P2 win rate” means this policy plays second against hybrid152k playing first.
Both columns count **the CALL-leaf policy's wins**. These are absolute
head-to-head percentages, not gains over another policy or exploitability.

The two-ply policy loses more often than it wins as P1, while its P2 score is
consistent with 50%. Four-ply is close to hybrid152k in both seats, but both
of its individual 95% intervals lie below 50%. It has not overtaken this fixed
opponent. Its earlier raw estimates above 50% had broad intervals; the scoring
correction changes the estimate and precision, not the policy being played.

For reference, the two-ply **seat-balanced** controlled score is
48.013% [47.404, 48.621]; the four-ply controlled average is
49.338% [49.065, 49.610]. These averages do not replace the per-seat results.

## Question

Can more local search depth improve the surprisingly competitive resolver whose
leaves assume immediate CALL, without a value network or rollout service?

This follows the [deterministic-leaf screen](2026-11-14_19-57-11_deterministic_leaf_and_action_feature_screen.md).
Its two-ply, 512-update policy scored **48.1702%** seat-balanced against hybrid152k
on 1,024 public trajectories per seat. That is a fixed-opponent result, not an
exploitability measurement. Increasing that shallow solve to 2,048 updates did
not materially improve the measured score.

## Matched comparison

| Setting | Two-ply reference | Four-ply candidate |
|---|---|---|
| Free actions per local block | 2 | 4 |
| Actions allowed | All legal actions | All legal actions |
| Beyond the free-action horizon | Next actor forced to CALL | Next actor forced to CALL |
| Local solving | 512 alternating CFR+ updates | 512 alternating CFR+ updates |
| Value network / rollouts | None | None |
| Played strategy | Pre-update iterate, sampled with weights 1…512 | Same |
| Belief handoff | That iteration's phase-zero, own-reach-weighted average | Same |
| Next solve | At the next block boundary | At the next block boundary |
| Opponent | Frozen hybrid152k | Same |

CALL at a leaf is a search assumption. If actual play reaches a new block,
we resolve again; the deployed policy is not forced to CALL at every boundary.
The payoff matrices are fixed, but the solve still uses the current two
players' likelihood factors and deck compatibility. Removing the network does
not remove dependence on the PBS. Every local solve starts from uniform legal
play; hybrid152k is the evaluation opponent, not a policy initializer or teacher.
Four plies means two free decisions by each player if neither calls first.
This changes both search depth and the length of the block played before the
next solve. It is not a safe replacement theorem or a full-game equilibrium solve.

With fixed terminal payoff matrices, ordinary CFR+ suffices for each local game.
There is no learned PBS-value function requiring the modified CFR-AVG derivative.
We retain the earlier sampling and belief protocol for the comparison.

First measurement: **256 trajectories per seat**, seed **141949**, exact
integration over all compatible private-hand pairs within each trajectory.
The independent sampling unit is the public trajectory, not a hand pair. Save
results after each 64-trajectory cohort. The saved two-ply evaluation uses the
same seed and protocol, so its first 256 scores per seat supply the matched
reference without repeating that work. Report per-seat scores, balanced score,
and a paired difference with 95% sampling intervals.

## Implementation: exploit the absence of neural leaves

- **Collapse the last raise and forced CALL into one terminal edge.** This is
  exact under the specified leaf assumption; no legal action is removed.
  The opening's explicit nodes fall from **919,311 to 54,810**, with **974,119
  decision edges** retained. Each edge has a regret/probability entry per hand.
- Precompute the 69 payoff matrices, including deck compatibility, and reuse
  them. Group terminal contractions by claim across tree depths.
- Use batched tensor operations and CUDA graphs for alternating regret updates
  and own-reach-weighted averaging. Sampling a strategy does not switch the CFR
  update back to eager Python/kernel dispatch: separate reusable graphs bracket
  the observation point.
- Solve the unique uniform-belief opening **once per evaluation**, and stream
  the requested private iterates to all games that drew them. No array of all
  512 complete four-ply policies is stored.
- Batch later solves by latest claim and immediately score each microbatch.
  Avoid concatenating large full policies for every pending game.
- Skip solving when only CALL is legal. Use state-dependent batch caps; large
  early trees and small late trees need different settings.
- Use highest float32 matmul precision and deterministic reductions. The fixed
  opponent still uses its cheap hybrid lookup; the resolver has no neural calls.

### Validation and initial timings

Four CPU tests pass: collapsed versus explicit terminal payoffs for both seats,
depth-two iterates and beliefs versus the existing specialized solver, direct
verification of linear own-reach averaging, and complete streamed scoring
versus the previous two-ply implementation.

On GPU, the initial old-versus-new payoff check differed by at most
**4.77e-7**. The split-CUDA-graph path matches eager sampled strategies and
belief policies **bit for bit** with deterministic reductions. Without
deterministic reductions, some nearly tied/zero-regret action probabilities
differed; that configuration is not used for the gameplay comparison.

The first broad sweep took about **20 seconds**, testing batches 1–128 at
representative claims. Further high-side probes tested early batches 4/16,
intermediate 128, and later batches up to 1,024. Batch 128 at claim 44 exceeded
memory during sampled-policy extraction; production uses a much lower cap.
Capacity must include policy extraction and scoring, not just regret updating.

The initial opening microbenchmark measured **102 ms/update**. With deterministic
reductions and observing every iterate, the production-style graph measured
**133 ms/update**: approximately **68 seconds for 512 updates**, before gameplay
callbacks. This opening is shared across all evaluated trajectories. Later
trees are substantially smaller. End-to-end runtime is measured separately.

## Artifacts and status

GPU B58333403; RTX5090. Production B12 remains paused, GPU A remains stopped.
No instance, dataset, or checkpoint deletion is part of this experiment.

- Worker: `scripts/run_pbs_call_depth_eval.py`
- Solver: `scripts/pbs_call_depth.py`
- Finite tuning: `scripts/probe_pbs_call_depth.py`, `scripts/probe_pbs_call_depth_stream.py`
- Output: `artifacts/pbs_call_depth_eval_20261115/`
- Live files: `status.json`, `events.jsonl`, `partial_depth4.json`, `runner.log`
- Final files: `games_depth4.json`, `games_depth2.json`, `results.json`
- Tuning: `artifacts/pbs_call_depth_probe_20261115/`

## Additional optimization during the comparison

The original packed update still computed centered advantages and normalized
regrets for both players during each player's update. It also gathered large
noncontiguous arrays when assigning the changed regrets. The new implementation
updates only that player's contiguous layers and uses in-place slices. Own-reach
averaging similarly gathers only the relevant player's reach for each layer.

| Four-ply game | Batch | Previous update | Layer update | Speedup |
|---|---:|---:|---:|---:|
| Opening | 1 | 122.80 ms | 81.71 ms | 1.503x |
| Latest claim index 28 | 4 | 57.74 ms | 38.59 ms | 1.496x |
| Latest claim index 56 | 64 | 8.67 ms | 5.77 ms | 1.501x |

These are matched deterministic GPU timings. Both actors' sampled strategies
and belief policies match **bit for bit**, including sparse root ranges. Six
CPU tests now pass, including resuming completed evaluation cohorts. The
benchmark suspended the evaluator for **27.1 seconds** and resumed it in a
`finally` block. That pause is included in the first segment's wall time.

At 128 completed trajectories per seat the evaluator was restarted with the
faster implementation, reusing all those scores. The shared opening is rebuilt;
later solves for completed cohorts are skipped. New PID49784 at launch. This
changes implementation cost, not the intended policy or sample budget.

**Complete at 02:38 UTC.** All 256 trajectories per seat scored; GPU B returned
to idle. Production remains paused and no learning run is queued.

## Historical raw results, before action controls

All values are win percentages against hybrid152k, with 95% trajectory-sampling
intervals. These are the original estimates, retained for provenance; use the
main table above for the latest individual scores. No additional games were
selected after inspecting the interim scores of this original comparison.

| Seat | Two free plies | Four free plies |
|---|---:|---:|
| P1 | 46.257% [43.393, 49.122] | 50.236% [48.402, 52.070] |
| P2 | 50.461% [47.851, 53.071] | 50.486% [48.216, 52.756] |
| Seat-balanced | 48.359% [46.422, 50.297] | 50.361% [48.902, 51.820] |

Neither policy has been assessed here against its own attacker.

<details>
<summary>Secondary diagnostic: original paired four-minus-two gain</summary>

These differences use paired random streams and are in percentage points.
They are not the win rates of either policy.

| Seat | Paired gain, 95% CI |
|---|---:|
| P1 | +3.978 [1.109, 6.847] |
| P2 | +0.025 [-3.233, 3.283] |
| Seat-balanced | +2.001 [-0.169, 4.172] |

</details>

The two-ply entries above use only the matching first 256 scores per seat of
the existing run. Its full 1,024-per-seat balanced score, 48.1702%, is the
historical larger-sample raw estimate. The newer controlled estimate has a
narrower CI despite using fewer trajectories. Prefix summaries
were recomputed from the prefix rather than inheriting the full-run intervals.

### Actual cost and remaining bottleneck

Total recorded evaluation wall time was **1,402.1 seconds (23.37 minutes)**.
That includes the first 128/seat on the slower implementation, the 27.1-second
probe pause, and rebuilding the shared opening after switching implementations.
The faster second segment took **609.1 seconds** for its remaining 128/seat,
including a **50.0-second** shared opening with gameplay callbacks. These
cohorts contain different PBSs, so their wall-time ratio is not a matched
speedup measurement; use the 1.50x kernel comparisons above for that claim.

Across the complete run there were **186 later PBS queries**. The streamed
query timing includes engine setup, solving, and gameplay callbacks:

| Latest claim index | PBS queries | Recorded seconds |
|---|---:|---:|
| 0–19 | 44 | 719.6 |
| 20–39 | 95 | 524.6 |
| 40–68 | 47 | 36.4 |

Approximately **97% of later-query time** went to the first two buckets.
The cost now comes mainly from the broad four-ply regret/payoff calculations
at earlier claims. Large late batches are useful in isolation, but optimizing
only late states cannot substantially reduce this evaluation's total time.

The saved two-ply run's 296.6 seconds and 2,650 queries refer to its full
1,024 trajectories per seat; they are not the cost of the reused 256-score
prefix. No new GPU computation was spent on those reference scores.

### Preservation and next step

Scores, logs, timing/parity checks and the small averaged opening policy were
downloaded as a **112 KiB archive** and SHA256-verified. They are under the
same artifact paths on the laptop. The raw game scores were retained throughout
the implementation switch. No datasets or previous policies were deleted.

This completes the requested depth comparison. Repeated learning is separate:
with the same fixed CALL payoff matrices, rerunning an identical local solve
does not create new learned information. Before a longer loop, specify what
persists or changes between rounds—continuation policies/values, or a fitted
correction—while retaining this no-network policy as a useful reference.

## Precision follow-up: action controls before more trajectories

**Started 15 November, 02:59 UTC; complete at 03:36 UTC.** The first comparison used exact
private-hand integration but **no action control variates**. Its broad intervals
therefore do not establish how many trajectories the better scorer needs.

The finite follow-up first calibrates on **64 independent trajectories per seat**
for each depth, then replays the original **256 per seat** with scoring controls.
This replay is the same evidence with a different unbiased estimator; it is not
another 256 independent games. No fourfold trajectory expansion is queued.

For every actual decision, condition on the actual joint posterior and the
candidate action's hand-dependent likelihood. Compute exact CALL payoffs, and
use cheap hybrid152k-versus-hybrid152k continuations to estimate the other action
baselines. The playing resolver still has fixed CALL leaves; the hybrid
rollouts affect scoring only. Keep nested 1,024- and 4,096-rollout estimates.

Add the action correction `sum_a p(a) b(a) - b(chosen)`. Auxiliary randomness is
independent of actual play; the same baseline vector is used in both terms.
The correction has zero conditional expectation even when the cheap continuation
is inaccurate. Pilot coefficients are fitted separately for each seat and depth,
clipped to [0,2], then frozen before confirmation. The primary estimator uses
the 4,096-rollout control. Also report unit-coefficient results, raw results,
paired depth differences, control overhead and measured variance reduction.
Corrected trajectory scores are never clipped.

All **17 local tests pass**. Both full-game GPU gates (two and four plies)
gave **exactly unchanged raw scores** when controls were enabled. The replay
also checks its raw scores against the saved 512-update comparison.

- Worker: `scripts/run_pbs_call_control_eval.py` (PID50232 at launch).
- Output: `artifacts/pbs_call_controls_20261115/`.
- Progress: `status.json`, `events.jsonl`, and `partial_*_depth*.json`.
- Results: `results.json`, raw/control arrays and frozen pilot coefficients.
- Production training remains paused; GPU A remains stopped.

### First controlled result and replay check

The two-ply confirmation is complete (256 trajectories/seat):

| Seat | Raw estimate and 95% CI | Controlled estimate and 95% CI |
|---|---:|---:|
| P1 | 46.250% [43.387, 49.113] | **45.860% [44.863, 46.857]** |
| P2 | 50.450% [47.840, 53.060] | **50.166% [49.468, 50.864]** |
| Balanced | 48.350% [46.413, 50.287] | **48.013% [47.404, 48.621]** |

For the individual scores, the **P1 CI half-width falls from 2.863pp to
0.997pp**, and the **P2 half-width from 2.610pp to 0.698pp**. These correspond
to 8.25x and 13.98x lower variance respectively, at the same trajectory count.
The balanced CI half-width falls 1.937pp to 0.609pp (10.13x lower variance).
The unit
coefficient also works: balanced47.990% [47.383,48.596]. Pilot-fitted coefficients
were0.9331/0.9390. The primary estimator was fixed before confirmation.

The controlled replay took154.5s. A separate, same-cohort raw replay took92.8s;
all512 raw scores matched **bit for bit**. This implies about6.1x precision
per evaluation second, excluding calibration and diagnostic overhead. It is a
measured two-ply result, not a guarantee for the four-ply policy.

The initial historical-score assertion stopped the queue correctly: the old
two-ply run used cohorts of256, whereas this replay used64. That changes the
adaptive numerical batch shapes. Replaying **without controls** with cohort256
reproduced all historical scores exactly; using cohort64 reproduced all current
raw scores exactly. Thus the discrepancy was isolated to numerical batching,
not scoring controls. The balanced raw estimate changed by only0.0094pp, but
individual trajectory values differed by up to0.03555. Preserve the separate
raw arrays and do not count the replay as independent historical evidence.

Four-ply calibration and confirmation resumed after this check. A duplicate
`depth` field in its progress logger was then fixed before any four-ply scores
were collected (PID50877 at final relaunch); prior failure logs are retained.
Results, a precision figure and a compact archive are produced automatically
when the finite worker finishes. No expanded trajectory pool is queued.

### Final four-ply controlled results

Confirmation completed at **03:36 UTC**, with 256 trajectories per seat.
Calibration used a separate 64 per seat and is excluded from these estimates.

| Seat | Original raw estimate, 95% CI | Final controlled estimate, 95% CI | CI half-width: raw → controlled | Variance reduction |
|---|---:|---:|---:|---:|
| **P1** | 50.236% [48.402, 52.070] | **49.236% [48.923, 49.548]** | 1.834pp → **0.312pp** | **34.45x** |
| **P2** | 50.486% [48.216, 52.756] | **49.439% [48.994, 49.885]** | 2.270pp → **0.446pp** | **25.93x** |

All four-ply raw trajectory scores reproduced the original comparison
**bit for bit**. The roughly one-percentage-point adjustment is a variance
correction to those same observations. Its coefficients (0.9574 for P1,
0.9478 for P2) were fitted on the independent pilot and frozen. As a check,
using coefficient1 instead gives49.191% [48.886,49.496] as P1 and
49.382% [48.930,49.833] as P2, consistent with the primary estimates.

The four-ply controlled confirmation took **1,162.4s (19.37 minutes)**;
auxiliary scoring controls accounted for **68.0s**, about5.8% of that time.
Thus the controls achieve substantially tighter individual intervals with
modest additional scoring work. Neither policy nor its 512-update search
budget changed. This remains a fixed-opponent measurement, not exploitability.

Scores, coefficients, diagnostics, logs and the generated report were saved in
`artifacts/pbs_call_controls_20261115/`. The **283 KiB** result archive was
downloaded to the laptop and SHA256-verified
(`cc74a316a79e7fc304b26aa71ec3dde5202eca97c77ce44b6746ab919c9c94f3`).
The main table and figure above now show both completed controlled results.
GPU B is idle; production remains paused and no further evaluation is queued.
