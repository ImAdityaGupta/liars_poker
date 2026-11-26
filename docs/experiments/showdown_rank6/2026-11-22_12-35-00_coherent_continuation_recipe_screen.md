# Coherent continuation: search, supervision, and stability

**Current status,22 November14:32 UTC:** indefinite learning has resumed from
cycle17 on the existing5090. New run:`matrix_cycles_richer_20261122`.
[Live dashboard](http://localhost:18813). The changed recipe and validation
results are recorded below; stronger whole-game play is still to be tested.

## Purpose

The first sixteen learning cycles reduced the initial actual-policy D1 gap,
but subsequent strength mostly fluctuated around 3.2%. The original held-out
value error continued to fall. We want to identify which additional compute
improves play and then resume indefinite learning with a defensible recipe.

Authorized on 22 November: pause the current learner, test the proposed search,
teacher, target-completion and damping changes, then launch an indefinite run.
Use VM61054688, RTX5090. Keep snapshots, replay, optimizer and previous results.
The old worker has a `STOP_AFTER_CYCLE` request and finishes cycle17 plus D1
before releasing the GPU. No instance lifecycle or artifact deletion.

## Comparisons

1. **Search capacity:** freeze the completed model, compare 4,096 additional
   growth edges with 16,384 at public anchors through ply3. Opening4096 CFR
   updates, later512, legal action set, averaging and root gadget unchanged.
   Time the opening and representative subsequent solves. A full four-ply
   opening is not assumed cheap: it has about one million public edges.
2. **Stability:** average the bounded continuation payoff matrices from recent
   cycles, then solve a new policy. This is a new leaf game, not policy averaging.
   The learning analogue takes half a fitted matrix step at each cycle.
3. **Teacher capacity:** compare ordinary and larger restricted trees on the
   same saved PBS inputs, retaining consistent values of both players. Measure
   target changes and throughput; an improved local residual alone is not a
   full-game improvement. Increase teacher updates only where residual warrants it.
4. **Zero-own-reach targets:** retain the CFR frontier strategy using relative
   own reach instead of the default50/50 completion for zero incoming hands.
   Positive-support behavior and both players' ex-ante values must match on the
   same tree. Counterfactual hands are retained, rather than masked from fitting.
5. **Learning check:** fit on matched refreshed data, measure held-out errors,
   and run own-D1 screens before selecting any changed long-run recipe.

## Evaluation and safeguards

- Current normalized actual-policy D1; the attacker sees the deterministic
  averaged strategy, not private search randomness or the real opponent hand.
- Integrate compatible private hands; use hybrid152 only as a scoring control.
- Screen with common fresh trajectory seeds, extend promising candidates;
  report individual seats and 95% sampling intervals. Small screens guide
  allocation and do not establish a winner. Confirm selections on another seed.
- CPU parity tests for optional settings, bounded payoff mixing and zero-reach
  completion. Real-GPU graph/eager checks and timing before longer experiments.
- No training against hybrid or the evaluation D1, and no evaluation positions
  enter the training data.
- Save every screen/configuration and keep the old run resumable. New recipe
  settings are explicit in snapshots and command receipts.

## Intended final state

A detached indefinite learner, with a checked startup, usable dashboard18813,
rolling resumable checkpoint and periodic own-D1 results. Prefer a conservative
recipe if screens do not support a strength change. Evaluation frequency can
be reduced from every cycle to every second cycle, after the first new cycle
is evaluated, to spend more GPU time generating training targets. No change
is considered adopted until recorded in the log below.

## Work log

### 12:35 UTC — preparation

Confirmed cycle17 is labeling, with about60.5GiB free. Requested a clean
cycle-boundary stop. Added isolated search-budget and payoff-mixing helpers,
plus an optional relative-reach teacher implementation. The default code path
retains the existing recipe. CPU regression checks are running while the old
worker finishes; no competing CUDA work has been launched.

### 12:48 UTC — checks passed; finite queue staged

Twenty regression checks passed for the search, mixed teachers, supported-value
parity, payoff mixing and scheduling paths. The new fitting-data check also
passes: omitting unused neural features leaves inputs, targets, held-out split,
posterior weights and training weights exactly identical. This optimization is
prepared for the subsequent learner; it is not needed to change the comparisons.

Coordinator272505 is waiting for cycle17's final evaluation. It verifies the
bundle hash before changing code and retains a source-before copy. The frozen
opening policies are saved, so extending a candidate's scores reuses the same
opening and the existing public-trajectory prefix. The first screens use32
trajectories per seat and a common fresh seed,2026112251. Candidates are the
completed cycle17 model, that model with16,384 early growth edges through
anchor ply3, and a mean of four recent bounded payoff matrices. Every candidate
retains4096 opening/512 later CFR updates and the same normalized actual D1.
The teacher probe uses up to192 saved actual inputs spread over early/middle
claims and both actors, comparing4,096-edge current/relative targets and
16,384-edge relative targets. These are diagnostics rather than a sufficient
new training dataset.

### 13:15 UTC — cycle17 saved; GPU checks passed

The old worker completed normally at13:14:17. Its128 trajectories per seat
give P1 **46.114% [44.780,47.449]**, P2 **49.882% [48.807,50.957]**;
own-D1 gap **4.003pp**, approximately **[2.290,5.717]**. This remains consistent
with the recent plateau and does not establish a new best checkpoint.

Coordinator272505 applied the verified source bundle and started GPU gates.
Reachable-hand RMSE between old and relative frontier averaging was
7.31e-9 for actor0 and2.98e-8 for actor1. Supported policy rows agreed and
CUDA-graph/eager inspection agreed. The new dashboard publisher is272676.
The complete cycle17 model, replay and optimizer are the fixed source for
the following studies. No training against an evaluation attacker is added.

### 13:25 UTC — frontier averaging changes the intended targets

On192 matched saved inputs, old versus relative frontier averaging gives:

| Quantity | Difference |
|---|---:|
| Posterior-weighted target RMSE | 8.53e-9 |
| Uniform hand-entry target RMSE | 0.07821 |
| Largest change on zero-own-reach hands | 0.96878 utility |
| Largest change on positive-own-reach hands | 2.38e-7 utility |
| Mean fraction of zero-own-reach hand entries | 67.59% |

The uniform difference is larger at claims0–15 (0.1310) than32–47 (0.0384).
This supports testing the relative-reach completion in learning: the current
loss assigns half its weight uniformly over hand entries, so these targets can
affect fitting even though they do not change the supported teacher policy.
It does not establish better whole-game strength yet.

One of192 inputs has no compatible joint deal under its two factors. Such
counterfactual queries have no posterior distribution. The first diagnostic
reduction incorrectly attempted to normalize that zero mass; the read-only
analysis now excludes it from posterior metrics and reports191 supported
inputs. All192 remain in the uniform comparison. This was a reporting defect,
not a NaN in the solver or its saved targets. The completed CPU analyzer writes
`matrix_recipe_screen_20261122/target_details.json`; the study's aggregate
posterior report will also be regenerated using this convention.

Browser checks passed for dashboard18813: four charts, working zoom, refresh
preserving the zoom, responsive layout and no JavaScript errors. The study
view now uses its own progress and timestamps.

### 13:30 UTC — larger teachers alter supported values

The three192-input probes completed in184.90s (current),185.13s (relative) and
395.17s (relative with16,384 expansion edges). Revised averaging has effectively
no runtime cost; the larger trees cost2.14× on this small, partly filled batch
sample. Production throughput needs a separate full-batch measurement.

Larger trees change posterior-weighted target values by0.01651 utility RMSE
against current teachers. By latest-claim bands, the differences are0.01997
(0–15),0.02254 (16–31),0.01333 (32–47), and0.000689 (48–58 sampled here).
By public ply, they are0.01994 atply2,0.02092 atply4 and0.01853 atply6;
later groups are smaller and should not be read as a precise ranking.
This suggests tree restriction is worth testing even though the fixed-tree
solver's residual is already small. It does not establish a win-rate benefit.

The old and relative conventions are both completions of a strategy at zero
incoming own reach. The relative convention retains the CFR-learned response
there, rather than defaulting to50/50 at the artificial frontier. Prior D1
scores remain valid; this is a supervision experiment, not an evaluation fix.

The finite queue has moved to the fresh-seed whole-game screens. Each opening
is saved before scoring, preserving work if additional trajectories are needed.

### 13:42 UTC — fresh baseline and opening cost

The fresh32-per-seat baseline screen gives P1 **48.006% [45.821,50.192]**,
P2 **49.065% [47.338,50.793]**, gap **2.928pp [0.143,5.714]**.
It is the same cycle17 policy whose earlier128-per-seat gap was4.003pp:
the changed estimate is sampling variation, not another learning update.
Candidate comparisons use the same fresh seeds; these small screens cannot
establish a close ranking by themselves.

The completed opening solves cost99.10s for6,648 edges and116.15s for18,936
edges, both4,096 CFR+ updates. Thus2.85× the public edges cost only1.17× here.
The later anchor solves and whole-game scoring still need measurement. Both
openings are saved as CPU policy blocks under their candidate directories.

### 13:58 UTC — whole-game screens complete

All three candidates used the same fresh seeds, 32 trajectories per seat,
their own normalized actual-policy D1, and the same scoring controls. These
are **95% sampling intervals**, not uncertainty over attacker strength.

| Frozen candidate | P1 win rate vs own D1 | P2 win rate vs own D1 | D1 gap, percentage points |
|---|---:|---:|---:|
| Cycle17, existing search | 48.006% [45.821, 50.192] | 49.065% [47.338, 50.793] | 2.928 [0.143, 5.714] |
| Cycle17, larger early search | 48.024% [45.904, 50.144] | 48.585% [46.392, 50.778] | 3.391 [0.341, 6.441] |
| Mean payoff model from cycles14–17 | 46.098% [43.007, 49.188] | 49.198% [46.877, 51.520] | 4.704 [0.839, 8.569] |

![Fresh own-D1 screens, with individual seat win rates and gap intervals](../../figures/pbs_matrix_recipe_20261122.png)

There is no convincing improvement in either screen. Larger early search took
541s for scoring versus462s for the existing search (about17% more), plus its
116s versus99s opening. The paired gap reduction versus the baseline was
−0.462pp [−4.631, 3.706]; for the mean payoff model it was−1.776pp
[−6.887, 3.336]. Negative reductions mean a worse point estimate. Neither
interval rules out useful gains, but neither justifies adopting the change.
The payoff-mixture screen does not establish that every form of damped
learning would fail.

**Decision:** retain the played search budget and full fitted matrix updates.
Test the relative frontier completion and richer teachers in ongoing learning.
The teacher probe shows a substantive target change, not established stronger
play; the new run must answer the latter question. Do not use the192 diagnostic
inputs as a substitute for a proper learning cycle. Keep48 self-play games,
4,096 labels and4,000 fitting steps per cycle.

### 14:07 UTC — richer-teacher memory repair verified

The first production timing at batch64 ran out of GPU memory while compiling
the larger growing tree. This was an isolated benchmark; cycle17's checkpoint,
replay and optimizer were untouched. Two avoidable allocations were found:

- The previous growing-tree engine retained all work buffers while its
  replacement compiled, although only its tree, regrets and gadget state were
  needed for the transfer.
- Frontier regret normalization allocated large quotient and selection
  temporaries instead of writing into the existing policy buffer.

The implementation now retains just the growth-transfer state and reuses the
frontier policy buffer. On actual saved inputs for each actor, all policy rows,
root values and best-response values were **bit-exact** against the previous
implementation, with identical selected trees. CPU regression checks also
passed (11 focused memory/recipe checks, then14 existing checks; one CUDA-only
test skipped on the laptop).

| Eight-root CUDA check | Previous peak allocated | Revised peak allocated | Previous / revised time |
|---|---:|---:|---:|
| Actor0, 18,332 edges | 3.739 GiB | 3.363 GiB | 20.06s / 19.34s |
| Actor1, 18,270 edges | 4.500 GiB | 3.708 GiB | 18.06s / 18.05s |

This is a memory saving, with little direct speed change at that small batch.
A full production-batch timing and learning/resume smoke check follow before
the indefinite restart. The old source is retained in the study folder as
`source_before_memory.tar.gz`.

### 14:18 UTC — production sizing

Even after the exact memory optimization, batches64 and48 exceeded memory
during inspection of the richer teachers. Growth/compilation can succeed
while averaged-policy value extraction still fails, so compilation alone is
not a sufficient unattended-run check. Both failed isolated trials are saved.

Batch32 has completed two full batches at84.51s and84.48s each:32 labelled
PBSs,18,334 public edges,256 updates. Mean restricted-game gaps were0.00369
and0.00340 utility; maximum gaps0.00745 and0.00661, with zero-sum errors below
1.9e-7. These are early-claim batches chosen for a memory stress test, not a
representative whole-cycle throughput estimate. A smaller batch will also be
checked for headroom before the final choice. The larger teacher is a real
cost increase; this is not an algorithm-preserving speedup of the old recipe.

The intended learner retains the cycle17 model, replay and Adam state. New
relative/richer labels progressively replace matching replay inputs; older
inputs remain available. The original held-out set stays fixed, which is
useful for continuity but does not by itself measure success against the new
teacher targets. Fresh-target errors and actual-policy D1 remain separate
dashboard measurements.

### 14:24 UTC — selected teacher batch and runtime evidence

Batch32 completed all130 stress inputs in400.29s, including growth and
compilation; peak allocated memory13.33GiB, reserved26.06GiB. The final
two-input remainder still used its compiled32-wide graph, so its aggregate
0.325 labels/s includes padding overhead.

The other-actor check, batch24 at latest claims16–23, completed48 inputs in
70.91s, including growth/compilation. Both batches used128 updates and about
17,866 edges, taking28.00s each. Peak allocated10.20GiB, reserved20.35GiB.
Its maximum local gap stayed below0.00728 and zero-sum error below1.4e-7.
These are different inputs and iteration counts: the0.677 versus0.325
labels/s figures **do not** establish a2× batch-size speedup.

**Select batch24 for the larger teachers**, leaving more room for variation
in selected trees and graph workspaces. This is a headroom choice rather than
a claim of globally optimal throughput. Batches48/64 were explicitly tried;
the default was not arbitrarily kept small. Played-policy solves keep their
existing batching and search budgets.

Browser checks again passed: all four charts render, mouse zoom works,
refresh retains zoom, mobile layout fits, and there are no JavaScript errors.
The teacher batch is now displayed from the actual recipe. The first cycle's
ETA is marked as being measured instead of reusing the faster old-recipe ETA.

### 14:31 UTC — resume check passed; indefinite run launched

The real-GPU smoke completed three short learning cycles, saved policies and
optimizer/replay checkpoints, deliberately skipped the middle evaluation,
then restarted a fresh worker from that checkpoint and evaluated the next
cycle. All assertions passed in372.38s. Its two-trajectory scores are plumbing
checks, excluded from the production charts and strength conclusions.

Detached worker **274864** launched at14:31:42 UTC and passed its startup
checks. It runs with`--cycles 0`, meaning no scheduled end. The old cycle17
run remains intact; no study result or smoke model was used as initialization.

| Component | Selected setting |
|---|---|
| Source | Completed cycle17 model, replay and persistent Adam |
| Played search | 4,096 opening /512 later CFR+ updates;4,096 growth edges |
| Collection | 48 self-play games each cycle |
| Teacher input budget | Up to4,096 PBSs: half new queries, half refreshed replay |
| Teacher tree | 16,384 growth edges, same full hand support and depth cap |
| Teacher solving | 128 updates, doubled to256 where local gap exceeds0.01 |
| Frontier completion | Relative own-reach averaging, including zero incoming hands |
| Teacher batching | 24 roots, shared trees within8-claim bins |
| Fitting | 4,000 Adam steps, lr0.003; full matrix update, no smoothing |
| Evaluation | Own actual-policy D1,128 controlled trajectories per seat |
| Evaluation schedule | Human cycles18,20,22,…; every cycle still saves a policy |
| Stop condition | Only an explicit boundary stop or interruption; no time/cycle deadline |

The source checkpoint SHA256 is
`5dc04d4c96f0b04bb56a15b9738edf08a4165aa584f835e102df6b95bf7e7740`.
`worker.json` records the exact command and hashes of all changed search and
learning modules. About60GiB remains free. No artifacts were deleted and no
VM lifecycle action was taken during this task.

#### Where to inspect ongoing results

- Dashboard18813 keeps the old score history and marks the recipe change at
  cycle18. The small candidate screens are a separate table.
- VM directory:`/root/liars_poker/artifacts/pbs_sog_learning_lab_20261121/matrix_cycles_richer_20261122/`.
- `events.jsonl`/`status.json`: collection, labeling, fitting and scoring progress.
- `policy_17.pt` will be the first new policy (human cycle18); subsequent
  exports follow the same zero-based file numbering.
- `checkpoint.pt`: rolling resumable model, replay, optimizer and settings.
- `evaluations.jsonl`, match logs and`report.md`: saved individual scores,
  intervals and automatic evaluation write-ups.

The report's comparison figure is a frozen screen, not the live learning curve.
The richer-teacher experiment changes supervision; its effect on strength must
be judged from subsequent own-D1 results, with their sampling uncertainty.

**14:35 UTC verification:** the detached worker advanced through6 of48
collection games for human cycle18 and captured5,986 distinct queries. CUDA
was active, no failure was logged, and the dashboard's live browser check
passed with the new run selected. The compact evidence export, including
teacher timings, memory parity, resume result and launch receipt, is saved
locally as`artifacts/pbs_matrix_recipe_screen_20261122.json`.

### 20:25 UTC — fitting regression investigated

Human cycles18–21 completed; cycle22 is labeling. The detailed
[fitting review](2026-11-22_20-22-37_coherent_continuation_fitting_review.md)
compares five saved models on the same test sets. The rise in fresh-set error
mostly reflects changing inputs/targets; fixed original error is roughly flat.
A separate, pre-existing raw-versus-clipped payoff fitting mismatch is real:
projected fitting reduces latest fresh held-out RMSE to0.2391 versus0.2689
with equal additional fitting under the current method. Both used identical
saved data, Adam moments and minibatches. This has not yet been tested for
playing strength. The brief GPU fitting probe resumed the unchanged production
worker at20:25:07, preserving unfinished cycle22 progress. Diagnostic models
and logs remain separate from production. Dashboard fitting plots now show
same-set before/after pairs and distinguish the fixed original test.

### 23 November01:54 UTC — cycle24 complete; cycle25 running

The finite [opening/fitting study](2026-11-22_22-59-05_opening_scale_and_fitting_idea_study.md#completed-comparisons-23-november)
preserved the unfinished learner, then allowed cycle24 to save/evaluate before
briefly using the full GPU. It restored the same indefinite recipe from the
checkpoint, optimizer and replay at01:36:22UTC; current worker277538.

Cycle24 (zero-based export23),128 actual-D1 trajectories per seat:

| P1 win,95% CI | P2 win,95% CI | D1 gap,95% CI |
|---:|---:|---:|
| 47.306% [46.093,48.520] | 48.468% [47.446,49.490] | 4.226% [2.639,5.813] |

This does not resolve improvement or regression relative to cycle22's3.649%
gap. At01:53UTC cycle25 had collected48 games/31,392 unique queries and was
labeling. Neither projected fitting nor the larger diagnostic opening was
adopted into production. Latest compact scores are saved locally in
`artifacts/pbs_opening_idea_study_20261122/learner_evaluations.jsonl`.

### 23 November13:30UTC: cycles25-28 completed after precision scoring

The original worker resumed automatically07:50UTC, preserving its replay and
Adam state, and is now in cycle29. Own-D1 gaps for scored cycles25/26/28 are
4.300% [2.670,5.931],4.233% [2.299,6.167],3.407% [1.898,4.916],128/seat.
No clear new improvement is established. Fixed held-out RMSE remains near
0.25-0.26; the richer teacher recipe is still not showing consistent fresh
held-out improvement after fitting. Full individual scores, timing and
interpretation are in the [overnight review](2026-11-23_05-45-00_range_conditioned_continuation.md#overnight-analysis-23-november-1330-utc).
Cycle25's long wall time includes the intentional study pause; unpaused
cycles26-28 take66-70min learning plus29-30min on evaluation cycles.
