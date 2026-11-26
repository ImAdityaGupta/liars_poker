# What makes learned CALL/M continuations work?

23 November 2026, 17:23 UTC. Two-hour diagnostic window requested by the user.

**Completed at 19:07 UTC.** All 14 queued stages completed without a worker
failure. The original learner resumed at 19:07:58 with its replay, optimizer,
in-progress cycle and recipe unchanged. The range-conditioned scorer remains
stopped; its saved opening and 88 trajectories per seat are retained.

## Findings in brief

The successful model is a **learned continuation option beside an exact CALL
action**, with both choices included in CFR and its strategy average. It is not
a table whose every entry accurately predicts future play on its own.

- Removing CALL is disastrous for this fitted M; refitting without CALL for
  32k optimizer steps does not rescue the policy.
- Both learned payoff structure and the ability to change CALL/M choices with
  the opponent range contribute. Zero continuation and prior-fixed choices
  are worse on their matched panels.
- Explicit frontier CFR plus its average outperforms greedy requery by
  **5.22 pp [1.97, 8.47]** in the paired own-D1 gap comparison at 64/seat.
- These tests do not yet isolate the gain from averaging alone, prove exact
  equilibrium strength, or establish that a matched neural model must lose.

## Question

Is the recent improvement principally due to an explicit CALL option, correct
continuation averaging, the coherent matrix model, or accurate learned entries?
The [explainer](../../explainers/learned_continuation_matrix_and_call.md) states
the fitting problem with a worked example and its identification limitations.

## Fixed reference

![Matched policy scores and fixed-data approximation errors](../../figures/pbs_matrix_structure_20261123.png)

Use the projected cycle21 matrix that underlies the successful large-opening
candidate. Freeze its weights. Compare identical 4k growth budgets, 4096 opening
updates and 512 later updates. The large 256k-opening score is context, not a
matched control for these cheaper tests.

Use normalized actual-policy D1, both seats, compatible-deal integration and the
existing hybrid rollout control variate. Keep trajectory seeds paired. Begin
with small panels; extend informative comparisons rather than interpreting
wide intervals as proof of equality. These are approximate-attack scores.

## Priority tests

| Hypothesis | Matched intervention | What it can establish |
|---|---|---|
| Explicit CALL is crucial | Same M, mandatory continuation vs CALL/M | Effect of adding the planning action at fixed weights |
| Proper averaging is crucial | Same M, greedy requery vs greedy averaged vs explicit CFR choice | Separates policy reconstruction from frontier regret minimization |
| Learned detail matters | Same CALL/M search, learned M vs simple or compressed M | Whether a generic extra option suffices |
| Data identify useful structure | Saved-data prediction and range-coverage audit | Which aspects of M targets constrain; not a playing-strength proof |

Fixed-tree root probes will separate solver effects from changes in adaptive
tree selection. Whole-game tests allow the normal growth rule to respond to
each model. All new code is isolated from the paused production learner.

## Execution log

### 17:27 UTC — requested scoring paused

Confirmed VM 61054688, RTX 5090, direct 154.64.230.67:20579. Paused range-study
watchdog 282565, supervisor 283681 and scorer 283780 together. Original learner
277538 remains paused in memory. Saved openings, scores, optimizer and replay
are retained. Approximately 59 GiB disk free. No artifacts deleted or VM lifecycle
changes. The stopped range experiment will not silently restart during tests.

The study will use the GPU for finite diagnostics, with conclusions added here
as results arrive. No new long training run is implied by these screens.

### 18:20 UTC — first matched findings and next controls

The same-M comparison is decisive about **this fitted model's reliance on CALL**:
mandatory continuation produces an 81.53 pp own-D1 gap versus 5.61 pp with explicit
CALL/M on the common 32/seat panel. Its paired increase is 75.92 pp [64.53, 87.31].
This is not evidence that every value model without an explicit CALL action must
fail: the original fitting objective could ignore M where CALL was selected.

That qualification is directly visible in saved data. Continuation is strictly
preferred on only 29.42% of posterior actor-hand mass in the held-out records.
M alone has actor-head RMSE 1.159; its CALL/M envelope has combined-head RMSE 0.230.
These use different head aggregation, so the ratio is not an exact comparison.
They show that M should not be described as a universally accurate standalone
future-value table. It is a learned option inside a small game.

A generic zero-payoff option is substantially weaker than learned M: gap 12.90 pp
[7.97, 17.84], paired deterioration 7.29 pp [1.75, 12.83] on 32/seat. This control is
an artificial draw payoff, not an actual continuation policy. The finding
supports a contribution from learned payoff structure beyond simply adding an
extra leaf action.

The greedy variants have worse point estimates, but the 32/seat paired CIs still
include zero. A fixed identical two-ply opening tree shows a much clearer
optimization difference:

| Frontier treatment | Local residual after 128 updates | After 512 | After 2048 |
|---|---:|---:|---:|
| Mandatory M | 0.005461 | 0.000645 | 0.000057 |
| Greedy requery | 0.246487 | 0.170138 | 0.120584 |
| Greedy, retained average | 0.197058 | 0.124796 | 0.070080 |
| Explicit CALL/M CFR | 0.019404 | 0.002748 | 0.000329 |

Residuals are in signed-utility units for the particular surrogate game; they
are not full-game exploitability. Mandatory M solves its surrogate accurately
and plays terribly, demonstrating why that residual alone is insufficient.
The explicit version solves the CALL/M game much more effectively at this
budget. Whole-game precision is being increased to test the strength effect.

Additional controls selected after these findings:

- Refit M for mandatory continuation on the same 47,201 PBS records. 4k projected
  Adam steps improved held-out RMSE 1.145→0.367 but were still improving. Extend
  to 32k steps before claiming that this model class is inferior. Fitting is
  inexpensive: the first 4k took about 20s.
- Freeze each hand's CALL/M choice using the chance-prior range, compile the
  result into a single payoff matrix, and use mandatory continuation. This
  preserves a legal hand-dependent choice in the abstract game but removes its
  ability to react to updated opponent ranges. It is a more informative control
  than interpreting the uncensored original M's failure alone.
- A saved-data compression screen found rank-16 approximation RMSE 0.250 and
  rank-64 RMSE 0.227, versus 0.230 for the full learned model. This suggests useful
  regularity, but establishes neither policy equivalence nor an inference
  speedup: blocker weighting and clipping can destroy matrix low rank.

The explicit-CFR reference exactly reproduced the saved projected4k policy:
4,900 opening/summary tensor checks and all 64 newly rescored public trajectories
were bit-identical. The existing 256/seat reference can be reused for subsequent
paired comparisons. The new scores do not need another control rescore.

### 18:46 UTC — refitting, legal CALL values, and a reconstruction check

The 4k mandatory-continuation refit has completed 64/seat: its controlled own-D1
gap is 79.26 pp [68.90, 89.62]. The poor result is also visible without the control
variate: raw integrated-hand P1/P2 win estimates are 26.42%/8.39%. The control
variate is less effective for this very weak P2 policy and produces a slightly
negative point estimate; that is estimator noise, not a negative probability.
Both estimators and their intervals are retained in `score_audit.json`.

The 32k refit took 140s. Training RMSE fell to 0.2283, while held-out RMSE reached
0.3459 at 16k and 0.3489 at 32k. More fitting did not close the gap to CALL/M's
0.2299 on the same held-out records. The final mandatory model predicts below
the exact CALL value on 56.51% of posterior actor-hand mass. Mean shortfall is
0.08189 signed utility, compared with 0.000405 for the searched targets. Its
whole-game check is running. This diagnoses a missing legal-action constraint;
it does not establish that the optimizer found the best possible matrix.

The actor-only comparison is now like-for-like: original M alone RMSE 1.1588,
CALL/M 0.2132, on identical targets and weights. M's error on unused actor hands
is 1.3787. The earlier combined-head 0.2299 remains useful as the model's overall
error, but should not be mixed into an actor-only ratio.

The two greedy variants' identical sampled P2 scores prompted a saved-opening
audit: all 69 P2 opening rows, 2,346 carried own ranges and 2,346 opponent bounds
are identical. P1's opening move also matches exactly, but 57 of 69 subsequent
opponent bounds differ, by as much as 1.1365 signed utility. Thus their different
P1 scores can arise from continuation handoff, even with the same first move.
This is precisely why changing how a continuation average is inspected is a
policy change, not just a reporting change. This audit does not enumerate every
possible later P2 solve. The evidence is in `score_audit.json`.

One structural explanation is worth separating from empirical results. A
mandatory fixed matrix makes each actor-hand value linear in the conditional
opponent range. The CALL/M choice adds a maximum of two such values. If a
bounded mandatory matrix were required to exceed CALL for **every** opponent
range, including a point mass on any compatible hand, its entries would have
to exceed the corresponding CALL entries individually. Wherever CALL pays +1,
that forces the entry to +1. An explicit CALL option avoids this restrictive
requirement while preserving a coherent opponent value. This explains why
adding CALL is more than choosing a convenient numerical baseline.

Remaining finite tests: the 32k refit's policy, CALL/M choice frozen at the chance
prior, and more samples for the greedy-requery comparison. No neural model has
been refitted in this study, so these results do not prove an advantage over
every neural representation.

### 19:01 UTC — the longer refit and frozen-choice control finish

The 32k mandatory refit completed 32 trajectories per seat: P1 **25.97%**
[17.20, 34.73], P2 **6.98%** [-1.56, 15.51], gap **67.06 pp** [54.82, 79.29].
It remains far weaker than the matched CALL/M reference. Neither this nor the
4k refit is a repeated self-play learning run; they isolate fitting the same
saved targets under a changed leaf model.

The prior-fixed control scored P1 **41.13%** [38.02, 44.24] and P2 **42.88%**
[35.67, 50.10], gap **15.99 pp**, on 32 trajectories per seat. Here we kept the
original learned M, chose CALL/M separately for each actor hand using the
chance-prior opponent range, and compiled that choice into a single payoff
matrix. The choice does not observe the opponent's private hand. It simply
cannot change when the opponent's range changes. Its worse result supports
range-dependent choice as part of the useful structure; the panel is too small
to make a precise ranking against the zero-option or greedy variants.

The preceding iterative-range experiment's paused panel is also preserved:
88/seat, P1 **41.930%**, P2 **46.798%**, gap **11.272 pp** [7.059, 15.484]. Its
own experiment MD now clearly records the pause and partial sample count.

### Implications and the next useful tests

- Keep explicit CALL, bounded payoffs and continuation strategy averaging in
  the successful recipe. Removing them is not a harmless simplification.
- Treat M as a learned option in a continuation game. A good aggregate fit does
  not mean every pair entry, or every unused option, has been identified.
- A more meaningful neural comparison would preserve the same CALL/M game and
  coherent opponent values while changing how its payoffs are parameterized.
  Today's study has **not** run that comparison. It does not establish that
  tables intrinsically beat neural networks.
- The existing larger-opening results remain the clearest measured compute
  improvement: 4k/64k/256k expansion gives gaps **4.946/2.637/1.884 pp** with
  the same projected model. Those are different search budgets, so the 256k
  score should not be used as today's matched control.
- Extra fitting alone did not repair mandatory continuation. Extra data and
  repeated learning remain separate questions. The rank-compression screen
  gives a possible regularization experiment, not evidence of faster inference
  or preserved playing strength.

The final precision job extends greedy requery to 64 trajectories per seat,
reusing its saved opening and existing indexed scores.

### 19:10 UTC — final precision and handoff

Greedy requery finished at 64/seat: P1 **43.599%** [41.500, 45.698], P2
**47.424%** [45.812, 49.035], own-D1 gap **8.977 pp** [6.331, 11.623].
On the same 64 seed indices, the explicit-CFR reference has gap **3.757 pp**;
the paired deterioration is **5.220 pp** [1.970, 8.471]. The larger 256/seat
reference row below has gap 4.946 pp, because it includes additional samples.
This distinction avoids comparing a paired difference with unmatched means.

The prior-fixed control's paired deterioration is **10.370 pp** [1.893, 18.848].
That supports the usefulness of reacting to ranges within the leaf game. The
greedy-with-retained-average arm still has only 32/seat, and its paired interval
includes zero. We therefore cannot assign the whole gain specifically to
averaging versus explicit frontier regret minimization from these scores alone.
The fixed-tree convergence measurements give additional evidence about solver
behavior, not a substitute whole-game score.

No new long training recipe was selected. The already-authorized learner PID
277538 resumed unchanged after all finite jobs completed. Its current cycle's
wall-clock duration includes the diagnostic pauses and should not be read as
active GPU training time. The retired range scorer's snapshots and append-only
scores remain on disk; no artifacts or rented instances were deleted.

The laptop evidence archive is **202 KiB**, SHA-256
`b1a8ebc489d5d5463a3ac65817113535f2f5a18609cd9c0f9049a56acf1b627c`.
The checksum was verified after transfer. Diagnostic model/opening tensors stay
on the VM; the compact archive contains scores, settings, audit results and
handoff receipts. The figure above and the numerical tables below are refreshed.

### Reproduction

- [Study runner](../../../scripts/study_pbs_matrix_structure.py): fixed-tree
  checks, matched whole-game scoring, saved-data audit and mandatory refits.
- [Finite queue](../../../scripts/queue_pbs_matrix_structure.py): editable jobs,
  saved openings and indexed score resumption.
- [Saved-opening and score audit](../../../scripts/audit_pbs_matrix_structure_scores.py).
- [Report and figure generator](../../../scripts/report_pbs_matrix_structure.py).
- Evidence directory: `artifacts/pbs_sog_learning_lab_20261121/matrix_structure_20261123`.

<!-- AUTO RESULTS -->

## Live matched results

Intervals are 95% sampling intervals. Own-D1 is approximate exploitability; lower gap is better. All arms use 4k expansion, 4096 opening updates and 512 later updates. The zero continuation is an intentionally artificial control, not a legal fixed-policy rollout. Control-variate estimates and intervals can extend outside 0–100%; this does not mean a negative underlying win probability.

| Frontier rule / model | P1 trajectories | P1 win vs own D1 | P2 trajectories | P2 win vs own D1 | Gap (pp) |
|---|---:|---|---:|---|---|
| Learned M + explicit CALL/M CFR | 256 | 46.539% [45.252, 47.827] | 256 | 48.515% [47.691, 49.339] | 4.946 [3.417, 6.475] |
| Same M, mandatory continuation | 32 | 18.163% [14.067, 22.258] | 32 | 0.303% [-9.590, 10.195] | 81.535 [70.828, 92.241] |
| Same M, greedy with retained average | 32 | 41.999% [38.293, 45.706] | 32 | 47.404% [45.071, 49.737] | 10.597 [6.217, 14.976] |
| Same M, greedy requery | 64 | 43.599% [41.500, 45.698] | 64 | 47.424% [45.812, 49.035] | 8.977 [6.331, 11.623] |
| Zero continuation + explicit CALL/M | 32 | 40.688% [36.385, 44.990] | 32 | 46.410% [43.994, 48.827] | 12.902 [7.967, 17.837] |
| M refitted for mandatory continuation (4k fits) | 64 | 21.010% [14.185, 27.835] | 64 | -0.270% [-8.066, 7.526] | 79.260 [68.899, 89.621] |
| M refitted for mandatory continuation (32k fits) | 32 | 25.965% [17.203, 34.728] | 32 | 6.979% [-1.556, 15.515] | 67.055 [54.823, 79.288] |
| CALL/M choice frozen at chance-prior ranges | 32 | 41.132% [38.023, 44.240] | 32 | 42.883% [35.670, 50.096] | 15.985 [8.131, 23.839] |

### Paired differences from the explicit-CFR reference

Use the same seed prefix in each seat. Positive values mean a larger (worse) gap. The explicit-CFR row above reuses its existing256/seat panel; its64 new duplicate checks are not counted twice. Reference reuse is supported by bit-exact opening/handoff and 64-trajectory checks.

| Arm | Paired trajectories P1/P2 | Increase in gap (pp), 95% CI |
|---|---:|---|
| Learned M + explicit CALL/M CFR | 256/256 | 0.000 [0.000, 0.000] |
| Same M, mandatory continuation | 32/32 | 75.920 [64.534, 87.306] |
| Same M, greedy with retained average | 32/32 | 4.982 [-0.536, 10.499] |
| Same M, greedy requery | 64/64 | 5.220 [1.970, 8.471] |
| Zero continuation + explicit CALL/M | 32/32 | 7.287 [1.749, 12.826] |
| M refitted for mandatory continuation (4k fits) | 64/64 | 75.503 [64.769, 86.238] |
| M refitted for mandatory continuation (32k fits) | 32/32 | 61.440 [48.210, 74.670] |
| CALL/M choice frozen at chance-prior ranges | 32/32 | 10.370 [1.893, 18.848] |

### Frozen-data compression and baseline screen

Same cycle21 PBS/target records. These are prediction errors, not policy scores. Rank reductions approximate the learned payoff matrices; they are not independently trained models.

| Model | Training posterior RMSE | Held-out posterior RMSE | Actor chooses continuation strictly (held-out posterior mass) |
|---|---:|---:|---:|
| learned | 0.15652 | 0.22988 | 29.42% |
| call | 0.57957 | 0.59035 | 0.00% |
| zero | 0.35577 | 0.36072 | 37.46% |
| rank1 | 0.38312 | 0.38801 | 25.74% |
| rank4 | 0.30732 | 0.31753 | 28.54% |
| rank16 | 0.22529 | 0.24983 | 30.98% |
| rank64 | 0.16766 | 0.22727 | 30.51% |

### Refit for mandatory continuation

Start from the same projected M and fit the same 47,201 PBS records for 4,000 additional Adam updates. The prediction model now has no CALL choice. This tests recovery after changing the fitting objective; it is not a complete repeated-learning comparison.

| Fitting updates | Training RMSE | Held-out RMSE |
|---:|---:|---:|
| 0 | 1.11787 | 1.14470 |
| 250 | 0.95275 | 0.96838 |
| 1000 | 0.67930 | 0.66301 |
| 2000 | 0.49470 | 0.47037 |
| 4000 | 0.35235 | 0.36709 |

### Refit for mandatory continuation

Start from the same projected M and fit the same 47,201 PBS records for 32,000 additional Adam updates. The prediction model now has no CALL choice. This tests recovery after changing the fitting objective; it is not a complete repeated-learning comparison.

| Fitting updates | Training RMSE | Held-out RMSE |
|---:|---:|---:|
| 0 | 1.11787 | 1.14470 |
| 250 | 0.95275 | 0.96838 |
| 1000 | 0.67930 | 0.66301 |
| 2000 | 0.49470 | 0.47037 |
| 4000 | 0.35235 | 0.36709 |
| 8000 | 0.26660 | 0.34643 |
| 16000 | 0.23016 | 0.34586 |
| 32000 | 0.22834 | 0.34885 |

At the final fit, the mandatory model predicts less than the exact legal CALL value on 56.51% of held-out posterior actor-hand mass. The mean shortfall over all that mass is 0.08189 signed utility; the corresponding target shortfall is 0.00040. This measures a legal-action inconsistency, independently of the whole-game scores.
