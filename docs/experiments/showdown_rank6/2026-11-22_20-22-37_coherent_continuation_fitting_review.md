# Coherent continuation learning: fitting regression review

22 November 2026. Follow-up to the [richer-teacher recipe](2026-11-22_12-35-00_coherent_continuation_recipe_screen.md).

## Findings

The apparent large fitting regression is mainly a comparison of **different
test sets**. On identical saved inputs and targets, cycle21 is slightly better
than cycle17. However, the audit also found a substantial, pre-existing
**difference between the payoff values used for fitting and search**. A small
controlled fitting experiment improves held-out errors when those are aligned.
This is not yet evidence of a stronger played policy.

The model here is a learned table of69 actor-relative246×246 payoff matrices,
plus an exact CALL option at artificial leaves. It is not an MLP.

![Matched test-set comparison and fitting-objective experiment](../../figures/pbs_matrix_fit_review_20261122.png)

## 1. What went backwards on the graph?

Fresh held-out error after fitting rose from0.22970 at cycle18 to0.27439 at
cycle21. Those are different positions, ranges and targets. Freezing each
dataset and evaluating the saved models gives:

| Fixed test inputs and targets | Positions | Cycle17 model | Cycle21 model |
|---|---:|---:|---:|
| Original test set | 207 | 0.26028 | 0.25918 |
| Cycle18 fresh/refreshed set | 825 | 0.23294 | 0.22582 |
| Cycle19 fresh/refreshed set | 804 | 0.24572 | 0.24650 |
| Cycle20 fresh/refreshed set | 797 | 0.28076 | 0.27232 |
| Cycle21 fresh/refreshed set | 830 | 0.28262 | 0.27439 |

All numbers are posterior-weighted RMSE in signed utility units. Cycle19's
set has a tiny regression; the others improve. Thus the latest model has not
suffered the roughly0.045 regression suggested by connecting fresh-set points.
The old frozen model also finds the newer sets harder.

This is more than a different mixture of claim bands. For the unchanged
cycle17 model, errors rise within most claim bands too. On newly collected
inputs, error is0.2442 on cycle18's set versus0.3178 on cycle21's set; refreshed
older inputs change from0.2221 to0.2434. This establishes a change in the
prediction problem, not whether the newly encountered positions are more
valuable for learning or whether their targets are better.

The dashboard now pairs **before/after fitting on the same fresh set**, instead
of drawing a continuous fresh-set learning curve. It retains the original
fixed-test line and marks the teacher change at cycle18.

## 2. A real fitting mismatch

Production fitting calls `ChoiceMatrixValue.predict(..., bounded=False)`.
Search uses `prepare()`, which clamps each learned payoff into[−1,+1].
The actor's CALL/continue choice can consequently differ too. This is not just
clipping the final scalar prediction: individual matrix entries are clipped
before taking expectations over compatible hands.

At cycle21, **36.10% of compatible payoff entries** are outside[−1,+1] before
clipping; extremes are approximately−21.18 and+12.73. Cycle17 already had
36.03% outside, so this was not introduced by the richer teachers. Played
payoffs remain bounded; this finding does not invalidate earlier D1 scores.

On cycle21's held-out set, raw fitting predictions and deployed predictions
differ by **0.13637 posterior-weighted RMSE**. Optimizing the raw predictions
therefore need not optimize the values used by search. The raw objective was
a surrogate; it should not be treated as the deployed model's fitting loss.

### Controlled GPU comparison

Freeze cycle21's model,47,201 replay inputs and Adam state. Both arms use the
same train/history-held-out split, minibatch sequence, half-fresh/half-replay
sampling, half-uniform/half-posterior hand weights, learning rate0.003,
ridge0.001 and4,000 additional updates. No new labels or games are generated.

- **Existing:** continue fitting unconstrained raw payoff matrices.
- **Projected:** initially replace each raw payoff by its deployed clipped
  value, then project back into[−1,+1] after every Adam step. This is projected
  optimization, not differentiation through a hard clamp with dead gradients.

Both arms' initial deployed payoff matrices and reported errors are identical.
Adam moments are retained in both; the projected arm also bounds the parameter
values on which ridge is computed. This tests that concrete projected recipe,
not every possible bounded parameterization.

| Posterior-weighted RMSE | Before either fit | Existing, +4k updates | Projected, +4k updates |
|---|---:|---:|---:|
| Training replay | 0.19431 | 0.19313 | **0.15652** |
| All held-out replay | 0.24823 | 0.24805 | **0.22988** |
| Latest fresh held-out | 0.27439 | 0.26893 | **0.23910** |
| Original fixed test | 0.25918 | 0.25525 | **0.24340** |

Compared with equal extra fitting under the old method, projected fitting
reduces fresh error by11.1% and all-held-out error by7.3%. The improvement is
visible at250,1,000 and2,000 updates too. This is one matched saved-data
experiment, not a repeated-learning or playing-strength result. No D1 score
has been obtained for either diagnostic output.

The two fits took23.8s and18.3s after setup. These timings are not a batch-speed
benchmark. The production worker was preserved in memory at20:24:11 UTC and
resumed at20:25:07, with a watchdog and `finally` resumption. Its unfinished
cycle22 labels and optimizer state were not changed.

## 3. Other methodological limitations

1. **Replay mixes teacher generations.** After four new cycles,68.76% of
   replay still has older target conventions/budgets. Because half of each
   minibatch comes from new labels, those old rows contribute about34% of
   sampled examples, rather than69%. Refreshed targets on the same inputs
   differ by about0.023 posterior RMSE and0.056–0.064 uniform RMSE. This is a
   measured source of target drift, not proof that replay must be discarded.
2. **The logged metric differs from the optimized objective.** Fitting uses
   Huber loss with half uniform hand weight; the graph reports only
   posterior-weighted RMSE. Many hands have zero own reach, and the relative
   frontier completion changes their targets substantially. A fit can improve
   its mixed objective without improving the plotted metric.
3. **A restricted model remains restricted.** One fixed matrix per last claim,
   plus CALL, cannot represent every future strategic adaptation to ranges.
   More teacher edges do not increase that representational capacity.
4. **No compatible joint deal:**0.5–1.7% of these fresh held-out inputs have
   zero joint posterior mass. They have meaningful counterfactual supervision
   but contribute zero to the current posterior-error average. The audit
   reproduces this existing definition for comparison. Future metric versions
   should report positive-joint inputs separately and keep counterfactual
   errors, rather than silently treating these as perfect predictions.
5. **Teacher cost rose without a demonstrated strength gain.** New label
   collection takes roughly51–52minutes per cycle versus about21minutes in
   the previous recipe. A small restricted-game residual does not certify
   leaf accuracy or full-game improvement. The latest completed D1 gaps are
   **4.85pp [3.19,6.51]** at cycle18 and **5.08pp [3.46,6.69]** at cycle20,
   with128 trajectories per seat. These are95% sampling intervals, excluding
   attacker limitations and selection effects. The richer recipe has not yet
   demonstrated a strength improvement.

## 4. Implementation checks and scope

- The active model, learner, batched-teacher and frontier-engine source hashes
  match local source. No inadvertent older sync was found.
- Fourteen existing focused checks pass: teacher reset/mixed-root legality,
  relative-frontier support parity, fitting-data cache parity and memory
  optimization parity. The harmless local pytest-cache permission warning
  does not affect their results.
- Saved models/targets are finite; conditional targets remain bounded. Both
  heads preserve posterior zero sum on the audited inputs. GPU step-zero
  metrics reproduce the saved production metrics and independent CPU audit.
- Model and optimizer restoration is intact. Replay is keyed by inputs, and
  train/validation membership is grouped by public history.
- This is a targeted review, not a proof that all solver/model approximations
  are exact. No new whole-game evaluation was run during this review.

## Recommendation and current state

**Prioritize the projected fitting candidate's own-D1 check before spending
more on teacher trees or multiplying fitting steps under the old objective.**
The saved-data improvement is substantial and cheap; whether it improves
policy strength remains the next test. Keep comparable fixed test sets and
same-set before/after errors visible.

The indefinite production run remains on its existing recipe, resumed and
verified advancing through cycle22. The two diagnostic models are separate;
neither replaced the live learner. No artifacts were deleted.

Evidence on VM61054688, under
`artifacts/pbs_sog_learning_lab_20261121/matrix_fit_review_20261122/`:

- `audit.json`: five saved models on five fixed held-out datasets, grouped
  errors, clipping statistics, target changes and replay composition.
- `fit_objective.json`: matched GPU fitting curves and pause/resume receipts.
- `raw_existing.pt`, `projected_payoff.pt`: isolated diagnostic outputs.

Compact JSON evidence is also on the laptop in
`artifacts/pbs_matrix_fit_review_20261122/`. Reproduction scripts are
`audit_pbs_matrix_fit_20261122.py`,
`check_pbs_matrix_fit_objective_20261122.py` and
`report_pbs_matrix_fit_review_20261122.py` under`scripts/`.

### 23 November: first playing-strength comparison completed

The [opening/fitting study](2026-11-22_22-59-05_opening_scale_and_fitting_idea_study.md#completed-comparisons-23-november)
scores both saved matched candidates. Holding the4k opening budget fixed,
projected fitting gives3.757% own-D1 gap versus5.419% for existing fitting;
the paired reduction1.663pp[-1.908,5.234] is inconclusive at64 trajectories per
seat. Projected fitting plus64k opening expansion gives1.273%, with a positive
nominal paired gain over the existing4k reference. See that report for the
individual win rates, intervals, behavior and selection caveat. This supports
further testing; it does not yet establish that repeated projected learning
will outperform the current loop. Production remains unchanged and resumed.
