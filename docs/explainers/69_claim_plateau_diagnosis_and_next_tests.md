# 69 claims: diagnosing the late plateau and choosing the next runs

17 October 2026. Review of existing results and deployed code; no new training
experiment was started and the active queue was not changed.

The current D2M/D4M/D8M rotation has answered much of its question. Increasing
the update size from 200k to 1M and then 2M–4M sampled own-claim edges helped.
Increasing it again to 8M mostly buys throughput at the present horizon. I
would keep one large-update continuation as the reference and spend the other
compute on tests that distinguish averaging history, optimization, and noisy
targets. Another overnight comparison of 2M, 4M and 8M is unlikely to explain
why progress is slow.

## What the results establish

The [fork results](../experiments/69_claim/2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md)
contain the full histories. Evaluator summaries were refreshed at 12:51 UTC;
these latest single snapshots are context, not a paired ranking:

| Arm | Total sampled edges | Depth-one CALL score | Marginal 95% scoring interval |
| --- | ---: | ---: | --- |
| D2M | 38.00B | 0.09432 | [0.09193, 0.09670] |
| D4M | 40.00B | 0.09140 | [0.08964, 0.09316] |
| D8M | 39.58B | 0.09251 | [0.09074, 0.09428] |

Earlier paired comparisons found D8M and D4M close over many matched points.
D8M took roughly 6.3 training minutes per billion edges, versus 7.7 for D4M
and 10.7 for D2M. These timings exclude O4 and checkpoints. D8M is my default
reference for cost, not an established stronger policy than D4M.

![Published scores across the fork family](../figures/cfr69_plateau_forks.png)

Three comparisons matter more than the latest wiggle:

- **More data between policy updates helped.** At 3B extra edges, D scored
  about 0.115 against C's 0.127, with matched fitting per edge. Later, D2M
  improved on D without adding fitting steps per update.
- **More fitting was not a universal remedy.** D24 matched D at their 11B
  endpoints, despite using 24 rather than 120 regret steps. F's 48 steps
  also did not clearly improve on C's 24 at 200k edges. This weakens the
  simple claim that the network just needs more optimizer steps. It does not
  settle late 8M updates, batch size, optimization noise, or the objective.
- **Lower LR was not a universal remedy either.** L/LF/DL did not produce a
  clear gain, while D10's higher LR eventually helped at 1M. An automatic
  further LR decrease is not the strongest inference from these results.

The score has improved from about 0.131 to about 0.092. There were several
flat stretches followed by further improvement. We have evidence of slow
progress and diminishing returns, not a proven asymptotic floor. Equally,
that history is not a reason to keep every similar continuation running.

All these are scores against the depth-one CALL responder. A stronger
responder could find additional weaknesses, but is not required to test
whether a candidate fixes weaknesses this responder already finds.

## Two corrections to the fitting interpretation

I checked the trainer's current source against the laptop: the SHA-256 hashes
matched for `deep_cfr_plus.py`, `neural_cfr_plus_gpu.py`, `cfr_plus_targets.py`
and `run_cfr_plus_69_sparse_adaptive.py`. The following describes that deployed
path. It is not a full proof of implementation correctness.

**The fit diagnostic and training objective weight errors differently.**
The optimizer minimizes squared error averaged across legal actions within
each row, then across sampled rows. The `e/n` diagnostic sums absolute errors
over legal actions, weighted by visit count. Thus it differs in both L1
versus squared error and the relative weighting of states with many legal
actions. An `e/n` above one says that this particular L1 sum got worse; it
does not establish that the optimized loss or policy got worse. In particular,
the smoother but worsening `e/n` curves cannot rank the current recipes by
themselves.

![Fitting histories, with overlapping continuations retained](../figures/cfr69_overlapping_regret_fit.png)

**The previous “half a pass” statement pooled both players' data.** Each
network gets `120 × 4096 = 491,520` row draws per update. Example current
updates from the trainer:

| Arm, iteration | P1 rows | P2 rows | Draws / retained rows, P1 / P2 |
| --- | ---: | ---: | ---: |
| D2M, 47,500 | 78,572 | 135,914 | 6.26 / 3.62 |
| D4M, 42,500 | 159,264 | 285,978 | 3.09 / 1.72 |
| D8M, 40,517 | 324,421 | 564,659 | 1.52 / 0.87 |

These are examples, not whole-run averages. Sampling is with replacement;
the last row implies roughly 78% and 58% of *visit rows* are drawn at least
once, using `1 - exp(-draws/rows)`. Information-set coverage can be higher
because repeated visits share a target. This is incomplete coverage, but not
evidence that the undrawn data were all wasted: they can affect aggregation,
and a finite minibatch fit need not visit every row to learn its distribution.

The regret buffer clears each player update, is well below its 8M capacity,
and has overwrite checks enabled. Increasing that capacity alone does not
retain more history or solve the current problem. The strategy reservoir is
different: it retains historical strategy rows and is full at 8M per player.

## What could still be limiting progress?

### The published average can hide a change in current learning

The estimated global historical weight of the last 1B edges is only about
3%; half the weight is around 17B edges old. These estimates come from
root/time weights, not a measurement of every information set's effective
average. Nevertheless, they give a reason to expect substantial lag.

The frozen O4 studies tried fitting the *same historical reservoir* with
different weights, step counts and LR schedules. They did not test a recent
window of current policies. Better recent play could therefore coexist with
an almost unchanged published score. Conversely, the current iterate might
be poor and the historical average might be helping. One current-policy
snapshot cannot decide between those possibilities: on 18 claims, the arm
with better current iterates had a worse exact average.

### More roots do not necessarily make each target accurate

In the D8M example, 324k/565k rows cover 217k/385k distinct information sets:
only about 1.5 visits per set. Those counts imply that at least about half
the distinct sets were singletons. Larger updates provide broader coverage
and fewer successive neural projections per edge, but many targets still
depend on one noisy traversal.

The action-value correction is `baseline + sampled * (return - baseline)/p`.
Unit row weights removed one source of extreme influence. They did not remove
large residual corrections inside the labels, their squared contribution to
MSE, or clipping of noisy updates. A small fraction of action errors could
still dominate the fit. This is a plausible mechanism, not a finding from
the existing scalar logs. Q's latest held-out MSE is about 0.055 against 0.920
for predicting zero; that is useful, but does not measure the variance of
the final corrected advantages.

### Fitting can fail in ways that more fixed-LR steps do not repair

The update asks a shared network to reproduce its previous predictions plus
a relatively small, noisy correction. Extra steps may learn more of the
correction, overfit its noise, or disturb predictions at other states.
Constant-LR minibatch noise can also stop accuracy improving with more steps.
This makes batch size and the end of a fit's LR schedule legitimate questions,
even after D24 matched D.

Regret matching cares about relative positive action values, especially near
zero. Raw MSE does not directly measure those policy changes. That objective
mismatch, or noise concentrated in a few labels, is a more credible candidate
for another large improvement than simply doubling all budgets again. We
should measure it before adding a new loss weight that could recreate the
concentration problem unit weights fixed.

## What I would do next

### 1. Retain one reference and inspect current versus recent versus historical play

Use an immutable late D8M checkpoint for the next comparison, with a matched
unchanged continuation. Preserve D2M and D4M checkpoints/logs, but stop spending
equal ongoing compute on all three once the queue change is agreed.

Export its current regret-matched policy alongside O4. During a short ordinary
continuation, also collect a separate strategy reservoir starting empty at
the fork. It receives the same strategy labels and existing path/time weights,
using independent observer RNG. Fit a recent-only O4 from it at +1B, +2B and
+4B edges. This changes the history being fitted while leaving the regret
trajectory alone. Keep the historical O4, and compare both on the same games.
Budget the extra reservoir/fit storage explicitly.

This observer is a practical first test; it has its own neural fitting error.
A later explicit mixture of recent current policies can verify a large win.
Such a mixture must commit once per game or use own-reach posterior component
weights; averaging action probabilities pointwise is a different policy.

If the recent average is substantially better, publication history is an
actionable limit. If it is worse or similar, it has not demonstrated a rescue.
Neither a good nor a bad single current iterate settles this test.

### 2. Do a small frozen regret-fit test before another long fitting fork

Freeze a late checkpoint and the policies/Q used for a player update. Collect
two independent traversal datasets, A for fitting and B for auditing, under
those same frozen policies. Preserve the alternating-update context when
doing the second player's test. Reproduce aggregation and clipping exactly.
Repeat at a few frozen updates, not thousands of training iterations.

Start each fit from identical network and Adam states:

| Fit | Batch | Steps | LR | Question |
| --- | ---: | ---: | --- | --- |
| Reference | 4,096 | 120 | 3e-4 | Current recipe |
| More steps | 4,096 | 480 | 3e-4 | Is optimization cut short? |
| Larger batch | 16,384 | 120 | 3e-4 | Does lower gradient noise help at the same row budget as 480 steps? |

If the fixed-LR traces stall or undo earlier progress, add one 480-step fit
with an explicitly specified final LR decay. Do not simultaneously change
the traversal, loss, architecture and fitting schedule.

Measure before/after loss using the **actual training objective**, on A and B,
plus target-induced policy TV, binned by depth and positive-regret scale. B's
noisy labels do not disappear, but expected differences of squared errors
against the same independent labels cancel their additive noise variance.
This tests movement toward the expected *implemented target*, not toward an
exact counterfactual update; clipping bias remains. Policy TV against noisy
labels does not enjoy that cancellation and is supporting evidence only.

Also record how much squared error sits in the largest 1% of action residuals,
and inspect the associated corrections, inclusion probabilities and states.
Loss concentration is a clue to gradient concentration, not the same quantity.

Interpretation:

- A and B improve with extra fitting: a longer fitting continuation is justified.
- A improves but B does not: more steps mostly fit noise or overfit this sample.
- Larger batches beat equal-draw small batches: optimize the fit's noise/step
  schedule, not just its duration.
- Raw error improves while policy distances do not: investigate the objective
  and low-regret decision regions before buying still more fitting.

None is a substitute for a subsequent policy-quality comparison. The purpose
is to choose that comparison intelligently.

### 3. Use the freed training slots for one fitting and one target-quality test

The practical replacement is **one reference, one selected fitting change,
and one target-quality change**, not three nearly identical root budgets.

For the latter, my first straightforward candidate is full/16/16 rather than
full/8/8 at the same 8M-edge target, with fewer roots. First profile a frozen
late policy and measure corrected-target variability, cost, and retained
records. Adopt the candidate only if it actually gives a useful variance/cost
tradeoff. It will also change visitation and fit coverage, so the continuation
tests the whole allocation recipe, not pure variance in isolation. If suffix
noise dominates in a particular region, repeated independent suffix returns
averaged *before clipping* may be a better targeted intervention.

This is worth revisiting because the unit-weight wide/narrow comparisons were
mostly early, small-update tests. It is not a claim that wider trees always
win. Opponent branching everywhere is not the first choice: it was expensive
without a demonstrated gain in earlier tests.

All continuations should start from the same immutable source. Keep the
recent-average observer common to them, retain historical O4 for comparability,
and score every 1B initially. Review at 2B–4B; do not declare failure merely
because a heavily historical average has barely moved. Extend promising or
inconclusive cases to a common 8B–10B budget. Compare actual edges and full wall
time, use paired games, and confirm a selected winner on fresh evaluation
games. Preserve one control rather than changing the recipe after every wobble.

## What I would defer

Another 16M-edge arm repeats a direction with diminishing evidence of quality
gains. Blind LR reductions, a larger unused regret buffer, and a big network
width sweep also have less diagnostic value than the tests above.

If good target fitting and recent averaging still fail to help, investigate
the cumulative regret dynamics themselves: clipping-induced drift, policy
movement as accumulated positive regrets grow, forgetting/discounting, and
drift at states absent from an update. Changing the regret accumulation rule
is a larger algorithmic intervention than changing Adam LR. Prior 18-claim
teacher-forcing results also warn against assuming that self-referential
targets are automatically the culprit.

The literature supports these distinctions. [Deep CFR](https://proceedings.mlr.press/v97/brown19b.html)
fits a historical reservoir of sampled instantaneous advantages; our
bootstrapped cumulative-conditional targets are a different construction, so
its guarantees do not automatically apply. [VR-MCCFR](https://arxiv.org/abs/1809.03057)
measures the variance of corrected values and shows why a learned baseline
can help. [Discounted regret minimization](https://arxiv.org/abs/1809.04040)
provides evidence for changing regret/history weighting, including a sampled
variant indexed by nodes touched. None establishes that a particular neural
discount, clipping rule, or proposed fork here will converge.

There is no present evidence that a switch to resolving/ReBeL is necessary.
There is also no sound basis for promising 0.01 from longer training alone.
The next useful advance is to establish which of the signal, the fitting, and
the published history is limiting the current policy.

## Evidence and reproduction

- Refreshed summaries: [seat scores, 17 October](../data/cfr69_plateau_seat_scores_review_20261017.json).
- [Plateau-fork data and paired comparisons](../data/cfr69_plateau_forks_20261016.json).
- [Prior frozen O4 schedule study](../experiments/69_claim/2026-10-16_01-56-12_69_claim_o4_fit_schedule_sweep.md).
- [Earlier target-noise/history/objective plan](../experiments/69_claim/2026-10-16_18-12-13_69_claim_average_history_target_noise_and_regret_objective.md).
- Code: `DeepCFRPlusTrainer._train_model`, `_regret_group_fit_metrics`,
  `_aggregate_regret_targets`, `GPUDeepCFRPlusTraverser`, and
  `scripts/run_cfr_plus_69_sparse_adaptive.py`.
