# 5v5: round 49 search-budget comparison

## Question

Does more local CFR+ computation improve play with exactly the same learned
value network? Test 1,024, 2,048 and 4,096 updates before changing the solver,
leaf refresh frequency or numerical batching.

## Protocol

- Freeze `artifacts/pbs55_weighted_overnight_20261107/round0049.pt`.
  It was saved at approximately 16:03 UTC. Round 50 had already begun when the
  safe pause was requested; let it save too, but evaluate **round 49** throughout.
- Use the bounded 616-input value network and specialised alternating CFR+
  solver. Depth two at every block; no policy initialisation from the opponent.
- Opponent: frozen **74k hybrid**, in both seats. These are head-to-head scores,
  not exploitability measurements.
- **128 independent public trajectories per seat per budget.** Integrate legal
  private-hand pairs with their deal/blocker weights along each trajectory.
- Same random streams across budgets. At every block draw an iterate with
  `P(t) = 2t / [T(T+1)]`, then sample actions from that iterate's strategy.
  Shared inverse-CDF uniforms preserve the correct marginal law for each T.
- Retain the existing numerical batch of eight. No changes to CFR updates,
  current-range leaf inputs, refresh frequency or solver semantics.
- Reuse the independently fitted action-control coefficients unchanged. Report
  absolute win rates and paired changes, with 95% trajectory-sampling CIs.
  Compute paired differences before their variance; combine independent seats
  for the balanced score. Do not select or stop arms on intermediate scores.

This is a small screen: it can detect a substantial search-budget effect, but
may leave smaller differences unresolved. A network's apparent benefit from
longer search is not a guarantee that further training will improve it.

## Execution and timing

Research VM 58333403 only. Training pauses at a saved round boundary and stays
paused after the comparison. The separate original hybrid training continues.

Estimated evaluation time from earlier production matches: roughly 1.5, 3.5
and 7 minutes, respectively; about **12–15 minutes total**, plus preparation
and the wait for training to save. These are estimates, not time-based cutoffs.

Output: `artifacts/pbs55_search_budget_round49_20261107`.
Runner: `scripts/run_pbs55_search_budget_comparison.py`.
Dashboard: [18810](http://localhost:18810), “Round 49: longer search”.
Raw scores, controls, seeds, model hash and completed-arm results are retained;
the runner can resume completed arms without evaluating them again.

## Results

Research paused safely at **16:13:28 UTC**, after saving round50: 71,938 targets
and 50 accepted fits. Round49 remains the comparison input. The 4-trajectory
GPU smoke (8/16/32 updates) completed; the production 1,024-update evaluation
was verified advancing at 16:14 UTC. Each completed budget appears on the
dashboard immediately.

Verification: 26 CPU tests passed, covering the solver, weighted learning and
paired-statistic calculations. The dashboard renders both live progress and
a three-budget completion fixture without JavaScript errors.

### Completed at 16:28 UTC

All budgets completed at the planned 128 trajectories per seat. Evaluation
took **14.34 minutes** total. Research training remains paused.

| CFR+ updates | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] | Minutes |
|---:|---:|---:|---:|---:|
| 1,024 | 51.90% [50.21, 53.59] | 43.05% [40.36, 45.73] | 47.47% [45.89, 49.06] | 2.07 |
| 2,048 | 49.81% [48.14, 51.49] | 45.16% [43.58, 46.73] | 47.49% [46.34, 48.63] | 4.08 |
| 4,096 | 49.48% [48.02, 50.93] | 45.12% [43.34, 46.90] | 47.30% [46.15, 48.45] | 8.20 |

Paired changes, larger budget minus smaller, in **percentage points**:

| Comparison | P1 change [95% CI] | P2 change [95% CI] | Balanced change [95% CI] |
|---|---:|---:|---:|
| 2,048 − 1,024 | −2.08 [−4.26, +0.09] | +2.11 [−0.79, +5.01] | +0.01 [−1.80, +1.83] |
| 4,096 − 1,024 | −2.42 [−4.29, −0.56] | +2.08 [−0.77, +4.93] | −0.17 [−1.88, +1.53] |
| 4,096 − 2,048 | −0.34 [−2.25, +1.57] | −0.04 [−2.30, +2.23] | −0.19 [−1.67, +1.30] |

Interpretation:

- There is **no established balanced improvement** from longer search on this
  network. The screen remains compatible with moderate improvements or losses;
  it is not evidence of exact equivalence between budgets.
- P1 declines at 4,096 versus 1,024 with a nominal paired interval below zero.
  This is a meaningful warning, although these are several exploratory
  comparisons rather than a multiplicity-adjusted confirmation.
- P2's point estimate improves by about two points, but its paired interval
  still includes zero. The two seats' changes may cancel in balanced play.
- None of these budgets establishes parity with the frozen hybrid in balanced
  matches. These tests do not measure distance to equilibrium.
- More CFR+ updates solve the network-defined local game more thoroughly;
  neither approximate leaf values nor head-to-head play against a particular
  opponent guarantee monotonic improvement. The current data do not identify
  whether value error or another search/deployment effect explains the pattern.

A targeted precision extension could compare only 1,024 and 4,096 at 512
trajectories per seat each, retaining the original 128 and adding independent
128-trajectory pools. At unchanged variance this would halve the paired CI
width (balanced half-width approximately 0.85pp). Measured runtime extrapolates
to about **31 additional minutes**. This is a possible follow-up, **not queued**.

Evidence: [saved dashboard results](../../data/pbs55_search_budget_round49_20261107.json).
Frozen network SHA-256:
`e6aae3816cda4a021e48e729055b3b49792f5a94847de743151a5512c4e32200`.

## Follow-up scope

### Shorter-search extension, 7 November

At the user's request, add **128, 256 and 512 updates**, retaining the same
round49 network, seed, numerical batches, frozen hybrid opponent, control
coefficients and 128 trajectories per seat. Reuse the completed 1,024–4,096
results after checking the model hash and evaluation configuration. The
dashboard displays all six budgets with logarithmically spaced update counts.

Output: `artifacts/pbs55_search_budget_round49_extended_20261107`.
Launched at approximately 16:41 UTC. Estimated additional GPU time: 2–4 minutes.
This broadens the compute curve; it does not tighten the original high-budget
intervals. Research training remains paused afterward.

**Completed at 16:43:37 UTC; additional evaluation time 111 seconds.**

![Round49 search-budget curve, with 95% sampling intervals](../../figures/pbs55_round49_search_budget_20261107.png)

| CFR+ updates | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] | Seconds |
|---:|---:|---:|---:|---:|
| 128 | 52.00% [50.53, 53.47] | 38.50% [35.95, 41.04] | 45.25% [43.78, 46.72] | 18.4 |
| 256 | 49.99% [48.25, 51.72] | 35.54% [32.60, 38.49] | 42.77% [41.06, 44.47] | 30.8 |
| 512 | 50.04% [48.32, 51.76] | 35.86% [32.80, 38.92] | 42.95% [41.20, 44.71] | 61.9 |
| 1,024 | 51.90% [50.21, 53.59] | 43.05% [40.36, 45.73] | 47.47% [45.89, 49.06] | 124.1 |
| 2,048 | 49.81% [48.14, 51.49] | 45.16% [43.58, 46.73] | 47.49% [46.34, 48.63] | 244.7 |
| 4,096 | 49.48% [48.02, 50.93] | 45.12% [43.34, 46.90] | 47.30% [46.15, 48.45] | 491.7 |

Selected paired balanced changes:

| Comparison | Change in percentage points [95% CI] |
|---|---:|
| 256 − 128 | −2.48 [−4.00, −0.96] |
| 512 − 256 | +0.18 [−1.41, +1.78] |
| 1,024 − 512 | **+4.52 [+2.63, +6.41]** |
| 2,048 − 1,024 | +0.01 [−1.80, +1.83] |
| 4,096 − 2,048 | −0.19 [−1.67, +1.30] |

The low-budget extension strengthens the evidence that search computation
matters: the 512-to-1,024 improvement is substantial, largely driven by P2.
It also reveals nonmonotonic behaviour at lower budgets; a smooth improving
curve would be a poor description of these estimates. The cause remains open.
Changing iterates can change both the actions played and beliefs handed to
later blocks, while the neural leaves approximate continuation values. This
is a different setting from observing a single full-game CFR average approach
equilibrium. No claim is made here that the observed dip diagnoses a specific
implementation issue or proves one absent.

The sample count is enough to identify this large jump but insufficient to
rank the high budgets precisely. Sampling only 128 trajectories does not itself
bias the larger search budgets: sampling from their linear iterate distributions
is still valid, without enumerating every iterate. Its uncertainty is reflected
in the trajectory CIs. These nominal intervals are exploratory across several
budget comparisons and one network/opponent pair.

Evidence: [six-budget results](../../data/pbs55_search_budget_round49_extended_20261107.json).
The existing long-budget results were reused, not rerun. No precision extension
or solver modification had been launched at the end of that screen.

### Fourfold trajectory extension

The user subsequently requested four times as many trajectories, added to the
existing results. Target: **512 trajectories per seat at every budget**, retaining
the original128 and adding three independent pools of128. All six budgets remain
128/256/512/1,024/2,048/4,096; round49, opponent74k and numerical batch8 stay fixed.

Each new pool shares its random streams across budgets. Pool seeds use offsets
of10,000,019 from the original seed, avoiding the evaluator's1,000,003 seat offset
so that different pools/seats do not accidentally share a stream. Original
observations are copied without recomputation. Scores and controls are
concatenated and confidence intervals recomputed from those observations;
interval endpoints are not averaged.

The dashboard shows each budget's current sample count. While counts differ,
paired comparisons use only pools completed for **both** budgets, with the
matched count displayed. Every completed pool is saved and reused on restart.
All18 additional pool/budget jobs finish regardless of intermediate scores.
Research training stays paused afterward.

Estimated new evaluation time: **49–50 minutes**, from three times the measured
six-budget total. At similar variance, the final CI widths should halve.
This is an exploratory extension prompted by the initial screen; it is not an
independent preregistered confirmation, and nominal CIs remain labelled as such.

Output: `artifacts/pbs55_search_budget_round49_precision_20261107`.
Runner: `scripts/run_pbs55_search_budget_precision.py`.
Tmux: `pbs55_budget_precision_round49`. Dashboard18810 retains the same panel.
Nine CPU tests passed, including pooled variance, unequal completion counts,
raw-data preservation and stream-collision checks; dashboard rendering passed.
Launched at17:06 UTC; the first fresh128-update pool was verified advancing.

#### Interim review, 17:42 UTC

Sixteen of18 added pools completed. Budgets128–1,024 now have512 trajectories
per seat;2,048 and4,096 still have384 and are finishing their last pools.
The following are interim estimates, not the final fourfold extension.

| Updates | Trajectories/seat | P1 win | P2 win | Balanced win [95% CI] |
|---:|---:|---:|---:|---:|
| 128 | 512 | 51.37% | 38.76% | 45.07% [44.27,45.86] |
| 256 | 512 | 50.87% | 35.90% | 43.38% [42.49,44.28] |
| 512 | 512 | 50.50% | 34.94% | 42.72% [41.79,43.65] |
| 1,024 | 512 | 50.95% | 42.26% | 46.61% [45.77,47.44] |
| 2,048 | 384 | 50.53% | 44.99% | 47.76% [46.98,48.54] |
| 4,096 | 384 | 49.69% | 46.41% | 48.05% [47.37,48.72] |

Important paired comparisons:

- **512→1,024**,512 matched trajectories/seat: P2+7.32pp[+5.58,+9.07];
  balanced+3.89pp[+2.83,+4.95]. This is a substantial search-budget effect.
- **1,024→4,096**,384 matched trajectories/seat: P1−2.07pp[−3.42,−0.71],
  P2+3.82pp[+2.23,+5.40], balanced+0.87pp[−0.17,+1.92]. These comparisons use
  the same384 observations in both arms, so they need not equal differences
  between the unequal-count absolute estimates in the table above.
- **128→512**,512 matched trajectories/seat: balanced−2.35pp[−3.38,−1.31].
  The low-budget dip remains after quadrupling the sample count.

This softens the initial high-budget plateau interpretation. P2 continues to
benefit from longer search; a P1 decline against this particular opponent
offsets part of the gain. The balanced benefit above1,024 remains unresolved
at the matched384 sample size. A loss against hybrid74k is not by itself an
increase in exploitability.

The dip is a useful diagnostic of finite-budget behaviour. Neural leaves depend
on the evolving ranges, and this network was trained with predominantly longer
searches. Finite-solve transients, changed belief/continuation distributions and
value approximation are plausible explanations; this evaluation does not
separate them or establish a coding error. The practical implication is that
search-speed work can buy meaningful P2 strength, while both seats must remain
visible when assessing a recipe. No additional work or schedule change was
made during this review; the final planned pools continue.

Evidence: [precision interim results](../../data/pbs55_search_budget_round49_precision_interim_20261107.json).

Discuss the results before implementing the separate optimisation experiment:
batch tuning, reuse of valid intermediates, less frequent neural leaf refresh,
and a possible CFR-AVG formulation. This comparison changes only search budget.

### Final precision results, 17:53 UTC

All six budgets finished at **512 trajectories per seat**. The extension cost
47.15 GPU minutes, retaining the original128 observations in every arm.

![Final round49 compute curve, 512 trajectories per seat](../../figures/pbs55_round49_search_budget_precision_20261107.png)

| Updates | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] |
|---:|---:|---:|---:|
| 128 | 51.374% [50.499,52.250] | 38.758% [37.429,40.087] | 45.066% [44.271,45.862] |
| 256 | 50.867% [49.902,51.833] | 35.897% [34.390,37.404] | 43.382% [42.487,44.277] |
| 512 | 50.500% [49.568,51.431] | 34.939% [33.333,36.545] | 42.719% [41.791,43.647] |
| 1,024 | 50.950% [49.925,51.975] | 42.263% [40.941,43.586] | 46.607% [45.770,47.443] |
| 2,048 | 50.368% [49.348,51.387] | 44.495% [43.522,45.467] | 47.431% [46.727,48.136] |
| 4,096 | 49.742% [48.906,50.578] | 46.198% [45.386,47.010] | 47.970% [47.387,48.553] |

At the final matched sample size, 4096 minus1024 is **+1.363pp balanced**
[+0.467,+2.260], consisting of P1−1.208pp[−2.377,−0.039] and
P2+3.935pp[+2.576,+5.294]. Thus the balanced gain is now supported by the nominal
paired interval; the seat tradeoff remains. This supersedes the interim
unresolved comparison above, while retaining its exploratory/multiple-comparison
caveats. Full4096 evaluation time was31.62min, versus8.05min at1024.

Evidence: [final precision results](../../data/pbs55_search_budget_round49_precision_20261107.json).
The user subsequently approved the
[neural-refresh speed/strength test](2026-11-07_18-46-00_5v5_round49_neural_leaf_refresh.md).
