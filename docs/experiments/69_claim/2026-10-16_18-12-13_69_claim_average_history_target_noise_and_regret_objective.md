# 69 claims: average history, regret-target noise and the fitting objective

**Status: proposed; no experiments in this document have run.** Written 16 October 2026. This is a staged implementation plan, not a request to interrupt the current D, D24, D10 and D2M continuations. Start with small diagnostics; run a training intervention only when its diagnostic gives a reason to do so.

## Purpose

We want a recipe that continues improving beyond the current depth-one CALL score of about 0.106. Reaching 0.05 would be a substantial improvement; 0.01 is a longer-term ambition, not a prediction.

Unit regret weights produced a large improvement without more traversal or fitting. They changed which records dominated the neural objective. This suggests looking beyond another learning-rate or fitting-step sweep:

1. **Average history:** are better recent policies being diluted by the historical average?
2. **Target noise:** are we collecting many noisy decisions instead of enough accurate decisions?
3. **Fitting objective:** does raw cumulative-regret MSE allocate effort to the wrong states?

These questions are separate. A better average can improve the published policy without improving the regret trajectory. Lower target variance need not improve a biased update. A smaller regression loss need not produce a better strategy. The eventual criterion for every intervention is policy quality at matched work and wall time.

## Evidence motivating the tests

The [plateau-fork results](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md) contain the full curves and paired comparisons. The following is a dated summary, not a live table.

At approximately **12.5B total own-claim edges**, the 16 October afternoon scores were:

| Arm | Target edges/update | Regret steps/player | Regret LR | Depth-one score, marginal 95% scoring interval |
| --- | ---: | ---: | ---: | ---: |
| D | 1M | 120 | 3e-4 | 0.1093 ± 0.0019 |
| D24 | 1M | 24 | 3e-4 | 0.1083 ± 0.0019 |
| D10 | 1M | 120 | 1e-3 | 0.1091 ± 0.0018 |
| D2M | 2M | 120 | 3e-4 | 0.1057 ± 0.0017 |

The later 13B points were D24 0.1092, D10 0.1067 and D2M 0.1058. These are one training seed, with correlated histories. Scoring intervals do not measure training-seed uncertainty. Use paired game results, not overlap of marginal intervals, to assess differences.

The defensible conclusions are:

- Larger updates remain promising, even at matched edges.
- Five times more regret fitting has not produced a corresponding gain. D24 is a strong cheap comparison, not proof that fitting never matters.
- Higher LR remains competitive. Do not assume that another LR decrease is the missing ingredient.
- Several curves resumed improving after a slow stretch. A few flat snapshots do not establish an asymptotic floor.
- Depth-one CALL is a restricted responder. Its expected score is a lower bound on exact exploitability, with additional sampling uncertainty in the measured score. We have not established that exact exploitability is 0.2–0.3, or any fixed multiple of this score.

### What has already been tested

- The [frozen average-weight study](2026-10-16_00-44-33_69_claim_average_weights_and_plateau.md) and [O4 schedule sweep](2026-10-16_01-56-12_69_claim_o4_fit_schedule_sweep.md) did not demonstrate a large improvement from refitting the same historical reservoir differently. This does not settle which history should be averaged.
- The [18-claim teacher-forcing experiment](../18_claim/2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md) made policies worse when network targets came from a shadow regret table. Bootstrapping is not an established explanation for the present slowdown.
- The [18-claim clipping experiment](../18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md) favoured aggregate-then-clip over fitting signed targets and clipping on read. Repeating that change at 69 claims is not the first test here.
- Current regret records fit comfortably within capacity. The regret buffer is cleared per player update; enlarging its 8M capacity would not improve retention across iterations.

## Shared protocol

### Source and controls

Choose **one immutable late checkpoint** from the existing D family when implementation starts. Prefer a completed D2M checkpoint if it is available; otherwise use a completed D checkpoint. Record the exact source, hash, iteration, actual cumulative edges, recipe, Q state and optimizer state. Never read a rolling checkpoint while it is being replaced, and never overwrite the source.

All frozen comparisons use identical source states and data. A later training comparison uses a newly run unchanged continuation from that source. Existing curves provide context, but cannot replace a matched control when source, averaging or fitting settings differ.

Preserve unit regret weights, cumulative conditional targets, full/8/8 own expansion, recursive Q256, adaptive traversal microbatching and the existing numerical precision unless a test explicitly changes one. Keep Q fitting every **100M intended edges**, not elapsed minutes. Preserve O4 settings initially: warm start from the online strategy model and optimizer, 5,000 steps/player, batch 16,384, cosine LR 1e-3 to 1e-5. It is not a warm start from the previous O4 publication.

### Evaluation

- Reuse the current depth-one CALL evaluator and score convention. Store both seat values as well as their combined score.
- Screen candidates on the same indexed deals/random streams; calculate paired candidate-minus-control intervals using the evaluator's actual independent sampling unit. Do not pretend correlated constituent trajectories are independent.
- Start frozen policy screens at 20,000 games/seat. This is a starting budget, not a guaranteed precision. Report an inconclusive result if the paired interval is too wide.
- Select on the screen, then confirm promising candidates on fresh evaluation seeds. Do not call the best of many overlapping estimates a winner.
- Where affordable, retain head-to-head versus J and the source policy as secondary checks. Improvement against J is not an exploitability guarantee.
- Use no new expensive best-response method for this study. The point is to improve the same benchmark, not move its ceiling.

### Work and retention

Track actual own-claim edges, nominal edges, roots by player, network steps and row draws, traversal/fitting/O4 seconds, total wall time, and additional diagnostic work. Repeated continuations and discarded samples count as work. An own-edge comparison alone is insufficient if an intervention adds substantial opponent expansion or inference.

Keep small policies, manifests, metrics and evaluation outputs. Reuse a frozen input rather than making one multi-GB copy per arm. Use bounded diagnostic samples and one rolling checkpoint per active continuation. Check available disk and VRAM before adding work; do not delete existing runs or change the active queue without approval.

## Experiment 1 — Is the historical average hiding better recent policies?

### Why this is unresolved

The GPU insertion path currently gives a strategy row weight proportional to:

```text
iteration weight / sampled own-action path probability
```

There is no division by that iteration's root count in this path. More roots therefore increase the expected contribution of that iteration to the accumulated strategy data. The inverse path correction has a different purpose from root normalization.

Consequently, changing edges/update can change both regret learning and effective historical averaging. This is not automatically a bug: an alternative temporal weighting can be intentional and useful. It does mean that “linear iteration weighting” is not a complete description when roots vary, and that D's gains cannot yet be attributed entirely to target variance.

### 1A. Trace the actual averaging measure

Trace the deployed path from root allocation through strategy insertion, reservoir sampling and O4 fitting. Verify this against the local code rather than assuming deployment parity.

Document which traversal pass supplies each player's strategy records. For a desired per-iteration average, the relevant normalization is the number of roots in the **pass generating those records**, not blindly the roots allocated to the player whose network is fitted. Derive the remaining chance/reach factors before proposing a correction.

Add a small synthetic check: duplicate one iteration's sampling effort while keeping its policy fixed. Under the proposed per-iteration normalization, its expected contribution should remain unchanged; under the current weighting it should increase with sampling effort. Test expectation over sampling seeds, not bitwise identity of reservoirs.

Do not remove inverse-path weights as part of this check. Do not change production averaging yet.

**Deliverable:** a short derivation and a test identifying the current measure and any proposed alternative. Report how much of the history can actually be reconstructed from stored metadata.

### 1B. Compare historical, current and recent policies

First inventory what exists. The current runner's iteration-cadence snapshot path can omit `publish_current` and `publish_online`. O4 snapshots alone cannot reconstruct historical current policies. A latest resumable checkpoint can export its current policy, but cannot recover all previous ones.

Score:

| Candidate | What it tests |
| --- | --- |
| H: existing historical O4 | Published-policy baseline; reuse completed evaluations |
| C: current regret-matched policy from the frozen checkpoint | Whether the current iterate is already better; not a complete averaging test |
| R: recent-current-policy mixture | Whether averaging only recent iterates improves on H |

For R, use available **current-policy** snapshots from one trajectory, ideally 5–10 evenly spaced snapshots over a predeclared recent window. A default prospective window is 1B nominal edges, sampled every 0.1B. If these snapshots do not exist, collect them prospectively from an already approved continuation; do not start a replacement long run just to fabricate missing history. Capture H and C at the same end point.

Use an equal-weight, once-per-game commitment mixture as the first explicit candidate. This is a defined recent-window strategy, not the exact average of every intervening iterate. If the evaluator requires behavioral action probabilities, component weights must be updated by that player's own action likelihoods along the public history. A pointwise mean of component probabilities is generally a different strategy.

For player i, the behavioral mixture at an information set uses weights proportional to `component prior × own reach under component i`. Chance and the other player's strategy are not extra component-specific own-reach factors. Validate the wrapper against a tiny enumerated game and check zero-own-reach fallback handling. Opponent-hand beliefs and mixture-component beliefs must remain consistent in the responder.

If evaluating a snapshot mixture is too expensive, first report that cost. A separately fitted recent-data average is a fallback, but introduces fitting error and must not be labelled an exact mixture. Do not infer record age from `iteration/path_probability`; combined weights do not uniquely encode age. Do not subtract two independently sampled reservoirs to obtain recent data.

### Interpretation and next action

| Result | Meaning and action |
| --- | --- |
| R convincingly beats H | Historical weighting is actionable. Confirm over another window before testing a recent/discounted average in production. |
| C beats H, but R does not | One good current snapshot is not enough; possible oscillation or window sensitivity. |
| R and H are close | Averaging history is not a large demonstrated lever at this source. Prioritize Experiment 2. |
| R is worse | Recent iterates alone do not supply a simple rescue. Keep historical averaging. |

The root-normalization audit and the recent-window test answer different questions. Do not change both simultaneously and claim to have isolated either one.

**Plot:** H/C/R scores with intervals, paired differences versus H, and prospective recent/current/historical scores over the collection window. Use a logarithmic score axis only for positive values; never silently clip a confidence interval crossing zero.

## Experiment 2 — Do we need more accurate targets rather than more fresh states?

### Hypothesis

Larger updates collect more rows, but may not average many independent returns at the same information set. One recent D24 update contained approximately 40k rows/34.5k unique information sets for player 1 and 70k/62.2k for player 2. These are one iteration's counts, not the fraction of singleton groups. Measure the actual multiplicity distribution.

Many targets may still be approximately:

```text
clip(old network prediction + one noisy advantage estimate)
```

Clipping a noisy quantity can introduce positive bias near zero. A Q baseline reduces variance only to the extent that its residual corrections are small in the actual recursive estimator. Held-out Q MSE alone does not establish this.

### 2A. Frozen estimator audit

Freeze regret policies, Q and all sampling rules. Never train them during the audit. Capture a bounded set of visited nodes with both hands, public history, actor/traverser, legal actions, old regrets, sampling probabilities and the state needed to restart the suffix correctly.

Begin with 64 nodes and eight independent suffix repetitions. Profile cost before expanding, with a default upper target of 512 nodes and 32 repetitions. Sample across player, depth, action count and old-positive-regret scale. Keep ordinary visitation-weighted summaries as well as equal-bin summaries. State clearly that these are sampled nodes, not an enumeration or a representative sample of all 69-claim information sets.

For each node, record the **actual corrected action estimates and advantages entering the regret target**, not only Q predictions. Include:

- Q baseline, inclusion probability and sampled residual correction per legal action;
- variance of corrected advantages, including the subtraction of the policy-weighted node value;
- median, 90th and 99th percentiles of correction magnitude; fraction of empirical squared correction mass contributed by the largest 1%;
- frequency of clipping, positive-regret sign changes and resulting policy TV changes;
- within-iteration visit multiplicities and raw versus aggregated targets.

Use independent repeat groups to compare single-estimate targets with means of 2 and 4 estimates before clipping. The difference between mean clipped targets and clipping the repeat mean is a **finite-sample Jensen-gap diagnostic**, not an exact estimate of bias relative to true counterfactual regret. Use independent groups or a larger held-out reference when measuring error against a sample mean; do not score estimates against a reference containing those same samples without accounting for it.

Holding both hands fixed isolates continuation/action-sampling variability. It does **not** measure the full hidden-hand component of information-set uncertainty. Resampling opponent hands at a late history requires the correct conditional distribution, not uniform compatible hands. Leave that component explicitly unresolved unless a validated belief sampler is available.

### 2B. Choose one variance-reduction intervention

Select **one**, based on the audit:

- **Repeated suffixes:** average 2 or 4 independent continuations before forming/clipping the target at selected nodes, spending fewer fresh roots to maintain work.
- **Selective extra expansion:** spend the same extra work on the action/decision region responsible for most corrected-advantage variance.
- **Better Q fitting:** only if residual measurements identify baseline quality as the problem; do not launch a blind width/LR sweep.

Repeated suffixes must use independent action randomness under the same frozen policies. Count all traversed edges. Form one target from their average; do not insert four rows and assume the optimizer averages before clipping. If the intervention changes visitation or inclusion probabilities, derive the new estimator and preserve its correction factors. Extra visits must not silently multiply a state's regret increment or change strategy-history weights.

Before training, test the estimator on a tiny game with exact values, including imperfect/zero Q, nonuniform sampling, CALL, single-legal-action states and both player roles. Compare means and variances across independent seeds. Never clip importance corrections to obtain a nicer variance number without declaring a biased new algorithm.

### Decision

Advance only if the intervention reduces corrected-advantage variability at comparable total cost without a detected estimator error. A useful pilot target is roughly a twofold variance reduction in the important sampled regions, but report the whole distribution rather than treating this as a theorem or universal cutoff.

Then run one matched continuation pair. Lower variance without downstream score improvement rejects the intervention as a practical improvement at this budget; it does not prove all variance reduction is useless.

**Plots:** corrected-advantage variance by depth/action region; correction-tail concentration; finite-sample clipping gap versus repetitions; variance versus measured suffix cost. Then score versus actual total edges and wall time for the continuation pair.

## Experiment 3 — Does raw-regret MSE allocate fitting effort badly?

### Hypothesis

Regret matching depends on relative positive values within a state. Raw MSE depends on absolute numerical errors. Multiplying all positive regrets in a state by a common positive number preserves its policy but changes its importance to MSE. Conversely, small errors around zero can materially change a policy.

This motivates a state-scale-aware loss. It is **not** the previously tested division of all cumulative targets by iteration, and it does not restore exact counterfactual-regret weighting.

### Frozen fit comparison

Capture one real late player-update dataset before fitting, along with the frozen old network and optimizer. Reproduce aggregate-then-clip exactly. Do this separately for the two alternating player updates; preserve which opponent policy each dataset was generated against.

Split by **information-set key**, not by duplicate visit row. All records for one key belong to one split. Fit on the same training split, using the same minibatch draws and identical starting optimizer/model states. The held-out targets remain noisy; distinguish generalization to noisy targets from agreement with a high-repeat reference from Experiment 2.

Compare only two objectives initially:

| Objective | Definition |
| --- | --- |
| M: control | Existing unit-row-weight masked MSE |
| S: scale-aware | The same masked MSE, multiplied by a bounded weight based on the frozen old positive-regret scale at that information set |

For S, use the RMS of the frozen old positive legal regrets as the state scale. Freeze a scale floor using the training split's positive-scale distribution, with a numerical minimum. A reasonable initial specification is the 10th percentile of positive scales, at least `1e-6`. Form inverse-square scale weights, normalize on the training split, cap them at 16 times that pre-cap mean, and renormalize. Log the resulting weight distribution and effective sample size. If all scales are zero or nonfinite, use unit weights and report that S is inactive.

This is a deliberately bounded experimental objective, not a claimed optimal formula. Do not derive state weights from each noisy realized target: that introduces an additional within-state, outcome-dependent weighting. Keep minibatch sampling uniform so this comparison changes the loss, not both loss and sampling.

Fit M and S for 24 steps, retaining their 120-step continuations as a secondary comparison. Use the source's batch size and LR. This gives a small 2-by-2 study rather than another broad optimizer sweep. Repeat with a few minibatch seeds if the effect is small; do not mistake one lucky fit for a recipe.

### Measurements

- Raw MSE and the candidate weighted loss on train and held-out sets.
- TV and Jensen–Shannon distance between target-induced and fitted regret-matched policies; report old-to-target distance as context.
- Equal-information-set and visitation-weighted summaries, plus bins of old-regret scale, depth and number of positive actions.
- All-zero-positive-target frequency and results separately for these states, whose uniform fallback makes policy-distance interpretation delicate.
- KL, if reported, must specify direction and probability smoothing; do not hide infinite support mismatches behind an unspecified epsilon.

A fit that improves policy distance on held-out states without an unstable weight distribution is worth a short training comparison. It is not already a better poker policy. A single current-policy exploitability score or an almost unchanged historical average after one update should not decide this frozen test.

For a continuation, recompute bounded scales from the frozen pre-update network each iteration, while keeping cumulative targets, clipping order, row multiplicities, action-value corrections and strategy weights unchanged. Check that this does not recreate the highly concentrated weights unit weighting removed.

**Plots:** raw error versus policy error by regret-scale bin; old-to-target versus fitted-to-target policy distance; effective weight distribution; downstream score versus edges and wall time if advanced.

## Training follow-ups and stopping decisions

Do not launch all combinations. First complete Experiment 1 and the small frozen parts of 2 and 3. Advance at most one target-estimation change and one loss change, each initially against the unchanged source recipe rather than combining them.

For a first continuation, publish at +0.1B and every +0.5B nominal edges. Use 1B as a first review, not an automatic success/failure deadline: the existing D2M benefit only became clear after roughly 3B. Extend a promising or unresolved candidate to 3B if its cost is justified. Reject early for invalid estimators, numerical instability or clearly worse cost-adjusted results, not merely a noisy first point.

Evaluate at matched actual edges **and** end-to-end wall time including O4 and checkpoint boundaries. Report nominal targets separately. A training-minute graph excluding O4 is useful but not the total-cost comparison.

If an intervention wins, confirm on another checkpoint window or training seed before adopting it as the general recipe. Do not project a short fitted power law to 0.01 or label a brief flat stretch a hard floor.

## Implementation map and acceptance checks

Reuse existing components; avoid a second trainer implementation:

- `liars_poker/algo/neural_cfr_plus_gpu.py`: sampled recursive returns, inclusion corrections and strategy-row weights.
- `liars_poker/algo/cfr_plus_targets.py`: prior accumulation and record-level target arithmetic.
- `liars_poker/algo/deep_cfr_plus.py`: grouping/clipping, regret fitting, policy conversion and replay insertion.
- `scripts/run_cfr_plus_69_sparse_adaptive.py`: checkpoint/snapshot lifecycle and Q cadence.
- `scripts/run_cfr_plus_18_neural_o4_cpu.py`: frozen O4 input and fitting/policy publication.
- `scripts/run_cfr69_average_weight_study.py`: existing frozen-fit/evaluation infrastructure.

Required checks before launching a continuation:

1. Source checkpoint and frozen tensors remain unchanged after diagnostics; audit RNG streams do not perturb active training.
2. New modes disabled reproduce the existing code path; scale-aware weights all equal to one reproduce the control loss and gradients.
3. Target grouping, clipping and inverse inclusion corrections retain their tested semantics.
4. Recent-mixture behavior matches once-per-game commitment on a tiny game; no pointwise averaging shortcut.
5. Extra suffix computation and both players' root counts appear in cost logs.
6. Resume restores the chosen objective, Q cadence, optimizers and bounded diagnostic state.
7. Dashboard and evaluator clearly distinguish historical O4, current policy, recent mixture and training forks. No silent replacement of an existing curve.

Read `REMOTE_EXPERIMENTS.md` before VM operations. Inspect current jobs and use isolated diagnostic processes/outputs; this document does not authorize stopping or replacing the four ongoing forks.

## Results to fill in

**Not run.** Keep the preceding dated evidence separate from results of these proposed tests.

| Test | Source/data | Cost | Primary result | Interpretation / next action |
| --- | --- | --- | --- | --- |
| 1A: averaging measure | Pending | Pending | Pending | Pending |
| 1B: historical/current/recent | Pending | Pending | Pending | Pending |
| 2A: corrected-target variance | Pending | Pending | Pending | Pending |
| 2B: selected intervention | Conditional on 2A | Pending | Pending | Pending |
| 3: scale-aware frozen fitting | Pending | Pending | Pending | Pending |
| Matched training confirmation | Conditional on diagnostics | Pending | Pending | Pending |

Store figures under `docs/figures/` and compact source data under `docs/data/`. Link each result to its immutable manifest and source policies. Include the requested plots as results arrive rather than reporting only a winning scalar.

## Literature context

[VR-MCCFR](https://arxiv.org/abs/1809.03057) motivates measuring the variance of recursively corrected estimates, not merely baseline regression loss. [Deep CFR](https://proceedings.mlr.press/v97/brown19b.html) establishes that neural regret learning can work at scale, but its regret-memory construction is not our online cumulative-conditional update. Neither paper guarantees that this particular recipe converges or identifies which proposed intervention will work.
