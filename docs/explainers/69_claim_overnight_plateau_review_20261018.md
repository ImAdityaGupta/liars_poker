# 69 claims: what the overnight plateau tells us

18 October 2026, results captured around 11:00 UTC. This is an analysis of saved training logs and evaluation games. No training recipe, evaluation queue or rental was changed.

## Conclusion

**The latest continuation did not break the plateau. Raising regret LR made things worse; wider trees did not establish a gain.** D8M itself has slightly regressed relative to the earlier 58–62B-edge window. This is now about 20B additional edges without sustained improvement, rather than a few unlucky snapshots.

That does not establish an asymptotic floor. It does mean that running more variations of “more edges, more steps, or a different fixed LR” has become a weak use of the next experiment. My leading hypothesis is that we are spending substantial compute repeatedly learning a noisy, unevenly useful regret update. The remaining question is whether the main loss is **in constructing that update**, or **in fitting it with a shared network**. The existing logs cannot settle that distinction.

## What actually happened overnight

All three arms target 8M sampled own-claim edges per iteration, use unit regret-record weights, cumulative conditional aggregate-then-clip targets, recursive Q, and O4. D8M uses full/8/8, LR `3e-4`, 120 regret steps/player and batch 4,096. W16 changes expansion to full/16/16. L6 changes only regret LR to `6e-4` and starts from D8M at iteration 43,648, 65.19B edges. W16 started earlier, at iteration 40,576, 40.61B edges.

For the late comparison I use the five common snapshots at iterations 45,312–45,824, roughly 78–82B total edges. Each window is scored on the same first **164,000 indexed games per seat**, seed 417. I average each game's scores across the five policies first, then calculate uncertainty across game indices. This retains covariance between snapshots: five correlated policies are not five independent training seeds. These window scores are averages of evaluation scores, **not the score of a newly constructed policy mixture**.

| Arm | Late-window depth-one CALL score | Paired difference from D8M, 95% interval |
| --- | ---: | ---: |
| D8M | 0.08780 | Reference |
| W16 | 0.08718 | −0.00062 [−0.00213, +0.00089] |
| L6 | 0.09098 | **+0.00318 [+0.00220, +0.00415]** |

L6 is about 3.6% worse in this window. Its regression is visible in both seats: responder-first score rises by 0.00184 and responder-second by 0.00134 relative to D8M. Neither higher LR nor wider expansion delivered anything close to the improvement needed to reach 0.05.

| Change over time | Paired score difference, 95% interval |
| --- | ---: |
| D8M: 78–82B minus 58–62B | **+0.00159 [+0.00033, +0.00285]** |
| W16: 78–82B minus 58–62B | +0.00065 [−0.00053, +0.00182] |

For D8M, the first-seat responder gains about 0.00241 while the second-seat responder loses about 0.00082. Thus **the policy playing second is becoming easier for this responder to exploit**, partially offset by improvement when the policy plays first. These are seat scores, not exact exploitability contributions: we do not know this game's exact value or exact best responses.

All intervals describe Monte Carlo evaluation uncertainty conditional on these trained policies. The windows were selected for this retrospective analysis, comparisons are exploratory, and there is only one training lineage. They do not establish a universal LR ranking. The scores also remain lower-bound estimates against the depth-one CALL-leaf responder, not exact exploitability.

![Overnight policy quality, paired comparisons, and regret-fit diagnostics](../figures/cfr69_overnight_plateau_20261018.png)

**Reading the figure.** Upper left shows every saved snapshot with marginal scoring intervals, plus a centered five-snapshot mean. Both axes there are logarithmic; the vertical dotted line is L6's fork. The upper-right intervals are the more informative *paired* comparisons. The lower panels show 128-iteration block medians of the fitting diagnostics; solid lines are the first player's regret network and dashed lines the second's. Their errors are not exploitability and should not be interpreted as a convergence test.

The trainer and evaluator were both active when checked. The actual logged learning rates match the intended recipes, the sampled-edge controller remains near 8M, and retained regret rows are far below the 8M-per-player capacity. There is no evidence in these checks of another overnight crash, a silently wrong LR, or regret-buffer overflow. This is not a full implementation audit.

## What the fitting logs do—and do not—tell us

Representative late-window block medians:

| Quantity, P1 / P2 | D8M | W16 | L6 |
| --- | ---: | ---: | ---: |
| Roots/update | 5,437 / 21,748 | 2,260 / 9,040 | 5,509 / 22,036 |
| Regret rows/update | 326k / 568k | 242k / 341k | 329k / 557k |
| Distinct visited information sets | 219k / 389k | 206k / 290k | 220k / 376k |
| Mean minibatch fitting loss | 0.169 / 0.112 | 0.098 / 0.079 | 0.189 / 0.132 |
| Post-fit L1 error / intended change (`e/n`) | 1.06 / 1.11 | 1.07 / 1.12 | 1.14 / 1.23 |
| Output movement / intended change (`m/n`) | 0.40 / 0.44 | 0.43 / 0.46 | 0.54 / 0.64 |

**L6 moves the predictions more, but does not learn a better strategy.** Its greater movement and worse diagnostic error are consistent with extra fitting disturbance. They are not proof that Adam noise is the sole cause. The intended update remains around 1% of target magnitude in this diagnostic; there is no obvious late collapse of that ratio over the plotted interval.

**W16's lower loss is not evidence that it fits the same problem better.** Wider expansion changes the visited states, action-value variance and targets. It achieves lower raw loss on that different dataset, without a clear policy gain. This is another reason not to choose recipes by their scalar loss alone.

**The simple “most data never gets fitted” explanation is substantially weakened.** D8M draws `120 × 4096 = 491,520` rows per player per update. With replacement, that touches approximately 78% of P1 rows and 58% of P2 rows at these counts. The stopped F480 fork drew four times as many: at comparable row counts, roughly 99.8% and 97% would be touched. It still did not establish a sustained advantage. Seeing every row is not the same as learning the useful part of its target.

**Wider trees are not the same as better repeated estimates at a fixed information set.** W16 uses about 2.4 times fewer roots. Its row/unique-set ratios are only about 1.17/1.18, versus D8M's 1.49/1.46. For a batch with `n` rows and `u` unique sets, at least `max(0, 2u−n)` sets are singletons. These representative counts therefore imply roughly half of D8M's distinct sets, and over four-fifths of W16's, are singletons. Exact percentages require the visit histograms. Aggregation cannot reduce sampling noise at those singleton sets. W16 reduces some own-action sampling noise but sacrifices root coverage and repeated visits; its tie does not rule out variance reduction by other means.

Finally, `e/n` is an L1 diagnostic summing legal-action errors with visit weights. The optimizer minimizes squared error averaged over legal actions within each row. **`e/n > 1` does not prove that the optimizer increased its own objective**, nor that policy quality necessarily worsened. It is a warning worth investigating, not a verdict.

## Lessons from the earlier experiments

| Earlier evidence | Lesson that carries over | What it does not establish |
| --- | --- | --- |
| Unit regret weights gave a large 69-claim gain. | Which examples dominate the fit can matter more than the number of fit steps. | Unit row weights do not eliminate large corrected action-value residuals or their squared influence on MSE. |
| Larger-update forks improved the earlier ~0.13 plateau toward ~0.09. | More data between neural projections can help; edges are not interchangeable across update allocations. | Every further doubling of edges/update must help. D4M/D8M already showed diminishing quality gains. |
| [18-claim regret-fit probe](../experiments/18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md) found harmful drift at unvisited sets, especially P2. | More fitting can change policies where the fit has no direct data. A small local error is not the whole learning problem. | Today's P2 deterioration has the same cause. The games and noise regimes differ. |
| [18-claim low-LR continuation](../experiments/18_claim/2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md) improved current policies but worsened O4 at seven of eight points. | Better current-policy or one-step diagnostics need not produce a better historical average. | Lowering LR is a dependable plateau rescue. |
| [30-claim LR continuation](../experiments/30_claim/2026-10-09_10-23-24_30_claim_lr5e5_continuation.md) found no clear gain from the later `5e-5` drop. | The successful earlier `1e-4` intervention was regime-specific, not a general “lower LR again” rule. | Another fixed rate at 69 claims is the missing breakthrough. |
| [18-claim teacher forcing](../experiments/18_claim/2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md) made the average worse despite more faithful regret-table predictions. | Correctly reproducing cumulative regrets and producing useful policy iterates are different objectives under approximation. | Self-referential targets are harmless at 69 claims—or that removing them automatically solves the problem. |
| [Clip-on-read/hybrid fits](../experiments/18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md) lost to aggregate-then-clip at 18 claims. | An attractive unbiased-target argument can lose once finite fitting capacity and noisy optimization enter. | Clipping noise cannot matter in the much more singleton-heavy 69-claim regime. |
| [Frozen 69-claim O4 schedules](../experiments/69_claim/2026-10-16_01-56-12_69_claim_o4_fit_schedule_sweep.md) and weighting changes found no large rescue. | A modest O4 fitting tweak is not the leading explanation on that tested checkpoint. | Reservoir coverage and network capacity are perfect at the latest checkpoint. |

The [current/recent-policy check](../experiments/69_claim/2026-10-18_01-28-00_69_claim_current_recent_vs_historical_average.md) also found no hidden strong current policy: at its tested point, current and a five-current-policy mixture scored about 0.139 and 0.137, against 0.084 for O4 on the same 10k games/seat. Current worse than average is normal in CFR. The short recent mixture does not test every useful averaging window and does not prove that the regret network is the sole bottleneck.

## My diagnosis: what is most plausible now?

The evidence fits a learning process that has reached a noisy balance: it changes its policy substantially, but those changes no longer improve the average reliably. That is an interpretation, not a measured theorem. Three mechanisms remain credible.

**1. The target contains too little useful signal for the way we fit it.** At each visited set we fit a clipped version of `old prediction + sampled advantage`. Q supplies baseline values, but sampled actions still add `(return − Q)/inclusion_probability`. Unit row weights do not remove this correction. A few large residuals can dominate squared loss; clipping can turn zero-mean noise into positive targets. More fixed-LR steps can reproduce those labels more thoroughly without recovering the desired expected update. More distinct roots need not fix the singleton part of this problem.

**2. Shared-network fitting and its objective spend effort in the wrong places.** An absolute regret error at a high-regret state can matter much less to action probabilities than a small error near a decision boundary. Conversely, arbitrarily emphasizing near-zero states could amplify noise. The current code treats legal-action MSE as the surrogate, and all our recent fitting forks retain that surrogate. More steps do not test whether the surrogate is useful, whether its stochastic gradients are too noisy, or whether network capacity limits the fit. The P2 pattern makes off-distribution drift worth checking, but does not establish it.

**3. The inherited cumulative state and history may resist repair.** The mature network is both the predictor and the stored regret state. We can fit today's targets well and still preserve an unhelpful old state, or change unvisited states unintentionally. Every current fork inherits that history. A late W16 tie does not establish that a W16 recipe from scratch would reach the same floor. The earlier teacher-forcing failure makes a wholesale replacement by “true regrets” less compelling, not impossible.

There is also a structural caveat: our cumulative **conditional** update is not the exact counterfactual-reach-weighted CFR+ update. The [tabular bridge](../experiments/18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md) showed that this distinction can matter. The conditional recipe works very well at 18 claims and usefully at 30, but those successes are not a convergence guarantee at 69. We should keep that possibility visible without treating naive `N/K` multiplication—already unsuccessful neurally—as a ready fix.

## What I would do next

### First: one small diagnostic that changes which long run we choose

Use one immutable late D8M checkpoint. Freeze its opponent policies and Q. Collect two independent current-update datasets under the same frozen policies: A for fitting and B for scoring the fit. Repeat for a few frozen updates/player contexts, not a new overnight screen.

Compare the unchanged fit with a **larger-batch fit at matched row draws** and a **within-fit LR decay**. For example, 120 × 16,384 has the same row-draw count as 480 × 4,096 but a different gradient-noise/step tradeoff. Keep the old model and Adam state identical at the start of each fit. This is not another request simply to run F480 for longer.

Measure the actual masked-MSE objective before and after, on A and on independent B, not only the existing `e/n`. On shared B labels, differences in squared error cancel additive label-noise variance in expectation. They still assess the expected *implemented clipped target*, not exact regret. Add action-policy distance, depth/regret-scale breakdowns and concentration of squared residuals. These are diagnostic measurements, not promises of lower exploitability.

In parallel within the same frozen audit, repeatedly estimate returns at a modest set of captured nodes and **average before clipping**. Keep track of which randomness is actually resampled: independent suffixes for a fixed deal isolate traversal noise, not uncertainty over the hidden opposing hand. Compare how target values and regret-matched actions change as estimates improve. This directly asks whether improving the labels would materially change the proposed policy update.

| Result | Best next training change |
| --- | --- |
| Larger batches / an annealed fit improve independent-data error and policy agreement | One continuation with that optimizer recipe, rather than more arbitrary constant-LR forks. |
| Training loss improves but independent-data performance does not | More fixed-data fitting is not the answer; target noise, coverage or generalization deserves priority. |
| Repeated estimates change target-induced actions substantially | Test deliberate variance reduction at fixed work, not another uniform increase in fresh roots. |
| A small set of residuals dominates loss while useful policy corrections remain poorly fitted | Test the bounded, old-state-based scale-aware objective already proposed; log effective sample size so we do not recreate the original weighting failure. |
| Fits generalize and estimates are stable, yet learning stays flat | Investigate inherited regret state/discounting or a from-scratch comparison, rather than more steps. |

This builds on, rather than repeats, the old OENS audit. The key additions are **independent data**, **the actual optimized objective**, and **direct measurement of corrected-target variability**. No single TV or loss ratio is assumed to predict average exploitability; the diagnostic chooses a subsequent controlled policy comparison.

### Then: one reference and one genuinely different continuation

I would retain D8M as the reference, stop spending equal training time on L6 and W16 once that change is approved, and use the released slot for the selected intervention. The first reporting horizon should be comparable to the ~10–20B additional edges already given these late forks, with earlier rejection only for a clear failure. A 1B wiggle in a heavily historical average is not enough to judge a subtle repair.

The promising “another unit-weights-sized change” is a correction to **which information drives learning**, not a confident guess that a particular new LR will work. The existing [target-noise/objective experiment plan](../experiments/69_claim/2026-10-16_18-12-13_69_claim_average_history_target_noise_and_regret_objective.md) already covers the two strongest remaining branches. I would prioritize its target audit and objective investigation over yet another expansion-width or edge-budget doubling.

I would not require a stronger best responder before doing this: we can test whether we repair weaknesses the current responder already finds. Nor do these results establish that ReBeL/resolving is the only viable way forward. They establish that the present training loop needs a more discriminating intervention before we spend another night extrapolating its shallow-responder curve.

## Reproduction

- [Frozen evaluation summaries and paired window calculations](../data/cfr69_overnight_evaluations_20261018.json).
- [Frozen training blocks and snapshot work counts](../data/cfr69_overnight_training_20261018.json).
- [Analysis and plotting script](../../scripts/analyze_cfr69_overnight_20261018.py). Its remote modes read saved logs/games only; the local `report` mode regenerates the figure.
- The late window was fixed at iterations 45,312–45,824 even though later snapshots arrived during analysis. Historical dashboard values use all their available games and therefore need not exactly match this common-prefix paired analysis.
