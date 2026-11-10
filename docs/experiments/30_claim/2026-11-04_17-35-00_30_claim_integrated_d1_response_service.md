# 30-claim D1 response service: exact local mixtures and conditional sampling

## Purpose and status

Implement the redesign proposed in the [range-evaluation review](2026-11-04_16-30-00_30_claim_range_evaluation.md): make D1 query the hidden-iterate policy more accurately, reduce repeated local search, and retain completed attacker construction across restarts.

Target: frozen PBS30 round61, depth-two blocks,512 linearly weighted CFR+ iterates. Research VM58333403 only; the separate5v5 run is untouched. The old precision queue finished before this work began and has been left paused. No training is running as part of this experiment.

**Complete, 4 November 19:17 UTC.** The corrected accuracy reference is under `artifacts/pbs30_20261104/response_service_v5/`. Final single-stream timing and whole-game validation are under `response_service_v7/`. Earlier outputs are diagnostic stages, with the numerical limitations below. The research GPU is now idle; no large evaluation or training queue has been resumed.

## Findings in brief

- Integrating the **fresh** private CFR iterate exactly is practical. Conditional sampling of **earlier** private choices is still necessary; these are different sources of uncertainty.
- On the corrected three-opening panel, 64 conditional samples gave lower action-value error than the previous 128 prior samples. Common-opening weighted loss in D1's action-selection objective fell from approximately **0.718 to 0.285 percentage points**. This is a query-quality result, not a measured whole-game exploitability reduction.
- The deployed single-stream path built the query panel in **93.68 versus 155.61 seconds: 1.66x faster**, with half the past-state samples and lower measured error. Concurrent query execution took77.76sec, but subsequently failed a mixed-tree whole-game stress test and is **disabled by default**.
- Persistent caches produced a genuine **12.95x** repeat-use speedup in the final whole-game test, with identical fractional scores after restarting the attacker objects:243.71sec cold versus18.82sec replay. Unseen histories still need construction.
- Numerical execution is part of this search policy. Deterministic reductions, fixed numerical batch size, and matching the defender's GPU belief updates were all required for a reproducible query target.

![Construction time, action-value error and action-selection loss](../../figures/pbs30_integrated_d1_20261104.png)

The figure combines the `v5` previous-method measurement and exhaustive reference with the final `v7` single-stream result. The final Q arrays match the concurrent panel bit for bit. Claim indices are zero-based. The rare third opening has only about 0.000066% probability and is a support-handling check; it does not drive the aggregate result.

## Corrected query accuracy

The two common tested openings account for **89.69%** of the numerical target's opening probability. Each query includes every attacker hand and every legal candidate raise. The reference explicitly sums all 512 opening iterates and all 512 fresh response iterates at the resulting states.

| Observed opening | Previous 128: weighted Q RMSE | Conditional 64: weighted Q RMSE | Previous: selected-action loss | Conditional 64: selected-action loss |
|---|---:|---:|---:|---:|
| Claim 0 | 0.02764 | 0.02141 | 0.5377 pp | 0.4947 pp |
| Claim 4 | 0.03101 | 0.02509 | 0.9174 pp | 0.0523 pp |
| Claim 10, rare | 0.36844 | approximately zero | 0.1853 pp | 0 pp |

Loss means the exact-reference value of its best D1 action minus the exact-reference value of the action selected using estimated Qs. Values are attacker win probabilities. Some actions are nearly tied: exact action agreement can decrease while value loss decreases. The conditional64 sample does **not** improve every hand or action. These results use one fixed construction seed, not a distribution over seeds.

## What changed

1. **Integrate the fresh iterate.** For each incoming latent belief state, sum all512 next-action policies with weights proportional to the iterate number. In a depth-two block, each player has only one non-forced decision. Its fresh-iterate marginal is therefore a raw weighted action mean. This also defines zero-internal-support hand rows correctly; normalizing a reach-weighted policy accumulator can instead return an unrelated uniform fallback there.
2. **Condition earlier-state samples on the opening observation.** Retain the full opening trace. After an observed defender action, sample opening iterates from a proposal covering every supported attacker hand, with per-defender-hand importance weights. Never multiply the defender's internal model of the attacker's action into these posterior weights. That modeled action still updates the internal beliefs used by the next solve.
3. **Keep first-response CALL values and normalizers exact.** A CALL-based control variate also removes sampling noise from the probability-one part of each candidate raise's payoff. The resulting estimated moments can be signed; they are action-value estimators, not playable probability tables.
4. **Separate state propagation from response queries.** Queries need the responding player's action rows, rather than every sampled policy in the local block. Exact duplicate incoming states share one solve without materializing512 full policy traces. Later histories retain sampled latent transitions; this is not an exact enumeration of all previous private choices.
5. **Persist construction.** A compressed SQLite cache saves belief states, response moments and frozen all-hand attack decisions. Its identity includes target weights, game, solver settings, seed and numerical mode. Mismatched caches are rejected. Fixed-size scoring blocks have deterministic seeds and saved results; an interrupted block can restart using its completed query cache without counting partial outcomes twice.

Implementation: `scripts/pbs30_response_service.py`. The existing range evaluator accepts an injected attacker; the original path remains available for comparison.

## An additional correctness finding: numerical repeatability

Identical GPU solver calls were not repeatable with the previous default nondeterministic reductions. In the saved real-network check, the same existing engine's policy changed by up to0.409 in an entry between runs; the new mean engine changed by up to0.175. These are maxima on the test inputs, not whole-game value changes.

With `torch.use_deterministic_algorithms(True)`, repeated policies and final CFR iterates were bitwise identical. The old reach average and new raw average agreed on supported root hands within8.4e-7 in TF32 and9.0e-7 in FP32. Unsupported rows are intentionally handled differently, as described above.

All main comparisons in this experiment enable deterministic reductions for both the attacker and the actual defender. Previous match scores still describe played games, but the old implementation had numerical variation in addition to its explicit hidden-iterate sampling. Do not silently treat old and new evaluation runs as exactly the same numerical target.

**Batch shape is a separate issue.** Even deterministic TF32 and FP32 solves differed when the same states were processed in different numerical batch sizes: maximum mean-policy differences were approximately0.02–0.03 in the saved random-state check. On the opening, changing numerical batch size shifted substantial mass between two claims. Consequently, the variable-batch `v3` panel is exploratory, not an exact comparison against one consistently implemented target.

The `v4` protocol introduced a **canonical numerical batch of64** for both playing and query engines, padding the final chunk; subsequent versions retain it. Request size, ordering and duplicate count can change without changing the arithmetic shape. GPU checks with requests of1,4,32 and128 states gave bitwise-identical query means, and agreement with actual-play supported-hand averages within5.4e-7. The service factory rejects GPU use without deterministic reductions and canonical batching. These settings are part of the saved attacker identity.

**A third issue: belief-update device.** A further check found that the attacker's CPU belief normalization differed from the actual defender's GPU normalization by up to2.98e-8. On the16 largest-discrepancy states tested, that changed subsequent mean policies by up to0.103. Therefore, the `v4` exhaustive opening reference is exact for its CPU-updated latent-state proxy, not for the actual GPU-updated defender. Its observed whole-game scores remain legal attack scores. The corrected `v5` service updates internal beliefs on the same GPU as defender play; its cache version is bumped so old posterior/query caches cannot be silently reused.

After repair, the checked belief updates and requested-batch comparisons were bitwise identical. Large maximum policy-entry differences should not be confused with large weighted game-value differences: the `v4` and `v5` panel's weighted Q errors were very similar. Tiny-support hands can contribute a large maximum and negligible total value.

## Final whole-game integration check

Eight fresh public trajectories per seat completed in **243.71sec**:216.48sec for the P1 target and26.05sec for P2, plus shared setup. They requested11,008 and640 attacker particle rows respectively. Restarting both attacker objects and replaying the identical block from SQLite took **18.82sec**, with **zero new mean-query rows** and **exactly identical fractional scores**. This covers both seats, later block boundaries, changing tree shapes and persisted all-hand attack decisions.

Eight trajectories are an implementation test, not a useful policy-strength estimate. The result is saved, including its wide CIs, but no exploitability improvement is claimed. The replay is timing evidence only and is never counted as eight more samples.

## Completed intermediate benchmarks

The `v4` three-opening panel covers89.69% of opening mass in its two common openings, plus a rare opening. Query construction took155.48sec for the previous128-particle method,62.33sec for32 conditional states and93.42sec for64. These comparisons are against the CPU-updated reference described above and are superseded for target-matching claims by `v5`.

The independent scoring integration check completed32 fresh public trajectories per seat in478.48sec. Restarting the attacker objects and replaying the identical games from disk took35.90sec, reproduced every fractional score exactly and solved zero new attacker rows. This is13.33x faster reuse over covered histories, not a promised speedup on unseen games. The optional second scoring block was interrupted after the first checkpoint was saved; its partial games are not included.

The32-trajectory scores are44.15% P1 wins [32.32,55.98] and47.16% P2 wins [39.81,54.51]. These intervals are far too wide to establish a policy-strength change; this was an integration/timing check.

The separate512-state query concurrency sweep preserved canonical64 numerical batches and was bitwise identical across1/2/4/8 streams. Timings were15.86/12.19/10.12/9.23sec: eight streams improved this kernel workload by1.72x. However, changing tree shapes during whole-game scoring triggered a CUDA illegal-memory-access error in two trials. Synchronizing graph completion and reusing fixed per-slot streams did not fix it. The exact graph/workspace failure is unresolved; concurrent queries remain an explicitly requested diagnostic option, **not the default**. The reliable path uses one execution stream and still batches 64 states per numerical solve.

## Validation design

- CPU tests compare exact means against explicitly saved iterates, including zero-support hands.
- Independent nested enumeration verifies the first-response calculation, summing both opening iterates and fresh response iterates.
- Tests verify conditional importance weights, exact CALL/forced-response values, the distinction between own reach and internal opponent likelihood, restart equivalence and fingerprint rejection.
- GPU checks compare repeated solves, original versus mean-engine iterates, and batch-shape sensitivity.
- The accuracy panel compares all-hand Q values and selected actions against exhaustive enumeration of the512 opening states. It includes the most common opening and a rare opening, with all legal candidate raises.
- Independent range-scored games provide a separate integration/speed check. Better agreement with D1's truncated objective is not a proof of a stronger whole-game attack.

## Boundaries of the result

This remains a D1 attacker: after a hypothetical defender raise, its leaf objective assumes a CALL. Exact integration of the current local iterate does not turn it into a full best response. Earlier hidden states remain approximate outside the explicitly enumerated reference. Sampling CIs measure scoring noise, not error in the attacker's policy model.

The initial benchmark harness accidentally enabled autograd during standalone engine construction; its first memory sweep is discarded. The production search path already ran under `no_grad`. The corrected harness and mean-engine constructor explicitly disable autograd.

## Additional optimization checks

- A deterministic segmented-reduction tree matched the original counterfactual backups and512-update means, but ran about1–2% slower in batches32/128/512. It is retained as an optional benchmark prototype, not enabled.
- Per-hand importance-weight calibration did not reliably improve the preliminary action choices. The main path keeps the unbiased control-variate estimator. When the opening posterior has fewer supported iterates than the requested sample count, it now enumerates that support exactly rather than sampling it.
- Asynchronous Python enqueue timings substantially underreported solve time. CUDA-event measurements on the preliminary conditional query panel attributed over99% of elapsed time to the local solve timeline. The old `mean_seconds` field is enqueue time, not GPU execution time; it must not be used to infer a large Python or transfer bottleneck.

## What to use next

Use `make_attacker` with deterministic canonical64 search, 64 conditional past samples, exact fresh-iterate means, and a persistent cache for each frozen target/seat/construction seed. Score fresh games against this fixed legal attacker, integrating private hands with the range scorer. Keep attack-construction randomness separate from scoring randomness; sampling CIs only cover the latter.

This removes repeated fresh-iterate sampling error and makes interruption/restart inexpensive. It does not make a new cold attacker free: the remaining cost is solving many genuinely different internal belief states. Additional query accuracy should be assessed on selected-action loss, then attack strength on independent games. A 32-particle default was rejected because its common-opening error was less reliable. Eight-way concurrency needs a dedicated graph-lifetime repair before deployment.

### Reproduction and evidence

- Implementation: `scripts/pbs30_response_service.py`; shared numerical-batch support: `scripts/pbs30_runtime.py`; scorer injection: `scripts/pbs30_range_eval.py`.
- Tests: `tests/test_pbs30_response_service.py`, `tests/test_pbs30_range_eval.py`, `tests/test_pbs30.py` — 30 tests passed.
- Panel and fixed-block scoring: `scripts/benchmark_pbs30_response_service.py`.
- GPU checks: `scripts/check_pbs30_query_numerics.py`, `scripts/check_pbs30_canonical.py`, `scripts/check_pbs30_belief_arithmetic.py`.
- Local evidence: `docs/data/pbs30_response_service_20261104/`; plot script: `scripts/plot_pbs30_response_service.py`.
- Remote caches remain on the research VM; only small results and Q arrays were downloaded. No unrelated artifacts or machines were removed.
