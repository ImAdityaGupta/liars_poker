# 30 claims: risk-guided claim expansion

**Status: running.** The risk-guided arm forked the shared five-minute checkpoint from `cfr30_recursive_q_20261010/prefix` and keeps recursive Q at width 256. Its only traversal change is risk-guided fixed-size selection for claims outside the guaranteed top two. Compare it with the saved recursive-Q width-256 reference; this is not a synchronized, simultaneous control. The width-512 run is a capacity comparison, not the control for this experiment.

## Question and predicted outcomes

Can we spend a fixed claim-expansion budget on actions for which the recursive Q baseline leaves the largest correction error, without losing coverage of apparently unimportant claims? Compare the O4 average policies against matched depth-two responder shards at equal **measured training minutes**, iterations, and actual GPU hours. Depth-two discovered exploitability is not exact exploitability.

If risk guidance reduces the tail of inverse-inclusion corrections and improves the policy, it supports using a learned proposal when 69 claims make full expansion unaffordable. If the correction tail falls but policy quality does not improve, variance in those sampled edges is not the limiting problem. If policy quality deteriorates, check the risk model's calibration, probability floor, and effective number of distinct expanded actions before changing the regret network.

## What stays fixed

Use the 30-claim spec and the existing recursive-Q recipe from [the matched Q experiment](2026-10-10_00-40-00_30_claim_recursive_q_baseline.md): regret net `2048 x 2048`, average net `1024 x 1024`, 24 regret and 6 online strategy steps per iteration, O4 refit every 30 measured minutes, the same regret learning-rate rule, root ramp, alternating-player traversal, and one sampled opponent action per opponent node. Recursive Q remains a separate `256 x 256` network, fitted for 200 Adam steps every five measured training minutes. Do not switch to width 512 in this arm.

The total traverser claim caps remain `30/12/6` by depth. Evaluate `CALL` exactly where legal. Keep the current two top-regret claims with inclusion probability one. At the first decision the cap already covers all claims, so the proposed selector makes no change there. For later decisions, spend the remaining cap on **distinct** claims chosen from all other legal claims. Do not change opponent sampling in this experiment.

Fork from the same five-minute checkpoint that started the width-256 control, including trainer state, replay, optimizer, and RNG. Give the risk model its own initialization and sampling RNG so it does not perturb the trainer or Q merely by being present. No new control training is needed, but the old control and candidate will run on different machines, so compare iterations as well as wall time and benchmark their throughput.

## Risk signal and training examples

The existing traversal records a row for a subsample of **selected traverser claim edges**; see [`neural_cfr_plus_gpu.py`](../../../liars_poker/algo/neural_cfr_plus_gpu.py). A row contains:

- `x`: both dealt hands as rank counts, plus public-history features (5 + 5 + 30 = 40 inputs for this spec);
- `a`: the selected claim ID, with the action index shifted by one because index zero is `CALL`;
- `Y`: the backed-up child return from the acting traverser's perspective, *before this edge's own-action inclusion correction*. It can already contain recursive corrections from deeper nodes. It is not necessarily the raw terminal payoff.

For a frozen current Q model, form the nonnegative label

```text
e = Y - Q(x, a)
risk_label = e²
```

The risk model predicts `m(x,a) ≈ E[e² | x,a]`. This is the conditional second moment of the correction left after Q. It is more directly relevant to inverse-inclusion noise than the magnitude of Q or the policy probability. **Do not square `(Y-Q)/p`**: that would make a low inclusion probability create its own high-risk target and feed back into the selector. The existing `(x,a,Y)` Q replay can supply the labels; a second large traversal-record buffer is unnecessary. Train on selected edges only, including rows collected from both alternating traverser seats. A claim that was not selected has no observed return and receives no fabricated risk label. The positive inclusion floor keeps every legal claim observable eventually.

There are three limits to this label. First, `Y` itself may include downstream sampling noise, so `m` is a practical *total residual-risk* score, not a clean estimate of baseline error alone. Second, the replay contains returns generated under recent but not identical policies and Q models. Third, errors on rows just used to fit Q can be optimistically small. For risk fitting, prefer rows collected **after the most recent Q update**, while Q was frozen; track that boundary in the rolling replay. Until fresh rows exist, keep uniform remainder sampling. Check risk calibration on a separate held-out slice. Sampling the same selected edge twice when creating Q rows must not be mistaken for two independent traversal observations.

**Initial risk recipe.** Use a separate two-hidden-layer `256 x 256` ReLU network with 31 action outputs, taking the same 40 inputs as Q. Apply `softplus` to make the predicted second moments nonnegative; ignore the `CALL` output. Fit with Adam at `1e-3`, batch 1,024, 100 steps every one measured training minute from fresh post-Q-update rows in a separate 100,000-row rolling replay. The first eligible fit also uses 100 steps. Q remains the same model across its five-minute fits, and the risk model likewise retains its weights and optimizer across its one-minute fits. Freeze Q while computing each risk-fit target, and refresh Q first when their schedules coincide. Keep a held-out risk sample separate from fitting, clip gradients at norm 1, and reject non-finite fits. The sampler uses a constant-risk/uniform-remainder fallback until the risk model beats a constant predictor on held-out squared residuals. This fit schedule is a starting hypothesis, not a proven optimum.

The risk network sees both private hands **only inside the traversal sampler**. The playing regret and average-policy networks still see only their permitted information. Freeze Q and risk predictions during each traversal iteration; update them only between iterations.

## From risk to an exact-size action sample

Suppose `n` legal claims remain after the guaranteed top-two, with `k` expansion slots left. If `k >= n`, expand them all. Otherwise assign each remaining claim a positive marginal inclusion probability, for example

```text
floor = 0.5 * k / n
p_i = min(1, floor + lambda * sqrt(m_i))
choose lambda and redistribute any capped surplus so sum_i p_i = k
```

If all predicted risks are zero, use `p_i = k/n`. No epsilon inside the square root is needed: the floor guarantees exploration, and the all-zero case is explicitly uniform. Use a randomized fixed-size sampling design with these marginals (for example, random-permutation systematic sampling), producing exactly `k` **distinct** remaining claims. The inverse-inclusion correction must use each claim's actual marginal `p_i`; a weighted-with-replacement draw or an approximate marginal would change the estimator. The probability floor bounds the inverse weight for the remaining claims at `2n/k`, before any more favorable allocation. Guaranteed top-two and `CALL` have weight one.

As a concrete later-node example, if `n=16` and `k=4`, the floor is `0.125`; equal risks give every claim `p=0.25`, while unequal risks can raise selected marginals above that and leave the lowest-risk ones at the floor. The low-risk inverse weight is at most eight. Risk-weighted allocation is not the same as always taking the largest Q values: a low-value claim can still be important if its correction is uncertain. The network output is a **proposal score**, not a new action-value target or playing strategy.

## Checks and measurements

1. On small synthetic rows, verify exactly `k` distinct claims, probability sums, zero-risk behavior, capped probabilities, and empirical marginals against the requested `p_i` for several legal masks. Check that there is no action-order bias from the systematic sampler.
2. On a small game with enumerable continuations, verify the mean **unclipped** regret/action-value estimate under the new inclusion probabilities, including deliberately poor Q and risk predictions. The proposal may change variance but must not bias the pre-clipping estimator.
3. Smoke-test checkpoint/resume with Q and risk model, optimizers, replay, and separate RNG. Measure peak GPU/RAM use and iteration time. The risk forward pass runs inside traversal; periodic fitting time alone understates its cost.
4. At each 30-minute policy snapshot, retain the policy, rolling resumable checkpoint, training timings, sampling statistics, Q/risk readiness, and risk validation loss. The current implementation does not yet log risk calibration broken down by seat, depth, and inclusion-probability band; treat those diagnostics as a limitation when interpreting the result.

After the smoke pilot, continue to **540 measured training minutes** if stable, matching the available width-256 control horizon. Inspect 60 and 120 minutes before committing the remaining GPU time. Do not select the winner from a single noisy snapshot.

## Machine and evaluator capacity

The control trainer is Vast instance `54992134`. The risk-guided arm runs on new RTX 5090 instance `55301425` (32 GB VRAM, 96 GB RAM, 120 GB disk), rented at **$0.567/hour**. It stages the 4.7 GB common prefix checkpoint; the complete checkpoint hash matched the source. The new host's initial PyTorch 2.14 CUDA 13 build was incompatible with its driver, so it now uses PyTorch 2.8.0+cu128, matching the tested trainer build. The original 540-minute cap was removed on 11 October: the trainer checkpointed at 255 measured minutes and resumed indefinitely.

The evaluator is instance `54992125`, RTX 4060 Ti with 24 effective CPU cores, currently serving the recursive-Q snapshots. Its observed recent rate was about **46 complete shards per ten wall minutes**, or 4.6 shards/minute. One 90-shard snapshot therefore costs roughly 20 wall minutes. Two trainers each publishing about one snapshot per 32 wall minutes would request `180/32 ≈ 5.6` shards/minute at 90 each: the queue would fall behind. At **60 routine shards per new snapshot for both live arms**, demand is `120/32 ≈ 3.75` shards/minute and should fit with some margin. A 60-shard individual confidence half-width is approximately `sqrt(90/60) ≈ 1.22` times its 90-shard counterpart; a recent 0.0031 half-width would become about 0.0038. Use the same first 60 shard IDs for paired arm comparisons, then top up selected/final policies to 90 or more.

As of 11 October, the live evaluator queue supports explicit arm priority: **newest risk-guided snapshot to 90 shards, then newest width-512 snapshot to 90, then older unfinished snapshots**. Until a risk-guided snapshot arrives, width 512 is first. After all base targets are complete, it tops up the two active arms in ten-shard rounds, preferring whichever snapshot has received the fewest extra shards. A newly published policy waits only for currently running shards before the queue applies its priority order. The queue is live; at launch it had 32 policy targets, three active GPU evaluations, and pending work. Recent queue logs show it remains responsive, but total work exceeds current throughput, so later snapshots may queue. The dashboard on this evaluator is port 8779; use the existing local tunnel and open `http://127.0.0.1:18779/?view=risk`.

## Launch record

- Run directory: `/root/liars_poker/artifacts/cfr30_risk_guided_20261011` on instance `55301425`.
- Run with `scripts/start_cfr_plus_30_risk_guided.sh`; tmux sessions are `cfr30_risk_train` and `cfr30_risk_publish`. The script trains until paused and publishes each completed O4 snapshot and telemetry to evaluator instance `54992125`.
- Smoke test exercised GPU traversal, risk fitting, risk-guided sampling, and checkpoint resume. On the smoke data, the risk predictor beat a constant held-out predictor (`validation_mse` about 0.108 versus 0.138 on the first eligible fit); later smoke fits remained below the constant baseline. One smoke-discovered dtype mismatch was fixed before the long run.
- The evaluator dashboard was updated to add the risk-versus-recursive view and risk-active status. A telemetry-only publication succeeded, and the evaluator priority queue stayed running. The first policy evaluation will begin when the trainer publishes its first completed 30-minute O4 snapshot.
- The initial 9.7-minute operational check found the risk fit finite and active. The subsequent run reached a 617-minute checkpoint, from which the [decision-aware allocation fork](2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md) continued both arms to 737 measured minutes.

## Policy result

All recorded 30-minute snapshots through 600 minutes completed 90 depth-two evaluator shards. The risk-guided run scored **0.02187 at 120 minutes**, **0.02186 at 300 minutes**, **0.02070 at 540 minutes**, and **0.01983 at 600 minutes**. The earlier recursive-Q256 run, with uniform remainder selection, scored **0.02408, 0.02276, and 0.01963** at 120, 300, and 540 minutes. The risk selector was briefly ahead, then the trajectories converged; at 540 minutes it was slightly worse. These runs shared a five-minute checkpoint but trained on different GPUs, and the later differences are small compared with the evaluator uncertainty. There is no established policy-quality benefit from risk-guided allocation. Low risk-prediction error alone did not establish one.

The [work-axis comparison](../../explainers/30_claim_recursive_q_work_comparison.md) shows that this partial-expansion recipe still expanded roughly **68%** of the traverser claim edges it would have expanded under full traversal of the *same generated nodes*. It was not a tiny-edge outcome-sampling run. The later decision-aware fork saved somewhat more edges without improving policy quality.
