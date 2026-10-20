# 30 claims: is residual-risk sampling aimed at the wrong actions?

## Question

The risk-guided Q256 run did not clearly beat uniform selection among non-priority claims. At 540 measured training minutes, its depth-two discovered exploitability was 0.0200 ± 0.0041 versus 0.0196 ± 0.0031 for the earlier recursive-Q256 control. These intervals measure Monte Carlo uncertainty for a fixed depth-two responder, not exact exploitability or between-run variability. The two-opponent-reply treatment was much slower and did not improve this metric. Both trainers were paused on 11 October; neither result justifies scaling that treatment.

One possible explanation is misallocated claim budget: the risk model predicts `m(x,a) = E[(Y-Q(x,a))² | x,a]`, so `sqrt(m)` attracts samples to difficult-to-predict actions, even when their Q values are so poor that a correction is unlikely to change regret matching. A large residual alone is not evidence of policy relevance.

## Allocation audit

Run `scripts/audit_cfr_plus_30_risk_allocation.py` on the paused risk checkpoint. Take a fixed random sample of saved Q-replay states, deduplicate their `(both hands, public history)` inputs, reconstruct legal claims and the top-two guaranteed claims from the regret networks, and compare *expected optional slots* under the old and proposed marginal inclusion probabilities. A claim is provisionally called dominated when its gap below the largest legal claim-Q **or exact call payoff** exceeds both 0.1 and twice its predicted residual standard deviation. Report the fractions by own-decision depth, plus the fraction spent on negative-Q claims only as descriptive context. The Q-replay states are drawn from selected trajectories, not an unbiased distribution over all game states; this is a diagnostic, not a population estimate.

If few slots go to provisionally dominated claims, the proposed explanation is weakened before spending hours on a fork. If many do, a controlled training comparison is warranted. Q and risk may themselves be wrong; this diagnostic cannot establish true action inferiority.

The common source is **617.01 measured minutes, iteration 68,366**, between Q refits, with an active risk model. The [saved audit](../../data/cfr_plus_30_decision_audit_20261011_allocation.json) sampled 13,881 unique Q-replay states. The selector assigned 19,178/22,040 optional slots (87.0%) to provisionally dominated claims at second own decisions, and 13,183/15,836 (83.2%) at later decisions. Changing the score alone would reduce those figures only to 18,738 and 12,871. The stricter cap gate would activate on 402/2,204 second-decision states (18.2%) and 2,614/3,959 later-decision states (66.0%), reducing aggregate optional slots from 37,876 to 26,818 (29.2%). This is a substantially stronger intervention than changing the score alone. These are replay-state proportions, not unbiased gameplay frequencies.

## Controlled continuation

Fork both arms from the *same paused risk-guided checkpoint*, retaining regret/average networks, optimizers, Q, risk model, replay, and root schedule. Run them sequentially on the same RTX 5090 to avoid GPU contention. The control keeps the existing `sqrt(m)` allocation; the treatment replaces its non-guaranteed claim weight by

```text
sigma_a = sqrt(m_a)
gap_a = max_legal Q - Q_a
relevance_a = 1 / (1 + (gap_a / max(sigma_a, 0.05))^2)
weight_a = sigma_a * relevance_a
```

`max_legal Q` includes the **exact call payoff** when `CALL` is legal. Q is trained on bid continuations, not on call labels; using its untrained call output would invalidate this experiment. The 0.05 denominator floor prevents unstable ranking when the risk predictor approaches zero; it does **not** replace the existing positive inclusion-probability floor. `CALL`, the top two claims by regret, exact-size sampling, and inverse-inclusion correction remain unchanged. At the first own decision, keep the original cap (up to 30 claims). At later decisions, **only if every non-guaranteed claim is more than `3 sqrt(m_a) + 0.1` below the best legal value**, reduce the optional budget from 10 to 2 at the second own decision, or from 4 to 1 at subsequent decisions. Otherwise retain the original `12/6` caps. This gate is the substantive test of whether fixed expansion wastes time on clearly poor claims. Every eligible claim retains positive inclusion probability; its inverse-inclusion weight rises when the optional budget shrinks. The proposal changes variance and throughput, not the intended pre-clipping estimator. The risk model is still fitted to the same residual labels. Q may be miscalibrated, so examine the resulting regret-weight tail and policy quality, not speed alone.

Target 120 additional *measured training minutes* per arm, with an O4 policy snapshot every 30 minutes and the same depth-two evaluator shards. Compare at equal training minutes and equal iterations after the fork; because the evaluator uses the same shard IDs, compute paired policy differences as well as individual confidence intervals. A small apparent improvement relative to individual ±0.003 intervals is not sufficient by itself. Also inspect iteration time, claim-edge fraction, risk validation, and regret-weight tails. Stop or revisit the proposal if it repeatedly loses to the control despite its faster iterations.

The existing evaluator VM remains the second active machine. The paused two-reply VM can be stopped after its logs and checkpoint are confirmed; it is not needed for the continuation. Do not destroy its disk without explicit instruction.

## Results

The source and both completed forks ran on RTX 5090 instance `55301425`; depth-two evaluation ran on instance `54992125`. The opponent-two instance `54992134` was stopped with its disk intact. Both full-size one-iteration fork smokes passed with active risk models. Each fork continued the 617-minute source for 120 measured training minutes; O4 policies were saved every 30 minutes. The dashboard is `http://127.0.0.1:18779/?view=decision` through the existing tunnel.

| Total measured training minute | Control depth-two score | Decision-aware score | Paired difference, decision minus control (95% interval) |
|---:|---:|---:|---:|
| 630 | 0.01937 | 0.01999 | +0.00062 [-0.00054, +0.00178] |
| 660 | 0.01972 | 0.01950 | -0.00022 [-0.00157, +0.00113] |
| 690 | 0.01902 | 0.02007 | +0.00105 [-0.00048, +0.00258] |
| 720 | 0.01863 | 0.01991 | +0.00128 [+0.00004, +0.00252] |

All four snapshots completed 90 paired evaluator shards. Lower is better. At the last snapshot, the decision-aware policy was slightly worse; the paired interval just excludes zero, but this is one of four comparisons and not evidence of a large effect. Across the continuation there is no convincing quality improvement. Both arms reached about 75,000 iterations by 737 measured minutes, with the treatment only 103 iterations ahead. In the matched 630–660-minute window, the treatment sampled about 60% rather than 68% of claim edges, but its iteration time improved only from about 1.011 to 0.999 seconds. The edge reduction therefore gave little wall-clock benefit, while more aggressive inclusion weights may have raised variance. This combined treatment changes both allocation weights and conditional cap size, so the data do not isolate which change caused the small late quality loss. Depth-two discovered scores are lower bounds from an approximate responder, not exact exploitability.

The [log-log work comparison](../../explainers/30_claim_recursive_q_work_comparison.md) places both continuations on cumulative-root and sampled-claim-edge axes, with the important caveat that the historical full-expansion run has no logged edge count.
