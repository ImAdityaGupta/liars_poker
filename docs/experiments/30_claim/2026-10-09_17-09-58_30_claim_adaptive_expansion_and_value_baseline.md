# 30-claim adaptive expansion with a value baseline

**Status:** short operational pilot complete; no policy-quality result yet.

## Question

Can partial expansion of our claim actions, corrected with a learned action-value baseline, yield a less exploitable 30-claim O4 average policy per GPU-hour than full expansion? This is a step toward 69 claims, where full expansion is much more expensive.

## Recipe to test

Start from scratch with the 30-claim neural CFR+ recipe used in `scripts/run_cfr_plus_30_5090.py`: same game, seed, networks, regret and strategy fits, learning-rate and root schedules, reservoirs, and O4 refits. Keep the opponent's **one sampled action** unchanged and keep terminal-call averaging off. At each of our traverser decisions, expand up to 20, 10, then 6 legal *raising* claims on the first, second, and later decisions respectively; expand all claims if fewer remain. Evaluate `CALL` separately. When sampling, guarantee the two highest predicted-regret claims and fill remaining slots uniformly without replacement from every other legal claim. Every nonpriority claim must retain positive inclusion probability. Log actual edge counts and inclusion-weight effective sample size; the numeric budget is a starting hypothesis, not a tuned result.

For a sampled action with inclusion probability `p`, use `b + included * (return - b) / p` as its value estimator. `p` is its selection probability, **not** its policy probability. Begin with `b=0` while the action-value model has insufficient data, then periodically train/refresh a model of action values conditional on both hands and public history. Freeze that model within an outer iteration. Log its held-out residuals and inference cost. Retain a zero-baseline fallback if the learned baseline has worse measured corrected-target variance or too much inference overhead. A static model trained on a different policy is not the intended treatment. Neither the correction nor a good baseline guarantees unbiased clipped/fitted CFR+ updates.

## Short operational pilot

Before any long run, use a small root batch and a few genuine 30-claim GPU iterations to check tensor shapes, finite losses, nonzero inclusion probabilities, action-value loading/refresh, GPU memory and checkpoint/resume. Profile traversal, fitting, baseline inference, expanded/full own-claim edges, generated rows, regret-buffer occupancy, and iteration time. This is an engineering gate, **not** an estimator-variance study or a claim of policy improvement. If baseline inference eliminates the traversal saving, or the regret buffer overflows, stop and revise the recipe rather than launching the long run.

The current code already supports priority-plus-random action sampling and loading a *fixed* action-value model. It does **not** yet implement periodic action-value training/refresh. The pilot must not silently substitute a fixed model for the proposed treatment; if refresh is not ready, report that explicitly and limit the pilot to the sampler/zero-baseline path.

## Evaluation after the pilot

Save resumable checkpoints and all O4 average-policy snapshots. Evaluate snapshots with common depth-2 shard IDs, paired against archived full-expansion policies. Plot discovered exploitability with confidence intervals against actual GPU-hours, measured training minutes, cumulative roots by player, cumulative expanded own-claim edges, and iteration count (diagnostic only). Historical policies on different hardware are **context**, not a controlled per-hour comparison; use a brief full-expansion throughput measurement on the rented GPU to anchor the cost comparison if feasible. For a promising result, obtain a streaming exact best response and a second seed before claiming an improvement. Only then consider changing opponent-action expansion.

## Interpretation

- Fewer edges but no wall-time saving: sampling/inference overhead negates the benefit.
- More iterations per hour but worse average policy: corrected targets or model bias/noise cost more than saved compute.
- Better depth-2 score at similar cost: promising, but depth-2 is a lower bound and may mis-rank policies; confirm with exact BR.
- A failed short operational pilot says nothing about long-run policy quality.

## Operational pilot, 9 October 2026

The first new rental failed to build its container and was destroyed without receiving data. A second rental stalled during image download and was also destroyed. An unused extra rental was discovered during the final account check, stopped, and destroyed. The pilot ran instead on the existing RTX 4060 Ti 16 GB VM (`54992125`), using the actual 30-claim networks and fitting recipe, one opponent sample, and two iterations per arm. The first iteration warmed up CUDA; the table reports the **second** iteration only. Each arm starts from the same seed, but sampling causes its network state and generated rows to diverge after the first update. These are rough engineering timings, not a matched statistical comparison.

| Roots/player | Own-claim budget | Arm | Expanded/full claim edges | Regret-weight ESS fraction | Traversal seconds | Iteration seconds |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 64 | full | full | 1.000 | 1.000 | 0.132 | 0.494 |
| 64 | 20/10/6 | sampled | 0.795 | 0.172 | 0.115 | 0.374 |
| 512 | full | full | 1.000 | 1.000 | 0.727 | 1.228 |
| 512 | 20/10/6 | sampled | 0.832 | 0.351 | 0.642 | 1.206 |
| 512 | 12/6/4 | sampled | 0.606 | 0.077 | 0.351 | 0.904 |

The `20/10/6` budget skips only about 17% of claim edges at 512 roots, yielding little traversal saving. `12/6/4` skips about 39% and nearly halves this tiny pilot's traversal time, but its regret-weight ESS falls to about 0.08 and its largest observed weight exceeds 1,200. That is a warning about noisy targets, not proof of worse average-policy learning. All arms produced finite losses. The sampled-arm checkpoint saved and reloaded, and the peak reserved VRAM stayed below 6 GiB; the VM had 93 GB free after the pilot.

The third arm loaded a **zero-output** action-value network to measure its inference overhead, not a trained baseline. For the tighter budget it took 0.353 traversal seconds versus 0.351 without that model in the second iteration, but two iterations are too few for a reliable overhead estimate. The pilot does **not** test variance reduction from learned `Q`, periodic `Q` refresh, O4 fitting, or exploitability. The old 18-claim frozen-baseline result is not evidence that the new baseline will work here.

**Decision:** do not launch the long run yet. The original budget saves little; the tighter one is promising for throughput but needs a refreshed, validated action-value baseline and an explicit check that it improves corrected-regret target variance enough to offset the low ESS. Local pilot summaries are in `artifacts/cfr30_expansion_pilot_summary_64.json`, `artifacts/cfr30_expansion_pilot_summary_512.json`, and `artifacts/cfr30_expansion_pilot_summary_512_tight.json`. The runnable pilot is `scripts/pilot_cfr_plus_30_adaptive_expansion.py`.

The pilot VM was stopped after copying the summaries. Both original VMs (`54992125`, `54992134`) are stopped; no new rental remains.

See [expansion mechanics](../../explainers/partial_action_expansion_and_vr_mccfr.md) and [the broader test plan](../../explainers/30_claim_action_expansion_test_plan.md).
