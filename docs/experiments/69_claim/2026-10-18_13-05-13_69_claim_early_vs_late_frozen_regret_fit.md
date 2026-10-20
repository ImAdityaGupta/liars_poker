# 69 claims: does regret fitting fail only late in training?

**Status:** completed frozen fitting audit, 18 October 2026. The training and depth-one evaluation queues were paused, with their resumable checkpoints and saved games retained. The audit ran entirely on the RTX 5090 trainer VM; no live training or average-policy evaluation was performed.

## Question

The D8M average improved earlier in its trajectory but is roughly flat around 53–82B cumulative sampled own-claim edges. At late updates, the regret increment is small relative to the existing cumulative prediction. More optimizer steps alone did not yield a sustained policy improvement. Is the regret network failing to learn the *targets we actually give it* late in training, or can it learn those targets about as well as it did earlier?

This test deliberately holds target construction fixed. It cannot establish that the sampled, clipped targets are good estimates of an ideal CFR+ update. A separate target-quality audit must answer that.

## Source checkpoints

Use **two full resumable trainer checkpoints from the D8M lineage**, including both regret networks and Adam states, Q, recipe, iteration and random-state metadata:

| Context | Preferred source | Reason |
| --- | --- | --- |
| Earlier, improving | The retained immutable D8M iteration-40,576 source (about 40.61B edges), or the earliest later retained D8M checkpoint from the subsequent improving stretch | D8M went on to improve materially after this point. |
| Late, stalled | The latest complete D8M checkpoint near the 78–82B evaluation window, preferably before any change to its recipe | The published average was no longer reliably improving. |

**Inventory before running.** The iteration-40,576 source is described as an immutable fork source in the [fork results](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md); this does not guarantee that the file still exists. Do not substitute an O4 policy snapshot: it lacks regret and optimizer state. If an early post-40,576 D8M checkpoint exists, prefer it so both contexts use the same update recipe; otherwise record that 40,576 lies at the transition into D8M. If no full earlier checkpoint survives, do not label a policy-only artifact an equivalent comparison. Record source paths, hashes, iteration, cumulative edges and exact configuration in the results section.

At each source, freeze both players' policies, old regret networks, Q and sampling configuration. Make an immutable copy or otherwise guarantee that a rolling save cannot replace the source while the audit runs. Do not continue training the source.

## Method

For **each source and each player update**:

1. Generate a current-iteration regret dataset **A** using the production traversal, inclusion corrections, unit regret-record weights and aggregate-then-clip target rule. Freeze the *old* regret prediction used to form every target. Record visit multiplicities, legal-action masks, correction magnitudes and row counts. Do not train Q or the strategy network during the audit.
2. Generate **B** independently under the same frozen policies and target rule, using a fresh random stream. Keep B entirely out of fitting and hyperparameter selection. Run a few independent A/B draws if cost permits; do not treat rows from one traversal as independent experimental replicates.
3. Starting from identical regret-network **and Adam** states at that source, fit on A with the production recipe: 120 steps/player, batch 4,096, LR `3e-4`. Also compare 480 × 4,096 and 120 × 16,384; these two draw the same number of rows but trade update count against minibatch noise. If the large batch is infeasible, report that rather than silently changing it. A small within-fit LR-decay variant can be added only after the three-way comparison.
4. Evaluate the old network and every fitted network on the **same A rows and same B rows**. Compute the actual production masked, legal-action-averaged squared loss, with its production row weighting. Also report pre/post action-probability distance to regret matching on the targets, action-ranking/sign changes near zero regret, and errors by player, depth, visit count and target scale. Keep the existing `e/n` diagnostic alongside these metrics, not in their place.
5. Record fitting time, row draws and distinct rows touched. Compare early and late **changes relative to their own old networks**; absolute losses are not directly comparable because target scales and visitation distributions differ. Plot A and B losses versus fitting step separately for both checkpoints, with uncertainty across independent draws where available.

B labels remain noisy and clipped. A lower B loss establishes better prediction of the *expected implemented target distribution*, not closeness to exact counterfactual regrets. Comparing two fitted models on the same B rows removes much of the evaluation noise from their difference; evaluating against each model's separate B draw would not. Fit-to-target policy distance is an audit of one update, **not** the exploitability of an average policy. A downstream fork would still be needed to claim a training improvement.

Keep A/B bounded and discard duplicate full checkpoint copies after the audit. Log the actual number of sampled own-claim edges, roots, rows and GPU seconds at both sources. We do not require the same absolute edge cost for the two contexts to diagnose relative fitting failure, but we must expose any material difference in target quality or dataset size.

## Interpretation

| Observation | What it would suggest | What it would not prove |
| --- | --- | --- |
| Production fit improves B decisions early, but barely improves or worsens them late | A late fitting/generalization problem is plausible. Try one targeted optimization or objective change in a matched continuation. | That more steps alone would help, or that the late targets are correct. |
| More steps lower A loss but not B loss, especially late | Overfitting noisy targets or drift away from visited states; prioritize target quality or regularization. | That the network lacks capacity. |
| Larger batch or within-fit LR decay helps late B loss and target-policy agreement | The optimizer's noise floor is actionable. | That a lower depth-one responder score will follow. |
| Both contexts fit B similarly, but late play stalls | The inability to fit the implemented target is a weaker explanation. Examine target variance/bias, cumulative-state history and policy evaluation. | That neural approximation is harmless at unseen infosets. |
| Early and late both fit poorly | The fitting problem is not uniquely late; revisit the objective/representation before attributing the plateau to a new late failure. | That the earlier improvement was illusory. |

## Follow-up boundary

Do **not** change training from this diagnostic alone. First establish whether early and late fitting differ on independent B and whether the difference affects regret-matched decisions. If they do, choose one matched continuation against unchanged D8M. If they do not, prioritize the complementary [target-noise audit](2026-10-16_18-12-13_69_claim_average_history_target_noise_and_regret_objective.md#experiment-2--do-we-need-more-accurate-targets-rather-than-more-fresh-states), including exact or selective CALL averaging where its measured contribution warrants the cost.

## Results

The early source was the immutable D8M fork source at **iteration 40,576, 40.61B cumulative sampled claim edges**. It lies at the transition into D8M; its subsequent continuation improved, but the source itself includes the earlier lineage. The late source was D8M's complete rolling checkpoint at **iteration 46,336, 86.69B edges**. Both had Q ready, unit regret-record weights, aggregate-then-clip targets and `3e-4` regret LR. Checkpoint SHA-256 hashes and exact root allocations are in the archived source JSON files.

Two independently seeded A/B traversal-and-fit draws were run at each source. Each A and B used approximately **5,400 player-1 roots and 21,800 player-2 roots**, yielding about **324–330k P1 rows and 560–563k P2 rows** per dataset. Each player update sampled roughly **8M own-claim edges**. The audit capped GPU traversal microbatches at **512** rather than using the saved adaptive batch; this changes batching and the precise random trajectory, not the requested number of roots or action-selection rule. It avoided an OOM encountered in the first full-scale attempt. No policy snapshots or source checkpoints were overwritten.

Both player policies remain frozen while A and B are collected. In live alternating training, player 1 is fitted before player 2's traversal; this audit's player-2 data therefore need not be identical to a live next iteration. A and B also mostly contain **different information sets**. B measures generalization to another root sample, not just repeated sampling noise at the *same* information sets.

The table reports the mean **percentage change in held-out B masked MSE from the old network** across the two draws. Positive is worse. The actual production objective is masked, legal-action-averaged MSE; row weights here are unit weights.

| Source / player | 120 × 4,096 (production steps/batch) | 480 × 4,096 | 120 × 16,384 |
| --- | ---: | ---: | ---: |
| Early P1 | **+15.0%** | +15.0% | +3.7% |
| Early P2 | **+15.8%** | +17.6% | +2.9% |
| Late P1 | **+7.3%** | +13.4% | +2.2% |
| Late P2 | **+20.3%** | +24.2% | +1.4% |

![Independent-target MSE changes across fitting steps at both checkpoints](../../figures/cfr69_frozen_fit_audit_20261018_mse.png)

**Reading the MSE plot:** every panel has its own old-network baseline at zero. Faint points are the two independent draws; solid points are their mean. Blue is the production step/batch count, orange quadruples steps, and green quadruples the batch at unchanged step count. In all four panels, the old network predicts independently generated B labels **better by MSE than the 120-step/4,096-row fitted network**. Four times as many steps do not repair this and usually make it worse. The larger batch substantially reduces the damage but does not beat the old network on B. On A, the larger batch *does* reduce MSE by about 1–5%; the production fit usually increases even its own A MSE. This pattern is consistent with noisy updates or overly aggressive fitting, but B alone cannot distinguish these from small mean increments and generalization to different infosets. It does **not** show that the old network is the better policy update.

**Why this is less surprising than it looks:** each B label is constructed from that *same old network*. Ignoring clipping, write it as `old regret + sampled increment`. The old network's B error is just the new sampled increment. A fitted network also adds a learned change based on A. Unless that change predicts the **mean** increment at B's mostly different states, it adds error rather than removing it. Near a mature policy, the useful mean can be small relative to sampling noise. The zero-change old network therefore has a built-in strong baseline in this test; its win does not mean the update should be skipped. The full A loss rising after some fits is a separate observation worth checking for overshoot or noisy minibatch optimization, but does not alone identify the cause.

The 120-step/16,384-row fits took about **0.9 seconds per player**, versus **0.3–0.4 seconds** for the production-size fits and **1.3–1.4 seconds** for 480 steps at batch 4,096. Larger batches are not free; the audit did not measure their effect on average-policy quality per wall-clock hour.

![Independent-target regret-matched policy-TV changes across fitting steps](../../figures/cfr69_frozen_fit_audit_20261018_policy_tv.png)

**Reading the policy plot:** the vertical unit is one-thousandth of total-variation distance between the fitted network's regret-matched policy and the B target's regret-matched policy. The blue/orange fits generally worsen agreement by roughly **0.0001–0.0004**; the large-batch fit is near zero change. These are small absolute changes on this visitation-weighted sample. They do not identify which decisions matter most to a best responder, or predict O4 exploitability directly.

### Conclusion

**This is not evidence of a late-only fitting failure.** The same held-out deterioration appears at the earlier checkpoint whose continuation later improved. The late P2 penalty is large, but early P2 also deteriorates substantially. Under this old-centered label construction, a production-sized fit increases held-out B MSE in both regimes; quadrupling steps does not reverse that result, whereas a larger batch sharply limits it. This does not by itself diagnose the average-policy plateau.

This does **not** imply that training without fitting would improve the policy. The targets are old predictions plus noisy new increments; a useful directional update can worsen absolute target MSE, and the earlier policy did improve despite this diagnostic. B contains independent clipped-target noise, and the network must generalize to new states. There are only two frozen updates per source, one training lineage, and no average-policy evaluation of these offline fits. Do not label the large-batch arm a new winning recipe from this result alone.

The next discriminating test is the [target-accuracy audit](2026-10-18_13-08-27_69_claim_target_accuracy_and_variance_sources.md): measure how much independent estimates of the same decision disagree **before** clipping, especially the inclusion-corrected residuals and CALL outcomes. If a proposed correction changes regret-matched decisions appreciably at acceptable cost, compare it in a matched continuation. If target estimates are already stable, then a lower/noise-annealed optimizer or a scale-aware objective deserves a direct policy test.

**Reproduction:** [audit script](../../../scripts/audit_cfr69_regret_fit.py), [VM launcher](../../../scripts/run_cfr69_frozen_fit_audit.sh), [plot script](../../../scripts/plot_cfr69_frozen_fit_audit.py). Small raw results and logs are retained locally under `artifacts/cfr69_frozen_fit_audit_20261018_v2/` and `artifacts/cfr69_frozen_fit_audit_20261018_rep2/`. The first full-scale attempt under `artifacts/cfr69_frozen_fit_audit_20261018/` ended in OOM while using the saved adaptive traversal batch; only the two capped-batch runs are used in these figures and table.
