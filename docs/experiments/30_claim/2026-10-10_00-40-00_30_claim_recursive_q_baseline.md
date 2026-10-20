# 30 claims: recursive action-value baseline

**Status (10 October 2026): both planned arms complete.** Own-only stopped at 120 measured minutes; recursive Q reached 540 minutes and 47,616 iterations. An O4 fit stopped at 90 minutes with a non-finite gradient; the fit was moved to a fresh subprocess and the arm resumed from its checkpoint. The rented RTX 5090 is instance `54992134`; the RTX 4060 Ti evaluator is `54992125`.

The 90-minute frozen features, legal targets, and weights passed finite checks, and the same 5,000-step O4 fit completed in a fresh process, both alone and with the trainer checkpoint loaded. The original gradient failure therefore remains unexplained at the numerical level. The operational failure was clear: O4 fitting ran in the long-lived trainer process, and an uncaught fit error stopped training and prevented snapshot delivery. O4 fitting now runs in a separate process with one fresh-process retry; its lower-learning-rate retry also uses a different batch seed. The resumed fit published the 90-minute policy and training passed 90 minutes. The snapshot and checkpoint were preserved throughout.

Trainer run: `/root/liars_poker/artifacts/cfr30_recursive_q_20261010`. Its `prefix`, `own`, and `recursive` directories hold separate logs, summaries, snapshots, and rolling checkpoints. `tmux` session `cfr30_recursive_train` runs [`launch_cfr_plus_30_recursive_q.sh`](../../../scripts/launch_cfr_plus_30_recursive_q.sh); `cfr30_recursive_pub_own` and `cfr30_recursive_pub_recursive` send completed O4 policies to the existing evaluator inbox. The evaluator's `cfr30_av_eval` session scores those policies with matched shard IDs. These lines describe the launch, not an outcome.

Dashboard: `http://127.0.0.1:18779/` defaults to this recursive-Q comparison; `?view=previous` retains the earlier C0/CQ comparison. If the local tunnel disconnects, run `powershell -ExecutionPolicy Bypass -File .\scripts\tunnel_cfr_plus_30_action_value_fork.ps1` from the repository root. The dashboard is read-only and does not affect either job.

The common prefix completed at 5.00 measured minutes and 837 iterations. At the own-only fork, the initial Q passed its validation gate (MSE 0.185 versus 0.984 for zero on 20,000 held-out labels); this checks sampled-return prediction, not policy quality. Remote GPU smoke tests covered the recursive backup on both seats and checkpoint round trips. The [standalone visual explanation](../../explainers/recursive_q_30_claim_walkthrough.html) distinguishes Q from action selection and the average playing policy.

### Results, 10 October

![Depth-two scores and paired Q-baseline comparisons](../../figures/experiment_cfr_plus_30_recursive_q_results.png)

The dashed C0/CQ series belongs to an **earlier 30-minute shared-prefix fork**; the solid own/recursive series belongs to this experiment's **five-minute shared-prefix fork**. Comparisons within each pair are controlled; comparisons across pairs are not. The plotting data and script are in [`plot_cfr_plus_30_q_baselines.py`](../../../scripts/plot_cfr_plus_30_q_baselines.py).

All values below are depth-two discovered exploitability, not exact exploitability. The two arms used matched evaluator shards. The paired difference is recursive minus own-only; negative favors recursive.

| Measured training minutes | Own-only | Recursive | Paired difference, 95% CI |
| ---: | ---: | ---: | ---: |
| 60 | 0.03144 | 0.03097 | −0.00047 [−0.00354, +0.00260] |
| 90 | 0.02861 | 0.02687 | −0.00174 [−0.00469, +0.00121] |
| 120 | 0.02768 | 0.02408 | −0.00361 [−0.00666, −0.00055] |

Recursive Q reached **0.01963 at 540 minutes** (90 shards; individual 95% half-width 0.00311). It was approximately flat at 0.023 across 210–300 minutes, but then improved: the paired 540-minus-300 difference was **−0.00313** with nominal 95% interval **[−0.00583, −0.00043]**. Relative to 120 minutes, the paired change was −0.00445 [−0.00767, −0.00123]. This does not show an irreversible late plateau. The 480-to-540 difference, −0.00123 [−0.00258, +0.00012], is not individually decisive. These intervals are exploratory because we inspected many snapshots.

Own-only stopped at 120 minutes, so there is **no matched late control** and no basis to attribute the later gain specifically to recursive correction rather than continued training. At 120 minutes the paired arm difference excludes zero; at 60 and 90 it does not. The recursive Q validation MSE at 540 minutes was 0.02899 versus a zero-predictor MSE of 0.94762, but predictive MSE alone does not establish reduced regret-target variance or stronger policies. The previously selected 30-claim policy scored 0.01245 against this style of depth-two responder at 1,110 minutes, and 0.01720 against an exact BR; the new policy is not yet the best measured 30-claim policy. Their recipes and compute budgets differ, so that is context, not a controlled comparison.

For the later risk-guided version of this same `30/12/6` recursive-Q recipe, the [work-axis comparison](../../explainers/30_claim_recursive_q_work_comparison.md) shows how much of full traverser claim expansion remains and why the historical full-expansion run cannot be compared at equal logged claim edges.

### Q cost and replay turnover

The periodic Q **optimizer fitting** is small: 107 logged refreshes averaged 0.447 seconds each, totaling 47.83 seconds, plus about 0.86 seconds for the fork fit. Against 540 measured training minutes, that is about 0.15% additional time. Measured training minutes exclude refresh and policy-snapshot work. Q **inference and replay collection occur inside traversal**, so their cost is not in that 47.83-second figure.

In the matched 60–120-minute interval, with mean roots about 1,183 for P1 and 4,730 for P2 per iteration:

| Arm | Iteration s | Traversal s | Regret fit s | Strategy fit s |
| --- | ---: | ---: | ---: | ---: |
| Earlier C0, zero Q | 0.4497 | 0.2986 | 0.1171 | 0.0339 |
| Earlier CQ, own Q | 0.4780 | 0.3263 | 0.1171 | 0.0345 |
| New own-only Q | 0.4867 | 0.3344 | 0.1172 | 0.0350 |
| New recursive Q | 0.4933 | 0.3416 | 0.1173 | 0.0343 |

Within the earlier matched fork, adding own Q and its replay handling increased mean iteration cost by about 28 ms (6.3%), almost entirely in traversal. Within the new matched fork, adding the opponent backup increased it by about 7 ms (1.4%). Do not subtract C0 from the new recursive arm as if the two forks had a common checkpoint. These differences combine inference and data-handling effects and are not a microbenchmark of the Q forward pass.

Over the whole recursive continuation, mean logged iteration cost was 0.686 seconds: 0.527 traversal, 0.118 regret fit, 0.042 strategy fit. As roots ramped up, the final 510–540-minute interval averaged 1.158 seconds: 0.985 traversal, 0.118 regret fit, 0.054 strategy fit. Thus traversal, which contains Q inference, dominated late cost.

One **unsaved** iteration from the completed 540-minute checkpoint generated 10,998 Q labels. Since every tenth iteration sends labels to validation, the 200,000-row training ring can retain only roughly 20 such late iterations, around 23 seconds at the logged late iteration rate. Refreshes are five training minutes apart. The exact age varies with roots and state reach, but most copied labels are overwritten before the next fit. This may be intentional recency rather than a quality bug; it does expose an untested coupling between replay capacity, fitting cadence, and wasted record-copy work. Before a long hyperparameter sweep, log rows added per iteration and measure validation error **by seat/depth/action** plus actual regret-target variance. Then compare a larger replay window and/or more frequent Q refreshes on matched forks. More Q steps alone cannot recover rows already overwritten.

## Question

Does applying our learned action-value baseline at *opponent* nodes, then backing up the corrected values recursively, make the `30/12/6` partially expanded neural CFR+ recipe learn a better average policy per hour?

The [first 30-claim Q fork](2026-10-09_18-14-10_30_claim_first_decision_full_q_fork.md) uses Q at traverser nodes only. The capped traversal saved about 33% of traversal time in an early profile, but the resulting policies were behind the older full-expansion run at similar iteration counts. At 60 measured minutes, the own-only Q fork scored 0.03630 against depth two versus 0.03709 for its zero-baseline control; the paired interval for their difference included zero. Better prediction of selected-edge returns did not establish a policy improvement.

## Why the existing Q can be reused

The Q input constructed in [`neural_cfr_plus_gpu.py`](../../../liars_poker/algo/neural_cfr_plus_gpu.py) contains player 1's rank counts, player 2's rank counts, and public-history bits. Its training labels, collected at nodes where the **actor is the traverser**, are action returns from that actor's perspective. The public history determines whose turn it is. The fixed ordering of the two hand vectors also preserves seat information.

At a node where the actor is the *opponent* in the current traversal, Q still predicts the actor's return. For a zero-sum terminal payoff, the traverser's baseline is the **negative** of that prediction. There is no inherent positional-information mismatch. The model may be less accurate on the states or actions encountered in this use, so measure that; do not introduce a new architecture or replay scheme at the outset.

The current Q replay contains selected **traverser** claim returns from updates of both players. It does not need new labels merely to predict the other player's turn: that turn is a traverser turn in updates of the other seat. Existing labels come from changing policy profiles and a particular sampling distribution. These are possible sources of prediction error, but the corrected estimator remains unbiased if Q is inaccurate and is held fixed before each sampled action.

## Estimator and implementation boundary

Keep the same own-action schedule, priority selection, inclusion probabilities, and exact `CALL`. At an opponent node under a frozen current policy `sigma`, one action `a*` is sampled from `sigma`. Let `B(a)` be Q's action value converted to the **traverser's** payoff, and let `V_child` be the already corrected value of the sampled child. The proposed backup is

```text
V_opponent = sum_legal sigma(a) * B(a) + V_child - B(a*).
```

Use the exact terminal payoff as `B(CALL)` where legal. If `CALL` is sampled, `V_child` equals this payoff and its correction is zero. If all baselines are zero, the formula returns `V_child`, reproducing the current opponent backup. The next traverser layer then receives the corrected `V_opponent` and applies its existing own-action inclusion correction. This recursively propagates the correction through alternating layers. With more than one opponent action sampled, the weights would change; **do not change opponent sampling in this first experiment**. See the [VR-MCCFR paper](https://arxiv.org/abs/1809.03057) and the [scaling explainer](../../explainers/next_steps_recursive_baselines_best_response_and_resolving.md).

The Q network is frozen during each traversal iteration, as in the current fork, and may be refreshed between iterations. Correct both seats' traversals with the same actor-to-traverser sign rule. Do not feed either player's private hand into the playing regret or average-policy networks.

## Initial checks before a training run

1. **Zero-baseline equivalence.** In this check, set `B=0` for **every** action, including `CALL`, rather than using the production exact-call baseline. On fixed dealt hands, policies, seeds, and sampled actions, the new opponent backup should reproduce the present opponent backup, regret records, and returns to numerical precision. Check both traverser seats, sampled `CALL`, sampled raise, and a raise followed by another opponent node. This isolates plumbing and sign mistakes.
2. **Known-value check on a small spec.** Freeze nonuniform policies on a toy game whose continuation values can be enumerated. Check Q-to-traverser sign conversion and the sampled estimator's expected *unclipped* action values against the enumerated values. Use a deliberately imperfect nonzero baseline too: its errors should alter variance, not the expectation. This is a correctness check for sampling and backup, not an exploitability experiment.
3. **Frozen 30-claim diagnostic.** Load a saved Q-equipped checkpoint. Draw a manageable panel of reached full-history states and actual dealt hands across seats, depth, and `CALL` probability. Hold the policy and Q fixed. For each state, repeat opponent sampling and downstream continuations with matched random inputs under (a) existing own-only Q and (b) recursive Q. Measure state-value and *unclipped regret-vector* variance, including the high-variance tail, before any fitting or clipping. Compare Q predictions with separate repeated-rollout estimates of the current policy's action returns on a smaller held-out subset. Stratify errors by actor seat and depth. Start with a small timed panel before scaling this audit; exact BR values are **not** Q targets, since Q predicts the current policy's continuation.

A lower Q return MSE is not the audit's success criterion. The goal is reduced downstream noise in regret increments. In the earlier 18-claim audit, Q removed most variance attributable to own-action inclusion while barely changing total state-value variance; opponent and later continuation noise remained.

## Training comparison

The **primary comparison starts from scratch**, not from the latest CQ policy. Recursive correction can change early regret targets, which in turn changes later regret fitting, policy trajectories, Q-label distributions, and the average strategy. A late fork would miss these effects and would inherit a policy trained under the own-only estimator.

Train one common new prefix with the chosen capped recipe and collect Q labels from the beginning. The launched run uses a **fixed 5-minute warm-up** and fits the initial Q independently from the same replay and RNG state at the fork; check its validation gate before interpreting the early curves. Both arms share the same trainer, replay, and RNG state until this point. If useful, a **separate short pilot** may fork the latest resumable CQ checkpoint to check memory, inference cost, and whether frozen Q reduces regret noise. That pilot is not the policy-quality verdict. A policy snapshot alone cannot serve as a fork source; the checkpoint must include the trainer, Q model, optimizer, replay, and RNG.

| Arm | Own-action estimator | Opponent backup | Q fitting |
| --- | --- | --- | --- |
| Own-only control | Existing learned Q and inclusion correction | Existing sampled child | Existing replay and refresh |
| Recursive Q | Same | Corrected formula above | Same replay, refresh, and initial Q state |

Both arms start from the **same fresh-prefix checkpoint**, including random state. Keep the 30-claim spec, `30/12/6` caps, top-two priority, random remainder, root ramp, learning-rate rule, regret and strategy fitting, and O4 refits fixed. Continue each arm for at least **120 measured training minutes total**, saving policies every 30 minutes and a rolling resumable checkpoint; extend if the curves are still separating or the paired evaluation is inconclusive. The new branch may subsequently learn a different Q because corrected training returns change; the frozen-policy audit isolates the immediate estimator effect.

The primary policy comparison is the **final** O4 average policy, using the same 90 depth-two shard IDs and weighted-hand sweeps for both arms. Plot every post-fork snapshot against total measured training minutes, iterations, and cumulative roots. Estimate the paired difference from matched sweeps for each seat; report the 95% Monte Carlo interval. If the final difference is close to that interval's width, allocate more evaluation sweeps before declaring a winner. Depth-two evaluation remains a lower bound on exact exploitability. Only a substantial, persistent improvement warrants an expensive exact BR of a final 30-claim snapshot.

Log traversal, Q inference and fitting, regret and strategy fitting, total iteration and actual elapsed time; measured training in the existing runner excludes Q-refresh and snapshot/O4 time. Record regret rows, inclusion-weight ESS, Q validation by actor/depth where possible, and variance diagnostics from the frozen audit. Compare quality per **actual GPU hour** as well as per measured training minute. The older full-expansion trajectory is useful context, but it differs in settings and hardware and is not a matched control for the opponent correction.

## How to read the outcome

| Observation | Interpretation and next step |
| --- | --- |
| Frozen regret variance falls and average exploitability improves per hour | Recursive correction is a credible route to narrower own-action caps at 30 claims. Repeat from an earlier common prefix, then test another seed. |
| Variance falls but policy does not improve | Inspect extra inference cost, residual root/deal noise, clipping, and regret fitting before changing the action schedule. |
| Q is inaccurate on opponent-node actions and variance rises | Improve Q coverage or refresh under the current policy; a zero or gated opponent baseline remains a safe control. |
| Frozen means differ materially or `B=0` changes returns | Fix the estimator before attributing policy results to learning. |

This experiment does **not** by itself resolve reach weighting or neural regret fitting. It tests whether correcting sampled continuations reduces one important source of noise in the recipe we currently use.

## Compute plan

The small-spec checks and a short frozen diagnostic need no extra rentals. With two existing machines, use the faster GPU for both training arms **sequentially** and the other for depth-two evaluation, provided it can run the evaluator. Two equivalent trainer GPUs would shorten elapsed time but add machine-to-machine throughput differences; they are optional after the correctness and frozen-variance checks. Check that Q inference at opponent nodes fits VRAM before committing to the full fresh run. Retain the shared-prefix checkpoint and both policies and logs throughout the comparison.
