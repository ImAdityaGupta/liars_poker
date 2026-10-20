# Testing action expansion at 30 claims

**Status: broader design, superseded for the first run by the [focused adaptive-expansion experiment](../experiments/30_claim/2026-10-09_17-09-58_30_claim_adaptive_expansion_and_value_baseline.md).** The staged controls below are possible follow-ups, not prerequisites for its short operational pilot. The aim is to find a traversal that yields a less exploitable *average policy per GPU-hour* while retaining a credible path to 69 claims. Historical 30-claim curves are context, not an equal-time control across GPUs and recipes.

## What changes when an action is expanded?

At one of **our** decisions, CFR+ needs a value for every legal claim to form the regret vector. The current 30-claim trainer expands every legal claim, while `CALL` is evaluated separately. For a sampled claim with inclusion probability `p`, its value estimate is `b + included * (return - b) / p`. The baseline `b` is zero unless another mode is selected. Top predicted-regret claims may be included for certain; the other legal claims must retain positive inclusion probability. This is implemented in `_claim_edges` and the backward pass of [`neural_cfr_plus_gpu.py`](../../liars_poker/algo/neural_cfr_plus_gpu.py). An unbiased value estimate *before* clipping does not make the clipped, network-fitted CFR+ procedure unbiased.

At an **opponent** decision, the current traversal samples one action from that opponent's policy conditional on their sampled hand. Here we need the policy-weighted *mean* of continuation values, not a separate regret for each opponent action. We may expand a likely action and sample once from the remaining probability mass:

```text
estimate = sum(expanded_action_probability * expanded_value)
         + remainder_probability * value(action sampled from conditional remainder)
```

Expanding the likely action but discarding the remainder is biased. The existing `top_one_plus_tail` mode performs the two-branch version. Extra opponent branches can create many more downstream traverser rows and replay work; their cost is not just one extra policy evaluation. A learned action-value baseline could replace each continuation value by `baseline + correction` on either axis, but a bad or stale predictor can increase variance. See [partial expansion and VR-MCCFR](partial_action_expansion_and_vr_mccfr.md) and the [VR-MCCFR paper](https://arxiv.org/abs/1809.03057).

**Call averaging is a separate axis.** It integrates over possible opponent hands for a terminal call; it does not choose which claim branches to traverse. Keep it off in the first expansion comparison so we can attribute effects.

## What the earlier tests establish

The [18-claim pilot](../experiments/18_claim/2026-10-08_16-00-00_partial_action_expansion.md) found that own-action cap four was far worse than full expansion after 20 minutes. Its top-opponent-action-plus-tail follow-up produced many more rows and lower effective sample weight without a fixed-time average-policy gain. A frozen learned action-value baseline reduced one offline variance measure slightly but worsened the matched training continuation. These are warnings, **not** proof that moderate, adaptive sampling fails at 30 claims. In particular, those short runs did not test a state-dependent own-action budget or a refreshed baseline.

## First decide what an adaptive budget means

Let `A(I)` be the number of legal *raising* claims at a traverser information set and `d` the traverser's decision number along the sampled history. Start with a predeclared budget

```text
B(I) = min(A(I), max(4, ceil(rho[d] * A(I)))).
```

When few claims remain, this automatically expands all of them. `CALL` remains separate. Two useful starting profiles are `rho = (1, 0.5, 0.25, ...)` (fully expand the first traverser decision) and `(0.5, 0.25, 0.25, ...)` (cheaper first decision). These numbers are **candidates**, not tuned facts: a frozen-policy pilot must report actual expanded-edge fractions, GPU time and regret-target noise for each. An extra early claim creates an entire descendant tree, so broad first-turn coverage may be the most expensive part of the traversal.

Use only robust game structure to set the budget: legal action count and decision depth. Do not permanently remove a legal claim because it is far above the previous claim, rarely played, or assigned low probability by today's network. In CFR+, an apparently bad action may be a network error we need to discover. When `B < A`, reserve at least one slot for a random draw from **all** non-guaranteed legal claims. The current top-regret-plus-uniform-remainder sampler gives nonpriority claims inclusion probability `random_slots / remaining_claims`; log the resulting weights. Early in training, when regret predictions are unreliable, a larger random share is safer than making priority selection almost deterministic.

## Stage 0: frozen-policy estimator and throughput pilot

Use one early and one late saved 30-claim **current regret policy**. Freeze each policy, root/deal stream and network weights. On sampled states, compare the same root seeds under full own expansion, the two budgets above, and top-regret-plus-random selection. Separately compare ordinary one-action opponent sampling with `top_one_plus_tail` while keeping our actions fully expanded. For a small set of states, repeat independent traversals many times to estimate the reference *mean regret vector* and each estimator's variance; one noisy full traversal is not ground truth.

Report by player, public depth and legal-action count: traverser and opponent edges, descendant rows, iteration/traversal seconds, replay occupancy, fitting time, inclusion-weight ESS, regret-vector error and the estimated change in **clipped** targets. Also measure how much extra regret data the opponent split produces relative to the fixed 24-step fitting budget and 2M-per-player regret buffers. Reject a configuration that overflows a required no-overwrite buffer or saves too little GPU time to compensate for its extra noise. Unit-check the inclusion probabilities and opponent-tail weights against exactly enumerated small states before a long run.

This stage distinguishes three possible outcomes: (1) little traversal saving, so sampling is not worth it; (2) useful saving but much noisier targets, motivating a baseline; (3) useful saving with tolerable target noise, motivating training. It does **not** establish which average policy will be best.

## Stage 1: from-scratch training, our actions only

Use the same 30-claim spec, seed, initial network weights, O4 refits, regret/strategy fits, reservoirs, root-ramp recipe and evaluation seeds for every arm. Run **one training process at a time on the same GPU**; concurrent arms would make elapsed-time comparisons depend on contention. Keep the historical full-expansion run on the plots for context, but do not use it as the causal control.

| Arm | Our claims | Opponent claims | Purpose |
| --- | --- | --- | --- |
| F | Full expansion | One policy sample | Fresh control on the same hardware. |
| U | Chosen adaptive budget, uniform random claims | One policy sample | Is a state-dependent amount of sampling worthwhile? |
| P | **Same budget as U**, part top predicted-regret claims and part uniform remainder | One policy sample | Does prioritisation add anything at equal expected edge count? |

The Stage 0 pilot chooses **one** of the two depth profiles before these runs. A short fixed-count-cap pilot can help check whether adaptivity itself matters, but it should not become another full-length arm without evidence. All arms start from scratch rather than forking a late policy, because early sampling changes the entire trajectory. Give each an initial 300 measured training minutes for safety and throughput checks; do **not** declare a winner from this alone. Continue F and viable adaptive arms into the late regime (roughly 900–1,350 measured minutes) where the existing 30-claim runs flattened. Save resumable checkpoints and all average-policy snapshots.

The existing root ramp is keyed to **measured training time**. Using it unchanged is a fair test of complete recipes per training hour: faster arms may complete more iterations at the same root count *per iteration*. It is not an isolation of sampling noise at equal iterations. Stage 0 supplies that isolation. Log both actual GPU/elapsed time and measured training time, because O4 and checkpoint overhead are excluded from the latter.

## Stage 2: opponent expansion, then the interaction

Keep our actions **fully expanded** and compare F with one new arm O using `top_one_plus_tail` on opponent decisions. This isolates the second expansion axis. If its extra descendant rows mostly have tiny weights, a fixed 24-step fit may underuse the generated data: first report the drop-in, fixed-fit result, then consider a separately labelled fit-budget adjustment rather than quietly changing F's settings. A cost-aware variant that expands an opponent action only when its estimated variance reduction justifies the extra subtree is a later hypothesis, not the initial control.

Only if O improves average-policy quality per hour should we combine it with the better of U/P. Otherwise, adding opponent branching to a sampled-own-action run creates a hard-to-interpret, multiplicative cost. The earlier 18-claim B/D result makes this a higher-risk stage than the own-action comparison.

## Stage 3: variance-reduced baselines, if sampling shows headroom

Before another training arm, audit a frozen 30-claim policy: estimate the variance of the *whole corrected regret vector* with zero, dealt-call and a candidate `Q(own hand, opponent hand, public history, claim)` baseline. Include the cost of baseline inference and the residual error for rarely sampled claims. A strong predictor should be refreshed as the training policy changes; the earlier 18-claim frozen-`Q` continuation became worse despite a small offline variance reduction. Freeze baseline parameters within each traversal/outer update so that claim inclusion remains correctly corrected. Do not use an offline state-value variance reduction alone as the success criterion.

If the audit shows material net variance reduction, fork a sampled-action arm against an otherwise identical zero-baseline control. The [baseline literature](https://proceedings.mlr.press/v119/davis20a.html) supports the estimator idea, not convergence guarantees for our neural CFR+ implementation.

## How to decide

The **primary** result is exploitability of the saved O4 average policy against a common evaluator, by *actual GPU-hour or rental cost* on the same hardware. Evaluate every 30–60 training minutes with shared depth-2 shard IDs and report paired differences and both seats; obtain streaming exact BR for a promising final policy and its same-time control. Depth-2 scores are lower bounds and can mis-rank nearby policies. A second seed is needed before treating a small winner as robust.

Plot depth-2 score against training/GPU time, cumulative roots **by player**, cumulative expanded traverser-claim edges, and cumulative opponent continuations. Plot iteration count only as a diagnostic: one fully expanded iteration does far more work than one sampled iteration. Edge count is a useful exposure measure, not a substitute for time or statistical efficiency; early and late edges have different descendant costs. Keep the root schedule and learning-rate schedule explicit on every plot.

If U/P loses despite more iterations per hour, diagnose whether the corrected targets have too much variance or whether the saved compute never translated into substantially more roots/updates. If O loses, examine row inflation, ESS and fit-buffer pressure before concluding opponent partial expansion is intrinsically bad. A win at 30 claims would justify a cautious 69-claim pilot; a loss suggests that simple capped neural CFR+ needs better variance control or a different large-game approach. None of these tests implies that legal but rarely chosen claims can be dropped entirely.
