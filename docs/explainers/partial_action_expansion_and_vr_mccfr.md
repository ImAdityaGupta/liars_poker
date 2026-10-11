# Partial action expansion and variance-reduced MCCFR

This note concerns *which actions a training traversal follows*. It is separate from [call averaging](../experiments/30_claim/2026-10-08_15-20-00_30_claim_call_value_hand_sampling.md), which averages a call payoff over possible hidden hands. Start with the [proposed experiment](../experiments/18_claim/2026-10-08_16-00-00_partial_action_expansion.md) if you want the test plan rather than the reasoning.

## What a sampled opponent action estimates

At a particular deal and public history, imagine the opponent has three legal actions. Its current policy chooses A, B and C with probabilities 0.7, 0.2 and 0.1. Suppose the values of their continuations *to us* are +1, -1 and +1. The value of reaching this opponent decision is:

```text
0.7*(+1) + 0.2*(-1) + 0.1*(+1) = +0.6.
```

The current external-sampling traversal draws one action from this policy and follows it. That sample is noisy (+1 or -1), but its mean over repeated draws is +0.6. If we instead **always follow only A**, its continuation value is +1, not +0.6: likely actions alone are not an unbiased substitute for the entire policy.

We can partly expand without that mistake. Evaluate A exactly, then draw one action from the *remaining* actions in proportion to their original probabilities. B is drawn with probability 2/3 and C with 1/3. Weight the sampled continuation by the total probability of the remainder, 0.3:

```text
estimate = 0.7*value(A) + 0.3*value(sampled remainder).
```

The result is +0.4 if B is drawn and +1.0 if C is drawn. Its mean is `(2/3)*0.4 + (1/3)*1.0 = +0.6`. We have removed the uncertainty about A while retaining an unbiased estimate of the whole opponent node. If we evaluate several top actions, add their probability-weighted values and sample once from everything left. If the remainder has zero probability, nothing needs sampling.

These probabilities must be **conditional on the opponent's sampled hand**, as in the current traversal. A belief or range over opponent hands could help *choose* which actions to expand, but it cannot replace the correct conditional policy weights in this estimator. The top set may be chosen from the frozen current policy; what matters is that the remaining actions retain nonzero sampling probability wherever their policy probability is nonzero. The recursive child-value estimates must themselves be unbiased for their continuations.

## Our actions are different

At our decision the regret update needs an estimate for **every** legal action, not just the action our current policy would choose. An apparently bad claim can be the one the network has learned incorrectly. Consequently, sampling our actions only in proportion to our current strategy risks failing to revisit them.

The GPU traverser already has an optional compromise in [`_claim_edges`](../../liars_poker/algo/neural_cfr_plus_gpu.py): include some top predicted-regret claims for certain, then sample from the other legal claims. Each sampled claim's continuation receives an inverse-*inclusion*-probability correction; the `CALL` value is always available separately. With the `"call"` baseline setting, unexpanded claims receive the **current deal's call value** as a crude default. Without it, their default is zero. The 30-claim runs used full traverser-claim expansion; the 69-claim recipes capped it. Prioritising predicted regret may save work, but a random remainder and its correction are essential to preserve coverage.

An important distinction: an unbiased *node-value estimator* does not imply the complete neural CFR+ training procedure is unbiased. Visits to deeper infosets also depend on which preceding branches were selected; the code weights those records by inverse path inclusion. Regret clipping, finite replay, network fitting and the learned average strategy add other approximations.

## What a learned action-value baseline changes

Partial expansion saves computation but can make rare, important branches very noisy. A **baseline** is a guess of each action's continuation value. Instead of sampling the whole value, we sample only the error in that guess.

For one action, let `b` be its guessed value, `p` its probability of being included, and `X` the continuation value when it is included. Use:

```text
estimated action value = b + included*(X - b)/p.
```

The action is not included most of the time, so the estimate is then simply `b`. When it is included, its observed discrepancy from `b` is scaled up. For example, if `b = 0.2`, `p = 0.25`, and an included branch returns `X = 0.6`, the estimate is `0.2 + (0.6 - 0.2)/0.25 = 1.8` when included and 0.2 otherwise. Assuming the branch's expected value is 0.6, the mean of these estimates is `0.25*1.8 + 0.75*0.2 = 0.6`. The high individual estimate looks odd, but it compensates for the three quarters of samples where that branch was not followed.

The guess **does not have to be correct** for that expectation to hold, provided it is fixed before drawing this action and the inclusion probability is correct. A better guess makes `X - b` smaller, reducing sampling variance; a poor guess can *increase* variance. If the observed continuation itself is sampled, it must also be correctly estimated. This is the [VR-MCCFR control-variate idea](https://cdn.aaai.org/ojs/4048/4048-13-7107-1-10-20190704.pdf): apply such corrections recursively so less noise flows from sampled child nodes into earlier regret updates. It can be applied at both our action-sampled nodes and the opponent's sampled nodes.

For the opponent example, an action-specific baseline can be combined with partial expansion:

```text
node estimate = sum_over_all_actions(policy_probability * baseline)
              + sum_over_expanded_actions(policy_probability * (child_value - baseline))
              + remainder_probability * (sampled_child_value - sampled_baseline).
```

The last action is drawn from the policy *conditional on being in the remainder*. The baseline terms for every action can be produced in one network batch. Expanding a high-probability action pays for an exact correction; sampling the remainder pays for one random correction. This identity holds for a fixed policy and correct conditional sampling, before CFR+'s nonlinear clipping.

In this game, a baseline model could take **both players' hands, public history and candidate action** as input. Those extra hidden-hand features are allowed because the baseline is an internal estimation device, not the acting policy. `CALL` is particularly simple: with both hands known, its payoff is already exact. A learned `Q(both hands, history, claim)` would mainly have to predict values of *continuing claims*. Our present `"call"` baseline is cheap but uses the same call value as the default for every unexpanded claim, which may be a poor guess.

## What this does not fix

- A full-history baseline reduces variance **conditional on the sampled deal**. It does not, by itself, integrate over all possible hidden opponent hands as call averaging does.
- Even an excellent baseline costs inference and training. At a large claim count, predicting every action at every row might erase the traversal savings unless outputs are efficiently batched.
- Probability alone is not the ideal rule for where to spend extra expansion: a low-probability action with a large or uncertain baseline error may matter more than a predictable high-probability action. The simple top-probability scheme is a first control, not necessarily the final allocation.
- The source paper's unbiasedness result concerns correctly sampled counterfactual-value estimates. It does **not** establish that our neural regret fitting, clipping and average-network construction inherit a convergence guarantee.

The practical next step is deliberately modest: test partial opponent expansion on the exactly evaluable 18-claim game, first without a learned baseline; only then test whether an action-value model improves exploitability **per hour**. See also [learned history baselines](learned_history_baselines.md) for a longer discussion of the VR-MCCFR connection to outcome sampling.
