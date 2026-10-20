# Next steps for scaling: recursive baselines, stronger best responses, and re-solving

**Status: section 1 updated with 30-claim results, 11 October 2026; sections 2–3 remain plans.** These are three separate projects. The first changes how we *train* a policy; the second changes how we *measure* a saved policy; the third changes how a saved policy *plays*.

## Where we stand

Our best fully neural 18-claim policy has exact exploitability 0.000826. One selected 30-claim policy has exact exploitability 0.017200; its depth-two best responder found about 0.01245, with Monte Carlo uncertainty. The modern 30-claim recipe is useful, but its regret targets are sampled conditional advantages fitted into yesterday's neural cumulative regrets. They are not exact tabular CFR+ updates. The older 69-claim results came from a different recipe and weak approximate best responders, so they do not establish the limit of today's method. See [best policies by spec](best_policies_by_spec.md), the [30-claim exact BR](../experiments/30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md), and the [regret-unit bridge](neural_cfr_plus_regret_units_and_bridge.md).

The near-term question is whether better sampling lets a neural CFR-style learner keep improving as the game grows. We also need an evaluator that can discover multi-step weaknesses without exhaustive enumeration. At 30 claims, the exact solver gave us a calibration point; at 69 claims, streaming can control memory but cannot remove the exponential number of public histories.

## 1. Recursive learned baselines for training

### What the first Q experiment implemented

The 30-claim fork expands every own claim at each player's first traverser decision, then caps claims at 12 and 6. It always evaluates `CALL`. At capped traverser nodes, it predicts a value `b(h,a)` for every claim from a network that sees both dealt hands and the public history. If claim `a` is selected with inclusion probability `p(a)`, its estimated value is

```text
estimated_value(h,a) = b(h,a) + (sampled_child_value - b(h,a)) / p(a).
```

Unselected claims retain `b(h,a)`. The model is an estimator, not the playing policy; allowing it to see both hands is legitimate provided the sampling correction remains valid. The code is in [`neural_cfr_plus_gpu.py`](../../liars_poker/algo/neural_cfr_plus_gpu.py) (`_learned_action_values` and the reverse traversal) and [`action_value_baseline.py`](../../liars_poker/algo/action_value_baseline.py). The fork's settings and first paired result are in the [30-claim Q experiment](../experiments/30_claim/2026-10-09_18-14-10_30_claim_first_decision_full_q_fork.md).

This is a **local own-action baseline**. Ordinary opponent nodes still choose one action and pass its sampled child return upward. The optional `top_one_plus_tail` opponent mode expands extra branches but also lacks a learned correction for the remaining sampled mass. Thus a selected own claim still receives a noisy continuation, even when Q predicts that claim's *mean* perfectly. The Q replay stores a limited number of selected-edge returns, including noise from deeper sampling. It mixes data from earlier policies, and the five-minute refresh is gated by held-out return MSE versus zero. That gate tests prediction of observed labels; it does not test variance of corrected regret targets or policy quality.

At 18 claims, a frozen-policy Q audit removed about 83% of the *reducible inclusion-sampling variance* but only about 6.8% of the state-value estimator's total variance. Much of the remainder was continuation noise. A subsequent frozen-Q training branch was worse than its zero-baseline control. These results argue for measuring end-to-end variance and refreshing Q, not merely increasing its size. See the [action-baseline pilot](../experiments/18_claim/2026-10-08_16-00-00_partial_action_expansion.md).

### What a recursive estimator would do

For a node `h`, let `sigma(a)` be the policy being evaluated and `p(a)` the probability of sampling action `a`. Let `V_hat(child)` itself be the *corrected* estimate returned by the child. At each node, including opponent nodes, compute

```text
Q_hat(h,a) = b(h,a) + 1[a sampled] * (V_hat(ha) - b(h,a)) / p(a)
V_hat(h)   = sum_a sigma(a) * Q_hat(h,a).
```

At an opponent node sampled from `sigma`, `p(a) = sigma(a)`; the sampled continuation corrects the sum of baseline predictions over all legal opponent actions. At a traverser node, use each selected claim's known inclusion probability, retaining exact `CALL` and optional fully expanded actions. If sampling several claims without replacement, the correction uses **marginal inclusion probabilities** for each claim. The corrected `V_hat` is passed to the parent, so reductions at deep and opponent nodes can propagate upward. A baseline must be fixed before its action draw; the sampled child must be corrected under the same frozen policy. These are the essentials of [VR-MCCFR](https://arxiv.org/abs/1809.03057), adapted to our batched partial-expansion traversal.

The current reverse pass already constructs layers, so the conceptual change belongs there: give opponent layers baseline predictions and sampling probabilities, then replace the raw child return with `V_hat` before backing it up. A complete implementation also needs a Q-learning target that follows the current policy rather than blindly fitting a mixture of old returns. [DREAM](https://arxiv.org/abs/2006.10410) and [VR-DeepDCFR+](https://arxiv.org/abs/2511.08174) are useful references for full-trajectory baselines and training the history-value network. Their recipes should be treated as design options, not copied without checking our conditional-regret update.

The baseline never gets to choose the playing action. It may see the hidden deal as an estimator because its errors are corrected; the actual regret policy still sees only its information set. Full claim expansion remains an available mode and a useful reference: at a fully expanded own node, no own-action inclusion correction is needed, while correcting opponent continuation noise may still help.

### What the 30-claim tests actually found

The recursive opponent-node correction was subsequently **implemented**, not merely proposed. In a matched own-only-versus-recursive-Q256 fork, the 120-minute depth-two score was **0.02768 versus 0.02408** (paired recursive-minus-own difference −0.00361, 95% interval [−0.00666, −0.00055]). The recursive run reached 0.01963 at 540 minutes, but the own-only arm stopped at 120, so its later progress cannot be attributed to recursion alone. The earlier own-only-Q-versus-zero fork had no clear 120-minute benefit. Q's strong held-out return MSE is not proof of lower corrected-regret variance. See the [matched Q report](../experiments/30_claim/2026-10-10_00-40-00_30_claim_recursive_q_baseline.md).

Doubling Q width from 256 to 512 yielded no clear quality gain through the available 330-minute comparison. Allocating optional claim slots by predicted residual risk also did not show a persistent gain over uniform remainder sampling. A later same-checkpoint decision-aware/risk fork reduced claim-edge work but gained only about 1% iteration speed in a matched window; its last paired depth-two score was slightly worse. Two sampled opponent replies multiplied descendant work, overflowed the fixed regret-row buffer and gave no convincing quality gain. These are results for particular estimators and budgets, not a rejection of recursive control variates in general. See the [risk](../experiments/30_claim/2026-10-10_23-55-16_30_claim_risk_guided_expansion.md), [decision-aware](../experiments/30_claim/2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md), and [two-reply](../experiments/30_claim/2026-10-11_04-47-24_30_claim_opponent_branching_with_recursive_q.md) reports.

The cap still expands about **68% of the own-claim edges** available at the layers reached by the risk-guided run, because it fully expands each first own decision and often encounters fewer legal actions than the cap. The [work-axis comparison](30_claim_recursive_q_work_comparison.md) plots this and explains why the historical full-expansion run cannot be placed on the same cumulative-edge axis from its available logs. On a roots axis, the historical full-expansion trajectory is still stronger; per-root is not per-unit-work, and those trajectories were not a same-hardware controlled fork.

### How to tell whether it works

First, on a small exactly enumerable spec, freeze both players' policies and enumerate the expected *unclipped* regret vector produced by the new sampler. It should match the intended full-expansion sampled-policy expectation at every tested information set. Check `CALL`, sampled and unsampled claims, multiple own selections, opponent samples, opponent split, and zero-probability or empty tails. Check variance separately; unbiasedness does not imply a useful estimator.

The own-only-versus-recursive training fork has now been done, but the more diagnostic **fixed-policy variance measurement of the actual corrected regret vector** remains missing. Next record variance by actor, decision depth and inclusion-probability band, along with Q inference, replay turnover, correction-weight tails and GPU-hours. A more convincing policy test would pair a same-hardware, same-recipe full-expansion control with a sampled arm and evaluate both exactly at a selected 30-claim snapshot. At 18 claims use exact exploitability; at 30 use paired depth-two screens, then exact BR for promising finalists. The decisive metric is average-policy quality per hour or logged expansion work, not Q label MSE. CFR+ clipping and neural fitting can change the final result even when the raw estimator is unbiased.

## 2. Stronger best responses for evaluation

Our depth-two responder uses exact beliefs over the fixed opponent's possible hands, searches two of its own decisions, and treats a future `CALL` as the leaf rule. It replans on subsequent actual decisions. The 30-claim exact check found a gap of about 0.00475 between its point estimate and the exact best response; that gap is separate from Monte Carlo uncertainty. At more claims, the leaf assumption can miss longer plans, while deeper exhaustive search becomes expensive. See [better best responses](better_best_responses.md) and the [precise 30-claim evaluator](../../scripts/evaluate_cfr_plus_30_precise.py).

Against a **fixed saved opponent**, the responder can treat its own hand, public history, and posterior over the opponent's hands as its decision state. A practical next evaluator is:

1. Train or reuse a responder policy against that fixed opponent, with complete-return data and exact terminal calls.
2. Learn the value of *following that responder* after a search leaf. Validate those values on held-out complete games, including histories generated by search, not only by the responder's usual play.
3. Replace the compulsory `CALL` leaf with the trained continuation. Search can then spend more computation on promising branches. Preserve the existing exact-belief handling and cached batched opponent-policy queries.
4. Freeze the improved responder and score it on independent weighted-hand sweeps. Compare it with depth two using the same deals, and calibrate both on the exact 18-claim games and the selected exact 30-claim policy.

If a training critic sees the opponent's actual hidden hand, its output must be averaged over that hand's posterior **before** the responder maximizes over actions. Maximizing separately for each hidden hand would give the responder information it cannot observe. Search using an approximate leaf value can be a stronger empirical lower bound, but the leaf predictions themselves are not exploitability measurements. Select a responder on one evaluation set and confirm its return on fresh games to avoid reporting the maximum of noisy estimates.

This work can start with saved 30-claim policies. The exact 30-claim result is a benchmark for how much responder value the search still misses. More training of an approximate responder may help, but longer training alone is not a guarantee: the earlier DQN responder plateaued below its exact oracle. See [non-exact BR methods](non_exact_best_response_methods.md).

## 3. Re-solving a saved policy when it plays

Evaluation asks for the best response to a **fixed** opponent. Re-solving asks for a strategy that remains robust if the opponent adapts. A depth-limited solve must include ranges over **both players' hands** and appropriate continuation values for those hands. A fixed-opponent Q network can help with evaluation but is not by itself the leaf model needed for a robust two-player subgame solve. See [search at play time](search_at_play_time.md) and [ReBeL](https://arxiv.org/abs/2007.13544).

There is already a concrete warning in this repo. On an 18-claim blueprint with exact exploitability 0.022956, naive depth-two re-solving made the policy **0.177992** exploitable despite beating its blueprint head to head. A best-response-value gadget reduced exact exploitability to **0.020091** for that blueprint. That is encouraging but modest, and does not guarantee safety once approximate leaf values and repeated re-solves enter. See the [18-claim search pilot](../experiments/18_claim/2026-10-05_04-00-00_18_claim_search_at_play_time.md).

The next concrete search project can use existing saved policies: verify the guarded solver on another 18-claim blueprint, measure how a depth-two responder evaluates the resulting search policy versus its exact exploitability, and then move to the selected 30-claim policy. Thirty claims need on-demand solving and learned leaf values; an exhaustive dense search-policy table is infeasible. The existing [30-claim search plan](../experiments/30_claim/2026-10-05_04-00-01_30_claim_search_at_play_time.md) describes that interface. It predates the exact 30-claim evaluation and should use the newer policy and benchmark when implemented.

The playing policy must be evaluated **as a search policy**: the responder queries its re-solve at the histories it encounters. A lower depth-two score for the original network does not imply the re-solved player has lower exploitability. Head-to-head wins over the original network are likewise insufficient.

## Order and decision points

The projects are independent enough to develop in parallel, but their conclusions depend on different checks:

| Project | First credible result | Reason to continue |
| --- | --- | --- |
| Recursive baseline | Correct raw regret expectations and lower variance at fixed policies | Better exact or paired average-policy exploitability per training hour under partial expansion |
| Stronger responder | Improved held-out return on the selected 30-claim policy, against its known exact BR | Smaller unexplained evaluator gap; useful scores on policies without exact BR |
| Re-solving | Lower exact exploitability on more than one 18-claim blueprint | Robust gain on a 30-claim policy after accounting for leaf and evaluator error |

At 69 claims, the first two are prerequisites for a trustworthy training comparison. The third offers another route to better play from an imperfect global policy. Results from the three may support a hybrid: train a broad neural policy with lower-variance sampled regrets, evaluate it with belief-aware best responses, and spend additional compute on local equilibrium solving when it plays. They do not yet show that this combination will solve the full game.
