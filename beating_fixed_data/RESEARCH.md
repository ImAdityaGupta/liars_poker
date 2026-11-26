# Exploitation while staying close to a strong fixed bot

Reviewed 26 November 2026. The proposal below concerns two-player play against humans. It separates established algorithms, our proposed adaptations, and guarantees we can actually check in this repository.

**My recommendation is to combine a small hierarchical opponent model with a response anchored to a frozen bot, and evaluate robustness separately.** Start in a game where a full-game best response is tractable. Use KL-constrained responses and data biased responses as competing candidate generators. Keep a whole-hand mixture as a simple control with an elementary loss bound. Only then attempt the larger 69-claim game and depth-limited search.

**1. State the desired guarantee precisely.** Let `b` be the frozen reference bot, `q` the learned human policy, `pi` a candidate bot, and `u(pi, q)` its expected payoff for a fixed seat. Define:

```
g(pi) = min_opponent u(pi, opponent)

maximize_pi  E[q drawn from our posterior] u(pi, q)
subject to   g(pi) >= g(b) - epsilon
             D(pi, b) <= kappa                  [optional behaviour constraint]
```

The first constraint protects the bot's worst-case value. The second keeps its behaviour close to the selected reference. Neither automatically implies the other when distance is measured only on logged states. Also, the first constraint does not promise to outperform `b` against every particular opponent: two policies with the same worst-case value can lose to different styles.

This avoids claiming that a strong current bot is an exact equilibrium. For approximate `b`, the honest reference is its actual worst-case value, not the theoretical game value. The comparison is seat-specific; aggregate both seats explicitly if reporting a two-seat exploitability metric. Payoffs in `[-1, 1]` have twice the scale of win probabilities in `[0, 1]`.

Here, “staying on policy” means a trust region around a fixed policy. It is different from the statistical meaning of on-policy reinforcement learning. Repeatedly constraining each update to the previous update can drift far from the original bot: the anchor must remain `b`.

There is no general promise of substantial exploitation at zero added risk. In a game with a unique equilibrium, a zero-exploitability constraint can leave no freedom. There may nevertheless be useful freedom among equally safe strategies, or within the existing exploitability allowance of an approximate bot. The experiments should measure that frontier.

**2. KL-regularized response is the most direct implementation of the behavioural requirement.** Brown coauthored [piKL](https://proceedings.mlr.press/v162/jacob22a.html), which regularizes search toward an imitation policy, and [DiL-piKL/Diplodocus](https://arxiv.org/abs/2210.05492), which combines human regularization with planning and learning. These are relevant mechanisms, not poker safety certificates. piKL includes results for its regularized game and a two-player approximation bound under its assumptions; those results do not automatically apply to a one-sided response to a learned human.

Our adaptation would anchor our own response to `b`, while modelling the human separately. At an information set `I`, with fixed continuation estimates `Q_q(I, a)`, solve the local surrogate:

```
maximize_p  sum_a p(a) Q_q(I, a) - lambda(I) KL(p || b(. | I))

p(a) = b(a | I) exp(Q_q(I, a) / lambda(I)) / normalizer
```

Subtracting an action-independent baseline from `Q` gives the same distribution. This tilts the reference probabilities toward actions that look better against the human. Large `lambda` keeps the bot close to the reference; low-confidence predictions should receive stronger regularization or no adaptation. This local exponential tilt is our proposed response wrapper, not a claim to reproduce the full piKL algorithm.

The attractive opportunity is often to adjust the frequencies of actions the reference already mixes. However, actions that are indifferent against an equilibrium opponent are not necessarily interchangeable against a best response to the modified bot. The frequency change still needs evaluation.

For a first implementation, adapt only one bot decision per hand and follow `b` thereafter. This makes continuation values and the amount of deviation easier to interpret. Extending the change to every decision requires consistent continuation values and hidden-hand beliefs; independently tilting every node using stale values is only a heuristic.

Preserve the legal-action mask. With forward KL, actions assigned exactly zero by `b` remain outside the candidate's support. Adding a probability floor changes the reference and needs a separate evaluation. A small KL averaged over observed states can hide large changes at rare states; also record per-state total variation and probability ratios, with explicit caps where useful.

**3. Restricted Nash response and data biased response directly address exploitation versus exploitability.** [RNR](https://www.johanson.ca/publications/poker/2007-nips-rnash/2007-nips-rnash.html) solves a modified game: the opponent is forced to follow the model with probability `p` and otherwise may best-respond freely; our player does not observe the branch. In the exact full-game setting this corresponds to optimizing:

```
p * u(pi, q) + (1 - p) * g(pi)
```

Changing `p` traces a model-exploitation versus worst-case-value tradeoff. It does not mean that our bot chooses a best response with probability `p`. Nor is `p` a percentage-point risk budget. RNR need not stay behaviourally close to our chosen `b`; that would be an additional constraint or candidate-selection rule.

[DBR](https://johanson.ca/publications/poker/2009-aistats-dbr/2009-aistats-dbr.html) makes model confidence vary by opponent information set. Where evidence is absent, the opponent remains unrestricted; where evidence is stronger, more of its behaviour is pinned to the model. The paper studies confidence functions including `Pmax * n / (s + n)`. Its motivation is particularly relevant here: a response can overfit an inaccurate model or exploit its arbitrary predictions in unobserved states.

For our data, raw exact-information-set counts would be too sparse. A proposed adaptation is shared features plus calibrated uncertainty, retaining a conservative fallback in poorly supported regions. That is an extension to test, not a guarantee supplied by the original count-based method. Choose candidates by their evaluated risk, not by assuming a particular confidence parameter is safe.

**4. A whole-hand mixture gives a useful elementary bound.** Draw a fresh private coin before each hand: use `b` for the entire hand with probability `1 - alpha`, or a fixed exploitative policy `r` with probability `alpha`. For any fixed complete opponent strategy `s`, including one that reacts to the public history:

```
u(mix, s) = (1 - alpha) u(b, s) + alpha u(r, s)
u(mix, s) >= u(b, s) - alpha * (Umax - Umin)
g(mix)   >= g(b)     - alpha * (Umax - Umin)
```

This is a direct derivation from linearity, not a borrowed empirical claim. In win-probability units, `alpha = 0.01` limits the reduction against any given opponent strategy to one percentage point. In `[-1, 1]` payoffs, the corresponding bound is `0.02`. The bound is conservative, and the gain is also diluted by `alpha`. It does not require knowing the exact exploitability of either policy.

The coin must be sampled independently of the deal and remain private. Resampling the same fixed-weight mixture at every action is a different policy. An equivalent behavioural implementation must update the component weights using the likelihood of our own earlier actions. The repository already has `CommitOnceMixture` with that posterior-aware evaluation interface. For an adaptive agent, the bound applies conditionally per hand against the current opponent strategy; it does not compare two different counterfactual learning histories over a whole session.

A related direct bound explains why uniform local closeness helps. If the policies differ by at most `delta` in total variation at every bot decision, and a hand has at most `H` bot decisions, coupling the trajectories gives payoff loss at most `(Umax - Umin) * min(1, H * delta)`. A uniform forward-KL bound `kappa` yields `delta <= sqrt(kappa / 2)` by Pinsker's inequality. This is usually loose, but it shows both the dependence on hand length and why an average KL over logged decisions is insufficient.

**5. Safety relative to an approximate blueprint is an active research topic.** [OX-Search](https://proceedings.mlr.press/v235/ge24b.html) defines adaptation safety as no increase in exploitability relative to the blueprint. Its subgame constraints protect opponent counterfactual best-response values at each boundary information set. Theorem 4.3 supplies the exact-constraint guarantee; finite gadget penalties admit an additional error bound.

Its important limitation for us is that the model supplies opponent reach probabilities up to the subgame, while the continuation is treated adversarially. It can exploit information revealed by earlier actions, but does not directly optimize against predicted future calling or bluffing mistakes. The gain theorem is also a lower-bound statement against an optimal continuation, not a promise to improve against every fixed human policy. Boundary values, solving error, abstraction and depth truncation must be accounted for before transferring its guarantee.

[Prime-safe exploitation](https://arxiv.org/abs/2307.12338) similarly uses the baseline's worst-case value, extending repeated-game algorithms originally developed by [Ganzfried and Sandholm](https://www-2.cs.cmu.edu/~sandholm/safeExploitation.ec12.pdf). These accumulate a budget from provable opponent mistakes and use it to fund more aggressive exploitation. Their accounting concerns expected value, not realized lucky winnings. The revealed-hand setting is relevant to our game, but these algorithms require substantial best-response calculations and belong to a later online repeated-play experiment.

[CDRNR](https://arxiv.org/abs/2112.12594v7) is the more direct response to a full future-action model inside depth-limited search. Its guarantee includes solving and value-function errors, and needs a specific full gadget. The paper gives counterexamples to simply combining ordinary resolving gadgets with RNR, and critiques the informativeness of the bounds in [SES](https://papers.nips.cc/paper_files/paper/2022/file/b12a1d1014e952e676f5d6931d03241a-Paper-Conference.pdf). These are reasons to validate the full composed policy rather than borrow an algorithm name. [Brown and Sandholm's safe nested solving](https://arxiv.org/abs/1705.02955) is useful background for this integration, rather than itself a small-data human modelling recipe.

The July 2026 [CS-RNR preprint](https://arxiv.org/abs/2607.28520) combines confidence-based model updates, restricted-response candidates, and an exact full-tree best response of each complete candidate before use. Its key engineering principle fits our small games: certify the policy actually executed. Its results are confined to solver-tractable games, and its reference-value approximation and pooled-estimator assumptions matter. Treat it as a recent preprint, not a reproduced result. Our baseline-relative formulation can avoid needing the exact Nash game value by evaluating `g(b)` and `g(pi)` directly.

**6. The opponent model should share statistical strength across people and states.** The [Bayes' Bluff](https://arxiv.org/abs/1207.1411) line of work motivates posterior inference over opponent styles. For this repository, I would begin with regularized logistic/softmax features, or a small mixture of interpretable style models, before training a large sequence model. Shared parameters learn population tendencies; a few player-specific offsets adapt to a known person. New players start from the population prior.

Candidate features include own rank counts, support for the current claim, claim category, claim height, raise distance, number of legal raises, seat and hand size. Historical features can capture whether a player calls more after a loss, repeats a preferred claim, or changes bluff frequency after being caught. Compare these against a simpler hand-and-history model so temporal patterns have to justify their complexity. Separate game variants and retain policy version as context when pooling.

Model the human's action probabilities, not just whether they won or whether the final claim happened to be valid. A hierarchical factorization such as call versus raise followed by a distribution over legal raises is a useful candidate, provided the joint distribution is trained and calibrated consistently. Do not mistake the most common action for a strategically good prediction.

During training, the human's subsequently revealed private hand is valid input for reconstructing their own information set. At play time, the bot must integrate predictions over legal human hands consistent with its own cards and the observed actions. The current hidden hand is never a directly available feature. Full revelation provides unusually useful training labels, but cannot reveal how the same person would respond to every unplayed counterfactual action.

The internet two-button example may be a descendant of Shannon's [1953 mind-reading machine](https://ieeexplore.ieee.org/document/5311579), which exploited short sequential patterns. I have not established which specific internet study was intended. The transferable hypothesis is that a small number of recurring behavioural features may predict choices; it is not evidence that a given poker accuracy or profit is achievable from ten hands. In a many-action game, evaluate log loss, calibration and decision value rather than “above 50% accuracy.”

**7. What the local data supports.** The 24 November backup has 28,666 signed-in rows across games, not 28,666 independent people. The audit replays 28,656 to a valid terminal outcome, finds nine nonterminal records, and one outcome mismatch. Filtering to free, uncoached, valid-terminal account play leaves 23,458 hands and 40,161 human decisions across variants. The 69-claim subset contains 8,833 hands from 20 accounts; 14 accounts have at least 100 hands, and the top ten contribute 92.4%.

The records retain both hands, ordered actions, human seat, account ID, timestamp, and bot/policy metadata. This makes both population modelling and chronological within-person adaptation plausible. It is still a small and highly concentrated player sample. Bot versions, daily deals, coaching, guest identity and assistance can confound apparent skill. In particular, signed-in rows lack explicit peek/forfeit fields, so the clean replay filter does not prove unassisted play. There are also linked duel records: 135 human-versus-bot duel hands already appear in the games table and must not be counted twice. Details and input hashes are in `audit/human_data_summary.json`.

Evaluation should answer two different questions: can we adapt to these familiar people, and can we adapt to an unseen person? Use chronological prefixes for the first, and leave-one-player-out population fitting plus a chronological prefix for the second. Compare adaptation after 0, 10, 25, 50 and 100 hands. Use earlier training/validation periods to choose settings, and keep the final time block untouched. Preserve sessions and repeated deals when splitting. Report both per-player and hand-weighted results, with uncertainty clustered by player/session where appropriate; thousands of decisions from ten people do not establish population-wide generalization.

Held-out action likelihood measures prediction. It does not directly estimate the win rate of a new bot, because new actions induce different histories and human responses. Model rollouts are model-dependent estimates. Off-policy estimates need appropriate action propensities, support and variance checks; sparse unvisited histories cannot be recovered by relabelling logged outcomes. Eventually a prospective human evaluation would be needed to establish actual profit, but no live change is part of this review.

**8. A concrete first experiment.** Keep a complete policy snapshot frozen, including its rules, legal-action handling, fallback behaviour and probability postprocessing. Begin with an exactly evaluable small variant supported by the repository. Use the larger 69-claim data first for modelling experiments, without treating smaller-game safety results as a certificate for the larger game.

| Comparison | What it establishes |
| --- | --- |
| Frozen bot | Reference value, behaviour and prediction baseline. |
| Response to the pooled human model | Whether population tendencies offer useful gain. |
| Response to a player-adapted model | Incremental value of a few hands from that person. |
| Unrestricted best response to each model | Model-based exploitation ceiling and overfitting stress test. |
| Whole-hand mixture with the frozen bot | Simple bounded-deviation control. |
| Fixed-anchor KL response | Whether small probability changes capture useful gain. |
| RNR/DBR candidates | Whether robust optimization buys more gain at the same evaluated risk. |
| Known synthetic opponent and oracle model | Separates model error from response-solving error. |

Plot human-model gain against added worst-case loss, not just against each algorithm's tuning parameter. Compare at matched risk budgets, and report policy distance separately. Use exact best responses of the complete played policy in the small game, plus numerical tolerances. A frozen candidate that passes a check must be the one executed; smoothing, support floors, changed fallbacks, or new search after evaluation require re-evaluation.

For the larger game, diverse trained attackers and adversaries that change strategy provide valuable empirical evidence. They are lower bounds on exploitability, not upper bounds. A whole-hand mixture retains its elementary relative-loss bound even there, while sharper claims require a valid global bound or a fully justified safe-solving construction.

The hypothesis worth testing is that a few reliably estimated tendencies let us move probability within a strong bot's existing action choices and recover meaningful gain with a small measured robustness cost. The available data makes that a reasonable experiment; it does not yet establish that the gain exists.

**9. Repository fit and scope.** The reviewed engine exposes rules and information sets separately from policies; information sets contain own hand and public history. Exact and approximate best-response tools, CFR variants, neural policies and hybrid policies already exist. The default neural information-set encoding has no persistent player/session state, so personalization should live in a separate opponent-model wrapper rather than mutate that shared representation initially.

`liars_poker/policies/commit_once.py` supplies the mixture primitive. `liars_poker/algo/br_limited_dense.py` supplies a limited-attacker interface; it should not be relabelled as a global certificate. `liars_poker/algo/br_exact.py` and the dense exact-response implementations are starting points for small-game evaluation. Recent search experiments also show why convergence in a restricted search tree is not by itself a whole-game robustness result.

The orientation covered the engine, policy/training/evaluation interfaces, recent experiment records, and the website logging and backup path. It was not a line-by-line review of every generated artifact and historical script in this large repository. The focused existing checks for asymmetric hands, exact actions and limited best response passed 76 tests during orientation. No new bot algorithm or training run was implemented for this literature review. All new research files and the earlier audit/test artifacts are contained in `beating_fixed_data/`; the website and original backups remain unchanged.
