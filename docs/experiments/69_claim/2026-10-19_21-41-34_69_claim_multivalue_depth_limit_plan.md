# Proposed experiment: multivalued depth limit at claim 56

**Written:** 19 October 2026, 21:41 UTC  
**Status:** optional solver calibration; the [opening-policy experiment](2026-10-19_21-47-49_69_claim_opening_multivalue_policy_plan.md) is now the primary whole-game test. No solver or VM run has started for either proposal.  
**Question:** As a *calibration step*, can a short 69-claim CFR+ solve with several opponent continuation choices retain the useful decisions of a full-suffix solve, at materially lower solve time? A separate early-root test is required to learn whether this helps the whole-game plateau.

## Why this experiment

The [claim-60 full-suffix test against J](2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md) showed no established whole-game gain: +0.0072 percentage points, 95% interval [-0.0047, +0.0191]. It also exposed a mismatch between the snapshot self-play root range used for solving and the range reached against J. Merely moving the same terminal solve earlier is expensive: the [late-suffix timing probe](2026-10-19_20-13-53_69_claim_fixed_late_cfr_plus_pilot.md#follow-up-whole-game-scoring-cost-and-earlier-cutoffs) measured 65.9 seconds for 100 iterations at one claim-56 root versus 3.8 seconds at claim 60. These are one-root timings, not a representative runtime distribution.

This experiment isolates the **depth-limit and leaf-menu question** before fitting a value network or adding a root safety gadget. It stays on the actual 69-claim game. At claim 56, a complete suffix remains feasible for a small panel, providing a direct reference that would not be available near the opening. **Claim 56 is chosen for reference-solver feasibility, not reach.** The [reach study](2026-10-19_18-28-34_69_claim_reach_and_late_decisions.md) found that only 6.20% of snapshot self-play games reached claim ID 56 *or higher*. A candidate decision with latest claim **exactly** 56 is necessarily rarer; that rate was not measured in the reach study. Success on this panel alone would say little about whole-game strength.

The algorithmic reference is [Brown, Sandholm, and Amos, *Depth-Limited Solving for Imperfect-Information Games* (2018)](https://papers.nips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf), especially Sections 4-5. Their leaf construction lets the opponent choose among continuation strategies separately at each leaf information set, without seeing our private hand.

## Hypothesis and comparison

Use the pinned D8M 42,752-iteration average snapshot as the blueprint: `artifacts/cfr69_plateau_D8M_42752i/average_policy`, metadata-plus-blobs SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`. Claim IDs are zero-based.

At each selected public root whose latest claim is **exactly 56** and where the candidate is about to act, freeze the same snapshot self-play joint private-hand distribution for all solve arms. Build four candidate policies:

| Arm | Solve from root | Value beyond depth limit |
|---|---|---|
| B: blueprint | None | Snapshot everywhere |
| F: full suffix | CFR+ through the final call | Actual terminal payoff |
| S: single value | CFR+ until a claim of 60+ is made | Snapshot versus snapshot continuation |
| M: multivalue | Same short tree and iteration budget as S | Opponent chooses among several fixed continuation policies |

`CALL` always receives the exact truth payoff. A raise to claim 60 or later ends the **search tree** at that newly reached public history, not the real game. Claims 57-59 remain in the search tree. At the leaf, play is valued through the actual end of the game. Thus S and M have the same search width and depth; their difference is the leaf choice.

For a leaf with public history `H`, our hand `h_us`, opponent hand `h_opp`, and opponent continuation policy `k`, define `V[H,h_us,h_opp,k]` as the exact expected terminal payoff under **our frozen snapshot continuation** and opponent policy `k`, enumerating the remaining action tree. These are pairwise state values, not hand-averaged Q estimates. The opponent selects `k` in CFR+ at information set `(H, h_opp)`; the same selection applies to every possible `h_us` there. Since the opponent makes this choice after the truncated game, it responds to the ranges induced by the candidate's earlier actions. During actual evaluation, the candidate plays its solved trunk policy, then returns to its snapshot continuation; the opponent uses the evaluation policy, not the leaf-menu choice. This precisely specifies the resulting deployable overlay.

### Leaf menu

Start with a small menu and add options one at a time:

1. **Blueprint opponent.** Required; M with only this option should reproduce S numerically.
2. **CALL-biased opponent.** At each suffix information set, increase legal CALL weight and renormalize. Keep the multiplier fixed and record it in the manifest; proposed first value: 4.
3. **Raise-biased opponent.** Increase the total weight on legal raises and renormalize, preserving their relative snapshot weights; proposed first value: 4.
4. **One generated response.** Solve M with the first three options, then compute an approximate opponent best response to the policy consisting of M in the short tree and our snapshot below it. Add that fixed response as a fourth leaf option and re-solve. Record the response procedure, its search depth, and its estimated gap. The generated option must be selected without seeing evaluation outcomes.

J is **held out** of this first menu and used for evaluation. This makes improvement against J more informative. A later menu including J can test deliberate opponent specialization, but that is a different question. Biased policies are diagnostic choices, not claims that they approximate a best response. The generated response is a stronger test of whether the current menu missed an adaptation. If an exact suffix response is feasible, prefer it; otherwise report the response as limited, not exact.

Use the same CFR+ iteration budget for F, S, and M initially (100). Also run a short convergence check at a few roots, such as 100 versus 500 iterations. Do not interpret agreement with F as an exact-equilibrium test: F also uses finite iterations and the same approximate root range.

## Root panel and information sets

Before inspecting any solve outcomes, sample a fixed **six-root calibration panel**, three with the candidate in each seat if both strata are available. Use full games with pinned snapshot versus J and snapshot self-play as separate root sources. Record the number of sampled games, seed, source, seat, public claim sequence, frequency, and whether a root was excluded. Sample among roots with latest claim exactly 56 and candidate to act; if a stratum has fewer than three distinct roots, report the shortfall and use all eligible roots. Show each root individually. This small panel checks implementation and local behavior; it cannot support a population-level effect estimate or a whole-game claim. Do not tune the menu on a root and then report that root as independent validation.

The blueprint self-play joint range at each root follows the existing `root_posterior` logic in `scripts/run_cfr69_late_resolve_pilot.py`, including hand blockers and the two players' action reaches. Audit normalization and hand marginals against direct prefix sampling. **Do not** replace it with the posterior of the actual dealt pair; the solver cannot know that pair. For evaluation against J, also calculate the J-versus-snapshot conditional range and report how different it is from the solving range. An opponent's changed prefix strategy can alter that range, as the prior [J replay](2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md#result) demonstrated.

## Evaluation and outputs

For every root, seat, and arm, freeze the resulting policy overlay and evaluate the *entire remaining game* under common hand pairs:

1. **Primary stress test:** candidate payoff against a held-out set of opponent continuations, including J, the existing depth-one responder, and a fresh response trained or searched against each frozen candidate arm. Report each opponent separately. A responder's measured score is a lower bound on vulnerability discovered by that responder, not exact exploitability. If an exact conditional best response to the fixed full-suffix overlay is computationally feasible, add it as the strongest diagnostic.
2. **Reference comparison:** compare S and M with F at every candidate hand's root action distribution and in conditional payoff against the same held-out opponents. F is a computational reference, not necessarily the best policy versus J.
3. **Cost:** record exact leaf-value preparation time, policy-inference time, solve time, peak RAM, single-root latency, and amortized time if identical leaves or roots are cached. Report the total of preparation plus solve; a fast CFR+ loop does not make the method cheap if producing its leaf values dominates.
4. **Off-range behavior:** evaluate both blueprint and J-induced hand-pair ranges where possible, and surface the largest per-hand-pair losses and gains. This is particularly important after the large conditional loss in the claim-60 J run.

Use exact dynamic-programming suffix evaluation for fixed policy pairs where practical; otherwise use common random draws and report paired uncertainty. Treat public roots as the unit for uncertainty about *which histories* benefit; drawing more hand pairs from the same six roots does not add independent histories. Show individual roots and descriptive summaries rather than a significance claim from six clusters. Do not multiply conditional root effects by a reach estimate and label the result a measured whole-game gain. A later on-demand paired-game run is needed for that.

Store a manifest with policy hashes, code revision or transferred-source hash, root-selection seed and sampled-prefix count, root list, menu definitions, exact/approximate value method, iterations, hardware, timings, and evaluation seeds. Save per-root policies and leaf matrices or reproducible cache keys under `artifacts/`, summary tables under `docs/data/`, and a completed report plus figures under `docs/experiments/69_claim/` and `docs/figures/`. Add the completed report to `docs/experiments/README.md`.

## Implementation and validity checks

Extend the existing `LateCFRPlus` suffix machinery rather than its evaluator's policy semantics: stop expansion at claim 60, insert opponent leaf-choice information sets, and retain the exact terminal `CALL` payoff. Implement leaf values with a batched fixed-policy backward pass; never condition the *opponent's choice* on our hand. A smoke test on a tiny enumerated public tree must check legal actions, seat parity, hand blockers, payoff sign, policy-row sums, and that a one-option M matches S. A second check should compare exact leaf values with a slower direct suffix enumeration on sampled hand pairs. At one root, verify that increasing the iteration count stabilizes the compared quantities before filling the panel.

Keep the root posterior and absence of a root safety gadget common to S, M, and F in this first experiment. That isolates whether multivalued leaves help. None of these arms has a full-game safety guarantee: all are solved under an approximate blueprint range, and M only allows its finite menu of suffix policies. Root counterfactual-value constraints are the next controlled addition if the depth-limit mechanism shows value.

## Decision gate and hardware

Proceed toward earlier roots if M is materially faster than F **including leaf preparation**, improves over S against held-out responses on several roots and both seats, and does not hide large losses in the J-induced range. No arbitrary numerical win threshold is set before observing the first root panel; publish effect sizes, intervals, and all roots. If M mostly reproduces S, improve or generate the opponent menu. If M differs but loses against held-out responses, inspect leaf values and range assumptions before training a network.

**Whole-game relevance:** the [opening-policy experiment](2026-10-19_21-47-49_69_claim_opening_multivalue_policy_plan.md) is the primary next test and does not wait for this six-root calibration. Its leaf values will need a measured approximation because a full suffix reference is infeasible there. A positive claim-56 result would validate part of the solver, but it would not establish a way past the 69-claim plateau.

The existing cheap VM is the default for the first smoke test and root panel. The current CFR+ reference uses NumPy and roughly one CPU core per root; a faster GPU alone does not accelerate that loop. Benchmark 1, 2, 4, and 8 independent root workers with per-process thread limits before paying for more cores. Upgrade only if measured preparation or root throughput makes the panel slow enough to justify it, and choose CPU/RAM or GPU according to the measured bottleneck. Check live offer prices before any rental. Preserve all existing instances unless the user explicitly changes that instruction.
