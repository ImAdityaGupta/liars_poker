# 69 claims: P22 plus one guarded or unguarded first-response resolve

**Written:** 20 October 2026  
**Status:** experiment plan; no new solve or VM job started  
**Question:** Does resolving P1's first response to P2's raise improve the P22 opening policy in whole games, and does a root guard prevent the resolver from creating a new weakness?

## Policy being tested

P1 opens with the hand-conditioned P22 policy from the [opening meta-iteration](2026-10-20_01-09-00_69_claim_opening_meta_iteration.md). If P2 calls, the game ends. If P2 raises, P1 invokes **one** depth-limited resolver at public history `(c, r)`, where `c` is P1's opening claim and `r > c` is P2's first raise. P1 uses its resolved response at this one decision, then follows the pinned D8M 42,752-iteration average blueprint (B) for every later decision. No repeated resolving is part of this experiment. Claim IDs are zero-based.

The three primary arms share the same P22 opening:

| Arm | P1's first response to P2's raise | Later P1 decisions |
| --- | --- | --- |
| Control | B | B |
| Unguarded | Depth-limited CFR+ resolve | B |
| Guarded | The same resolve with P2 root opt-out values | B |

This overlay is a full behavioral policy: its response depends on P1's hand and the **public** `(c, r)`, never on P2's hidden hand. The solver produces responses for all P1 hands jointly at a given public root. A cached solve is keyed by public history, policy/menu/version/seed and arm, and is reused across deals. If no resolved row is available under a declared cost cap, the fallback is B and the fallback frequency is reported; such a run is a *coverage-limited* variant, not an evaluation of unrestricted resolving.

Pin the exact P22 `opening_policy.npy`, its parent iteration, code revision, and file hash in the run manifest before collecting values. Do not silently substitute the latest meta policy if it has moved past P22. The B reference is `artifacts/cfr69_plateau_D8M_42752i/average_policy`, metadata-plus-blobs SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`.

## One resolve, from root to leaf

For each `(c, r)`, include every legal P1 response: `CALL` and every higher claim. `CALL` has the exact terminal payoff for each legal ordered private-hand pair. For a higher claim `a`, stop the search tree *immediately after P1 makes `a`*, with P2 to act. P1 uses B thereafter in the leaf-value calculation, matching the actual candidate policy. P2 may select one fixed continuation policy from a finite menu at each leaf information set `(c, r, a, h2)`. Its selection cannot depend on P1's hidden hand `h1`. Thus this is a multivalued-leaf game of [Brown et al. (2018)](https://papers.nips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf), solved tabularly by CFR+ at the P1 response and P2 leaf-choice information sets.

The initial P2 menu is B, J, always-call, and the frozen R22 depth-one responder generated against P22+B. Before the run, verify that R22 is defined and reproducible at every relevant suffix history; its **source** remains P22+B when it is used as a fixed menu option. A small number of other already generated responders may be added only through a preregistered coverage check on independent pilot roots. Record their exact definitions and hashes. The menu is a threat model for the solve, not a claim that P2 commits to one of these policies in evaluation. Do not select an option using knowledge of P1's hand.

For each leaf `(c, r, a)` and legal `(h1, h2)`, estimate the terminal P1 payoff under P1=B and each fixed P2 menu policy. Reuse exact `CALL` truth tables, batched B inference, legal-hand masks, and common random numbers across arms. Keep per-option replicate values or uncertainty estimates, rather than only a pooled mean. The opening experiment's table is **not** a ready-made leaf table: its leaves were immediately after P1's first claim; these leaves are after P1's *second* claim. A few extra rollouts on a held-out sample should check that maximizing the estimated leaf game is not simply selecting Monte Carlo noise. Use a fixed, measured CFR+ budget across the two solve arms; pilot convergence at a few roots before choosing that budget.

The root hand-pair weight before the guard is proportional to

`deal_probability(h1, h2) × P22(c | h1)`.

P2's probability of having chosen `r` is **excluded**: P2's own reach is omitted at its root information set. Hand blockers still apply. This distinction matters both for the guarded promise and for assessing P2 deviations to raises that a particular benchmark policy rarely makes. The same counterfactual root weights and the same leaf table must be used in guarded and unguarded solves. For a P1 policy decision after an observed raise, do not use the actual dealt `h2` or a posterior inferred from evaluation P2 behavior as hidden solver input.

### Guarded arm

At each P2 root information set `(c, r, h2)`, add a choice between entering the resolved game and taking an outside payoff. The outside payoff is P2's **reference counterfactual continuation value** against the control policy P22-opening+B after this public history, in the same units and hand-pair weighting used inside the game. In a theoretical safe resolve this would be the exact P2 best-response value; together with exact leaf values and a complete continuation game, it bounds P2's gain from the change. Here the 69-claim values and finite leaf menu are approximate. Call this arm *guarded*, and report any observed improvement in resilience; do not call it formally safe.

Estimate the outside values independently of the candidate resolver. At minimum, take the strongest per-`(c,r,h2)` value found among reproducible P2 continuations B, J, always-call, R22, and any stronger practical response available against P22+B. Record whether values are Monte Carlo estimates, confidence bounds, or exact quantities. A weak or noisy outside value gives a weak guard; a high biased value can force excessive conservatism. Audit a stratified set of root infosets with more rollouts, including low-reach and action-boundary cases. Record P2's enter/opt-out frequencies and candidate entry value minus outside value by root infoset. Where the guard gives no effective entry support for a P1 hand, use the reference B response there and mark it; do not emit an arbitrary CFR+ row.

## Evaluation: recompute the responder for the *whole* composite policy

The primary performance measurements are paired **whole-game P1 win rates** against J and against B, plus P2 win rate against a **fresh depth-one P2 responder for each complete arm**. Use identical deals and aligned policy random streams where possible. Report paired differences and intervals for control versus unguarded, control versus guarded, and guarded versus unguarded. P22+B is the main control; B-opening+B can appear as context. The candidate changes only P1, so keep first-seat results separate rather than diluting them with a second-seat average. Report realized response opportunity, the distribution of `(c,r)` reached, and conditional gains and losses by public root or predeclared opening blocks.

R22 is **not** the fresh responder to either resolved arm. `BatchedLimitedBestResponse` currently accepts a `root_probabilities` override for P22, but gets all later P1 probabilities from B. Its depth-one action values for P2's first move explicitly query P1's action probabilities after each candidate raise. Therefore evaluating a resolved arm with the existing root-only override would let P2 optimize against the *wrong P1 policy*. Extend the responder's policy-probability provider so it returns P22 at the empty history, the cached resolved row at every `(c,r)` P1 response history, and B thereafter. Use the same provider in P2's Bayesian reach calculation, first-move lookahead, later replanning, and actual game rollout. Every legal P2 first raise considered by the responder must have a defined P1 reply, even if that raise is rare under J or B. Build and score a new responder separately for each arm. Its score is **one-sided vulnerability found by that depth-one responder**, not exact exploitability.

Implementation checks before treating the scores as evidence:

1. With the response overlay set to B, the new provider and batched responder reproduce the existing P22+B responder's action choices, reach weights, and whole-game score within sampling error. Check representative `(c,r,h1)` policy rows directly against B and compare scalar with batched decisions.
2. On forced P2 first raises, confirm that the fresh responder's first-move values change when the resolved P1 rows change; confirm later P2 choices use the correct candidate reach. Validate both P2 hands and P1 hidden-hand mixtures, including blockers and off-path histories.
3. On small enumerated examples, verify P2 root opt-out units and chance/reach weighting, P2 leaf choices being constant across hidden P1 hands, exact call payoffs, action legality, and payoff sign. These are implementation checks, not evidence that an 18-claim strategic result transfers to 69 claims.
4. Compare leaf estimates from independent replicate groups. Re-evaluate the largest apparent improvements and losses with fresh random draws. Verify that increasing CFR+ iterations on a few high-reach roots stabilizes the action rows and held-out values.

## Cost and run order

First profile a small, fixed panel of high-reach and lower-reach `(c,r)` roots drawn from P22+B versus J and P22+B versus B games. Build both solve arms from identical values, measure leaf-table generation, network rows, GPU memory, CFR+ time, and total wall time per **unique public root**. Also measure cache hits and the number of distinct roots requested by the fresh responder. This last number may be much larger than the number reached in ordinary games, because P2's first-move lookahead compares many legal raises. Do not infer full evaluation cost from a few played games alone.

Then run a modest paired-game pilot against J/B and the fresh responder, expanding all roots requested by that pilot. Use its measured root count, latency distribution, and paired-game variance to choose the full sample size and decide whether unrestricted on-demand evaluation fits the 5090 budget. Batch hand pairs, P1 raise actions, menu policies, and continuation rollouts; cache each public root once across games and across responder queries. Reuse the control reference and fixed menu tables wherever the inputs are identical. Avoid Python loops over the 14,160 legal ordered hand pairs. Parallelize independent root/value work only after measuring GPU saturation and memory use; one shared 5090 job is the default. Log effective total compute, not just CFR+ loop time. Any capped-coverage arm must publish its covered game mass and all B fallbacks.

Keep this run separate from the ongoing opening meta-iteration. Before copying code or starting a 5090 job, follow [`REMOTE_EXPERIMENTS.md`](../../../REMOTE_EXPERIMENTS.md): inspect active processes and current endpoint, and preserve the live meta run and all existing instances. A new VM is not assumed. Start with the implementation and validation checks above.

## What would count as progress

The main result is whether a resolved arm improves P1's paired whole-game score against J/B **and** avoids giving a fresh responder a larger P2 win rate than control. A J gain alone is insufficient if the new responder finds a substantial new weakness, as happened with the first opening menu. If guarded and unguarded score similarly, inspect root opt-out frequency and outside-value accuracy before concluding the guard adds little. If both fail, separate three possible causes using the saved diagnostics: incorrect composite responder/ranges, inaccurate or incomplete leaf values, and a real limit of one extra decision of search. Report effect sizes and uncertainty rather than setting a favorable threshold after seeing results.

Save a manifest with policy and source hashes, legal root coverage, menu, outside-value estimator, random seeds, paired evaluation settings, CFR+ budget, all timing and memory counters, and responder validation results. Raw values, root policies, game records, and logs go under `artifacts/cfr69_p22_first_response_resolve_20261020/`. Publish the completed summary under `docs/data/` and figures under `docs/figures/`, then link them here. This file is the plan, so it makes no claim that any arm has been run or improved P22 yet.
