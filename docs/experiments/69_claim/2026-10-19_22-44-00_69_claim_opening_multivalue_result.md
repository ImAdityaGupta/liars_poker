# 69-claim opening multivalued-leaf experiment

**Run:** 19 October 2026  
**Policy:** pinned D8M 42,752-iteration average, SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`  
**Compute:** existing Vast instance `56767561`, RTX 3060, about $0.0817/hour; retained running as requested.  
**Question:** Can a one-decision solve at the start of a 69-claim game improve whole-game play, and does a small opponent-continuation menu make that improvement robust?

![Opening-block mass and paired complete-game scores](../../figures/cfr69_opening_policy_20261019.png)

The opening solve has ample opportunity to change play: the three-option policy picked a different opening from the snapshot in **76.2%** of 200,000 paired games. It did **not** improve the first-seat score against J. A single-continuation solve gained a small but resolved **+0.228 percentage points** against J, while becoming highly vulnerable to a depth-one responder rebuilt for that modified policy. This is evidence that the opening matters, and that our current leaf menu and estimates are insufficient for a robust replacement policy. It is not evidence against deeper or better-valued resolving.

## Construction

The candidate changes only player 0's opening row for each of 126 private hand types, then follows the frozen D8M snapshot. The other player observes the opening claim and its own hand before choosing a continuation. For every candidate hand, all 69 possible opening claims, and three opponent continuations, we collected 64 conditional-deal replicates: **1,669,248 complete-game return estimates**. CALL outcomes were integrated exactly; continuing claims used common random draws across the three options. The options were snapshot play, fourfold increased CALL propensity, and fourfold increased raise propensity. Data collection took 825 seconds on the VM.

A neural leaf-value model trained on 48 replicates per hand and validated on the other 16. Its held-out MSE was **0.1129**, versus **0.4910** for the constant option-wise baseline. Error is concentrated where play actually opens: snapshot-option MSE was **0.338** for rank-high openings and **0.328** for pair openings, compared with 0.00019 for full houses. The large early-block error and the narrow continuation menu are material limitations; a low global MSE is not a sufficient policy-selection check.

The opening game uses the exact hand-pair chance distribution, including card removal. The opponent chooses one leaf option per `(opening claim, opponent hand)` information set, shared across all candidate hands. We solved 2,000 regret-matching-plus iterations and evaluated four frozen arms:

| Arm | Opening rule | Chance-weighted total variation from snapshot |
|---|---|---:|
| B | D8M snapshot | 0 |
| S | Best opening against the snapshot continuation | 0.800 |
| M2000 | Three-option opening game, 2,000 iterations | 0.732 |
| M_half | Half B plus half M2000 | 0.366 |

The solver's predicted robust value for M2000 was higher than for B, but independent held-out rollout estimates of the difference were too noisy to establish an improvement. S's predicted signed payoff against the snapshot continuation increased by about **0.087** over B; its held-out rollout estimate increased by only **0.033**, with a wide interval. That shrinkage is a warning about selecting an opening by maximizing imperfect fitted values. The whole-game tests below are the decisive measurements.

## Paired complete games

All scores below are candidate first-seat win probabilities; the second seat and post-opening candidate play remain the D8M snapshot. Each comparison uses identical deals and action uniforms within a run. Intervals are normal 95% intervals for paired differences in **percentage points**.

| Arm | Against J, 200,000 games | Change vs B | Snapshot self-play, 50,000 games | Change vs B |
|---|---:|---:|---:|---:|
| B | 53.369% | reference | 49.537% | reference |
| S | 53.597% | +0.228 [**+0.077, +0.379**] | 49.645% | +0.108 [−0.204, +0.421] |
| M2000 | 53.263% | −0.106 [−0.253, +0.041] | 49.515% | −0.021 [−0.324, +0.281] |
| M_half | 53.228% | −0.141 [**−0.267, −0.015**] | 49.584% | +0.047 [−0.216, +0.310] |

The +0.228 point J gain is a real fixed-opponent effect at this sampling precision. It is small for a change to 80% of openings. No arm showed a clear self-play gain in 50,000 games. M2000 changed 76.2% of sampled openings and moved mass from rank-high claims (48.4% under B to 21.6%) mostly to pairs (50.8% to 65.7%), two-pair claims and trips. These shifts concentrate policy selection in the hardest-to-predict leaf-value blocks.

## Adaptive depth-one responder

For each arm we rebuilt a belief-aware depth-one responder against that arm's **modified opening rows**. The responder then played complete games; the candidate retained snapshot continuation play. Thus each arm faces its own tailored responder. This is a limited robustness check, not an exact best-response or Nash exploitability measurement.

| Arm | Win rate vs its tailored depth-one responder, 100 paired deals | Change vs B (percentage points) |
|---|---:|---:|
| B | 43.14% | reference |
| S | 16.99% | −26.15 [−35.45, −16.86] |
| M2000 | 31.43% | −11.72 [−21.31, −2.13] |
| M_half | 40.38% | −2.76 [−12.40, +6.88] |

The samples are small and the intervals wide, but the S and M2000 losses are large enough to reject these as robust opening replacements. The result is consistent with the opponent menu missing profitable adaptive continuations, especially in the longer game after the opening. It may also reflect leaf-value selection error in early claims.

The B rate of 43.14% in this 100-deal pilot looks lower than the historical D8M depth-one score suggests because it is a noisy first-seat estimate. The historical `0.08389` score is `responder_first_win + responder_second_win - 1`, not a single-seat loss. For this exact snapshot, `responder_second_win = 0.541864`, so the corresponding candidate-first win rate is **45.814%**. An independent 200-deal responder run below measured **45.866%** for B, matching that expectation.

## Exact immediate-CALL follow-up

![Exact-CALL opening mass and fresh paired J scores](../../figures/cfr69_opening_immediate_call_20261019.png)

The first menu had no option that forced an immediate opponent CALL. We therefore added its **exact** signed terminal value for every opening and hand pair, and solved a new four-option opening policy (`M_call`) plus a half-strength mix. The new predicted four-option robust value improved, but this was a model prediction. Fresh whole games and a newly rebuilt responder rejected the candidate:

| Arm | Against J on 100,000 fresh paired deals | Change vs B (percentage points) | Against tailored depth-one responder, 200 paired deals | Change vs B (percentage points) |
|---|---:|---:|---:|---:|
| B | 53.389% | reference | 45.866% | reference |
| M2000 | 53.181% | -0.208 [-0.414, -0.003] | 27.668% | -18.20 [-24.69, -11.71] |
| M_call | 52.989% | **-0.400 [-0.604, -0.195]** | 27.993% | **-17.87 [-24.31, -11.43]** |
| M_call_half | 53.300% | -0.089 [-0.265, +0.087] | 38.186% | -7.68 [-14.53, -0.83] |

This exact terminal option neither improved the J score nor covered the adaptive responder. The responder can exploit later play and opening-dependent beliefs; immediate CALL is only one action at the leaf. The four-option value still relies on the fitted neural estimates for its other three continuations.
The [follow-up data extract](../../data/cfr69_opening_immediate_call_20261019.json) includes the opening-block changes and paired game records summary.

## Did the neural leaf fit help?

We also compared selection from the fitted snapshot-continuation values with selection from the **raw 48 training rollouts per hand and opening**. On the untouched 16-rollout validation split, the fitted selector improved signed return over B by `+0.033` [-0.010, +0.076]; the raw-mean selector changed it by `-0.022` [-0.060, +0.015]. The paired fitted-minus-raw difference was **+0.055 signed return** [+0.0005, +0.1104], or +2.77 percentage points in win-probability units. The selected claim agreed for only 20.6% of hand types. With just 16 validation replicates, the interval is fragile, but this test shows that the network's smoothing is useful relative to naive tabulation. It does **not** establish that the network is accurate enough for a large policy change. Full diagnostics are in [the model-selection extract](../../data/cfr69_opening_model_selection_20261019.json).

## Interpretation and next experiment

The result separates three issues. First, a policy decision made in every game can beat a fixed benchmark, even with frozen continuation play. Second, the three hand-crafted continuation options are far from the set of dangerous responses: the tailored depth-one responder finds a large loss. Third, leaf-value accuracy is weakest for rank-high and pair openings, where virtually all opening probability lives.

The next informative build should generate a response **to the changed opening policy**, evaluate that response's continuation values on fresh games concentrated on claims 0–11, then re-solve and score on untouched deals against both J and a newly rebuilt responder. It should also audit the opening values selected by the solver with more independent samples, since uniform collection spent much of its budget on full houses and quads that almost never open. A second decision in the solve should let the candidate react coherently after its opening rather than reverting immediately to a snapshot trained under different opening ranges. These are separate interventions; changing both at once would obscure which one helps. Root safety constraints become relevant when resolving after earlier public play. At the game's initial root, the failure here comes from an incomplete or inaccurate leaf game, not from a missing prefix-safety gadget.

## Reproduction and artifacts

Sources: `scripts/collect_cfr69_opening_values.py`, `fit_cfr69_opening_values.py`, `solve_cfr69_opening_game.py`, `solve_cfr69_opening_immediate_call.py`, `evaluate_cfr69_opening_vs_j.py`, `evaluate_cfr69_opening_vs_depth1.py`, `analyze_cfr69_opening_model_selection.py`, and `summarize_cfr69_opening_experiment.py`. The underlying Git HEAD was `efbca10f2a23d192309487739a2eaa09f7f48b3a`; these experiment scripts were uncommitted working-tree files, transferred selectively and hash-checked where used on the VM. Seeds: collection 604079, fit 604080, J pilot 604081, first responder 604082, 200k J 604083, snapshot self-play 604084, fresh exact-CALL J 604085, second responder 604086. The 200k J run took 1,153 seconds; the 50k self-play run took 246 seconds; the fresh 100k J run took 546 seconds. The source snapshot, fit, solve, and paired-game raw arrays are retained under `artifacts/cfr69_opening_*_20261019/`; compact results are in [the data extract](../../data/cfr69_opening_policy_20261019.json).

The first J-game results archive SHA256 is `154c9c9777287da5f24d6bc9ffa1b58e745fb52ceae0e50a44ab904ceda59bc5`; the self-play archive SHA256 is `614671ac4419515a0cff604a75fc86541664e09fbb1ee50fe2bab0418dac57ab`; the fresh exact-CALL J archive SHA256 is `a8afcd384161769a2a827be0913cbcdf227a98fb9f21aa7ece98c2d7159da8f3`. All were verified after local transfer. The VM was not stopped.
