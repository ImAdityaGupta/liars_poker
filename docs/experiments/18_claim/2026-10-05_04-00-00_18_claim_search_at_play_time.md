# 18-claim: search at play time (depth-limited re-solving)

**Status: B2 unsafe and SBR-value gadget pilots complete (5 October 2026); see [Pilot interpretation and next gate](#pilot-interpretation-and-next-gate-5-october-2026). Sσ and other bases remain planned.** Background: [search at play time](../../explainers/search_at_play_time.md). The 30-claim follow-up is [here](../30_claim/2026-10-05_04-00-01_30_claim_search_at_play_time.md).

## Summary

- **Question.** At each decision, take a trained policy σ and, instead of acting on σ's output, **re-solve a small subgame** around the current state, then play that solution. Does this lower exploitability? By how much, and does that depend on how good σ already is?
- **Why 18 claims first.** The search player is a fixed strategy that we can tabulate at every state, so its **exact exploitability** is computable. That gives a clean answer, and it lets us check that our depth-2 responder measures search players as well as it measures networks. The 30-claim experiment depends on that check.
- **No learning.** Everything here uses existing policies. The only new pieces are the re-solver and the tables of leaf values.
- **Design.**
  - Stage 1: three re-solving modes on five base policies, from 0.031 down to 0.00029.
  - Stage 2: depth, leaf values, iterations and a learned leaf model, on two of those policies.

## The search player, precisely

**Terms.**
- A *public state* is the claim history, `hid`. Claims strictly increase, so `hid` also fixes the order of play: every public state has exactly one path to it.
- The *searcher* is the player using search; the *opponent* is the other player.
- *Ranges* are distributions over a player's 10 hand types, given the public state.
- **Depth D** counts actions in the subgame, both players' together. D = 2 means: the searcher's action, the opponent's reply, then a leaf at the searcher's next decision.
- A call always ends the game, so calls inside the subgame are scored exactly from the truth tables, blockers included.

**At each searcher decision `hid`:**

1. **Build the subgame:** every sequence of up to D actions from `hid`. Each state's subgame is a **separate solve** with its own ranges, leaf values and alternatives. But its *shape* depends only on the last claim: which actions are legal, how the tree branches, and which claim each call would challenge. So states with the same last claim have subgames of identical shape. They can be stacked along a batch dimension and solved together, like a batch of same-sized images. The terminal payoff tables are also shared, because whether a claim is true depends only on the two hands. What differs per state is the data: the searcher's range, the opponent side and the leaf values.
2. **Leaves.** A leaf at public state `ℓ` gets the value of continuing from `ℓ` with **σ for both players**: a 10 × 10 matrix U_σ(ℓ)[my hand, opponent hand]. At 18 claims, U_σ is **exact for every state**, from one backward pass over all 2¹⁸ states (much like the exact BR solver's pass).
3. **The searcher's own range:** the deal distribution, reweighted by the searcher's **own re-solved strategy** at its earlier decisions on this path. This is *nested* re-solving: ranges follow what the search player actually played, not σ.
4. **The opponent side:** depends on the mode (next section).
5. **Solve:** 500 iterations of CFR+ over both ranges at once, with alternating updates and linear averaging.
6. **Play** the average strategy at the subgame's root, for all 10 of the searcher's hands. Move on to the next decision.

**The search player is an ordinary table.** Its strategy at `hid` is a deterministic function of `hid`:
- it depends only on re-solves along the unique path to `hid`;
- each re-solve covers all of the searcher's hands.

We fill a full `DenseTabularPolicy` with it and evaluate it exactly. Each seat is built separately: searcher-as-player-1 states from one pass, searcher-as-player-2 states from another. Each seat's strategy depends only on its own re-solves, with σ as the opponent model.

**Processing order.** States in increasing order of the number of claims made, two at a time (one searcher decision per round). A searcher decision depends only on re-solves two claims earlier. Within a level, batch all states with the same last claim; they share one tree. States where the searcher's own range is all zero can't affect exploitability; fill them with σ.

## Stage 1: re-solving modes (main result)

| Mode | Opponent side of the subgame | Notes |
| --- | --- | --- |
| **U**: unsafe | Opponent range = deal × σ's reach for the opponent's actions so far. No safety constraint. | Simplest. Usually good in practice, but nothing stops it from overfitting σ. Floor the range if σ's reach is tiny; record how often that happens. |
| **Sσ**: approximate gadget, σ values | At the root, each opponent hand may *opt out* for a continuation value derived from σ or a prior re-solve. These values need not bound what a best-responding opponent can get. | A useful heuristic comparison, **not a safe mode**, even with exact full-depth leaves. |
| **SBR**: best-response-value gadget | The same gadget, with alternatives equal to the opponent's **counterfactual best-response values against the blueprint σ**, in consistent units. | The reference for safe resolving when the full continuation is solved exactly and the gadget is implemented correctly. |

With σ-continuation depth limits, **none of these arms has a blanket safety guarantee**: the actual search player may re-solve after the leaf and a best responder need not follow σ. Sσ additionally lacks valid best-response opt-out values even at full depth. Exact evaluation measures what actually happens.

**Base policies** (all on the VM with exact exploitability measured; IDs from [`run_cfr_plus_18_approx_br_calibration.py`](../../../scripts/run_cfr_plus_18_approx_br_calibration.py)):

| Base | Policy | Exact exploitability | Why |
| --- | --- | ---: | --- |
| B1 | `02_k4096_online_0015` | 0.0313 | Above the 30-claim policy's level |
| B2 | `01_k4096_o4_0015` | 0.0230 | Close to 30-claim W2048 (about 0.017 under d=2) |
| B3 | `03_k4096_o4_0060` | 0.0113 | |
| B4 | `07_k4096_o4_0795` | 0.0029 | Good neural policy |
| B5 | `ramp8m/0885m/average_policy` ([Part B O4](2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)) | 0.00029 | Best 18-claim policy |

Each base is compiled to a dense table once (`compile_neural_to_dense`). Stage 1 is **3 modes × 5 bases = 15 search players**, all at D = 2, exact σ leaves and 500 iterations.

## Stage 2: what matters (on B2 and B5)

Each item changes one setting from the Stage 1 configuration, using the best mode from Stage 1.

| Variant | Change | Question |
| --- | --- | --- |
| D4 | Depth 4 | Does looking further help, or do leaves already carry the information? |
| ML | **Multi-valued leaves:** at each leaf, each opponent hand picks among σ, call-biased σ, and one claim-biased σ for each of 18 claims: up to 20 continuations, with illegal actions masked and probabilities renormalised. The searcher continues with σ. Compute each continuation table exactly. | Tests whether allowing opponent adaptation beyond the leaf makes the depth limit more robust. |
| LN | **Learned leaves:** U_σ from the leaf network the 30-claim run will use (trained the same way, on 18-claim self-play), not exact tables | How much does the 30-claim version lose from approximate leaves? |
| I100, I2000 | 100 or 2,000 CFR+ iterations | Is 500 enough; can it be cheaper? |
| CUR | Play the last iterate, not the average | CFR+'s last iterate is often good; it would halve the bookkeeping |

**About 10 search players.**

## Measurements

For every search player:

- **Exact exploitability, split by seat** (v* = 0.5373): the main number. Compared with the base policy's own.
- **Exact head-to-head value against σ:** the searcher in each seat against σ, as p₁ + p₂ − 1. Positive means search wins against its own blueprint.
- **Depth-2 responder (ε = 10⁻⁴, batched) against the search player,** next to its exact exploitability. **This calibrates the 30-claim measurement.** If d=2 recovers 92–100% for networks but less for search players, the 30-claim numbers must be read accordingly. Run d=3 too, on B2 and B5.
- **How much search changes play:** total-variation distance between search and σ strategies, weighted by the searcher's own reach. The fraction of states where search changes the **call** decision, given separately.
- **Re-solve convergence:** for a sample of re-solves, the subgame's own exploitability after N iterations, with the gadget included for safe modes.
- **Cost:** re-solves per seat (after skipping zero-range states), GPU seconds per seat, and milliseconds per single re-solve (needed to plan 30 claims).

## How to read the results

| Observation | Meaning |
| --- | --- |
| Large reductions for B1–B3 (for example 0.023 → below 0.01) | Search fixes the kind of errors the 30-claim policy has. Run the 30-claim experiment with the winning mode. |
| Reductions mostly at B1–B3, small or negative at B5 | Expected: a near-equilibrium σ leaves little to fix, and depth-limited leaves add their own error. Still worth it at 30 claims. |
| U beats Sσ | Compare their **exact exploitabilities**, not just local subgame values or head-to-head wins. Sσ is not a safe mode. |
| U is *worse* than σ for some base | Search may overfit σ's continuation or public ranges. Test the BR-value gadget before considering 30 claims. |
| Sσ close to SBR | The approximate gadget may be promising, but its exploitability still needs direct calibration at 18 claims. |
| LN close to exact leaves | The learned leaf model is good enough for 30 claims |
| d=2 recovers much less than exact on search players | Need a stronger responder (deeper, or better leaves) before trusting 30-claim search numbers |

## Cost

At D = 2 a subgame has at most about 170 leaves. Each CFR+ iteration involves 10 × 10 hand-pair work per node. Each seat has at most 2¹⁷ ≈ 131,000 searcher states, many skipped as unreachable.

Batched by last claim on the GPU may help, but the cost of solving all states is unknown. **Pilot B2 in U mode first:** verify one subgame's terminal and leaf values against direct continuation, time batches from several claim-count levels, count nonzero-range states, and estimate total time from those measurements before committing to Stage 1. Only then pilot SBR and Sσ. D = 4 must be timed independently.

Exact exploitability of a dense table takes seconds. The U_σ tables are 2¹⁸ × 10 × 10 float32, about 100 MB per base.

## B2 unsafe-search pilot (5 October 2026)

The first pilot used B2 (`01_k4096_o4_0015`) and D=2. The full searcher re-solved **both seats** at every reachable public state, using σ for the opponent's past actions, the searcher's own previously re-solved reach, exact σ-continuation values at leaves, and 500 CFR+ iterations per subgame. It was then tabulated and evaluated by the exact best responder. This is **U**, not Sσ or SBR.

**Correctness checks.** The claim truth tables matched the existing best-response implementation. The backward continuation pass gave blueprint self-play P1 win probability **0.535005275**, versus **0.535005281** from the independent fixed-policy evaluator. An initial discrepancy revealed a missing prior frequency for the searcher's own hand type in the root deal distribution; it was fixed before the full run. The saved search policy has maximum probability-sum error **5.96×10⁻⁷** and zero probability on illegal actions.

| Policy | Exact exploitability | BR wins as first / second |
| --- | ---: | ---: |
| B2 blueprint σ | **0.022956** | 0.547805 / 0.475151 |
| Full U search player | **0.177992** | 0.651602 / 0.526389 |

The search player beats σ head to head by **0.017679** when summed across both seats, yet is far more exploitable. Winning against the blueprint does not imply robust play. **U is not a candidate for 30 claims in this form.**

The builder solved 128,780 player-1 states and 128,590 player-2 states; it skipped 2,292 and 2,482 states with zero searcher-own reach. It took **135.9 seconds** on the RTX 4060 Ti. Dense neural compilation took 3.3 seconds and the exact σ-continuation backward pass 1.4 seconds. In 512-state batches, 500 iterations took about **0.28–0.31 seconds** at later claim levels. The mean local subgame Nash gap was about **10⁻⁶** across solved states, but the opening subgame's gap was **0.000256** at 500 iterations (0.00355 at 100, 0.0000245 at 2,000). Local convergence alone does not explain the large full-policy failure.

As a diagnostic, we blended U action probabilities into σ at every information set. This behavioral blend is **not** a safety construction:

| U weight | 0 | 0.01 | 0.05 | 0.10 | 0.25 | 0.50 | 1.00 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact exploitability | 0.02296 | **0.02260** | 0.02278 | 0.02503 | 0.03755 | 0.07209 | 0.17799 |

The 1% gain is small and specific to this one policy; it is not a reason to tune a blend on B2 alone. At the root, mean total variation between U and σ is **0.114** across hands. Across the whole dense table, 3.2% of rows differ by more than 0.1 total variation, even though the mean over all rows is only 0.020. Best responses can attack the damaging changes.

**Next gate.** The BR-value gadget pilot is reported below. Before expanding to other bases or 30 claims, investigate nested counterfactual promises and the depth-two leaf approximation. Increasing local iterations alone is unlikely to repair U's large full-policy failure.

Small archived outputs: [8-state timing](../../data/cfr_plus_18_search_at_play_time_20261005/timing_batch8.json), [512-state timing](../../data/cfr_plus_18_search_at_play_time_20261005/timing_batch512.json), [full B2 result](../../data/cfr_plus_18_search_at_play_time_20261005/full_b2_u500.json), [blend](../../data/cfr_plus_18_search_at_play_time_20261005/mix_audit.json), and [policy audit](../../data/cfr_plus_18_search_at_play_time_20261005/strategy_audit.json). The dense search policy is saved on the VM under `artifacts/cfr_plus_18_search_at_play_time/pilot_20261005/full_b2_u500/search_policy`.

## B2 SBR-value gadget pilot (5 October 2026)

This used the **same B2 blueprint, depth-two σ leaves, 500 CFR+ iterations and nested own reach** as U. At each subgame root, the opponent may opt out separately for each hand or enter the subgame. The opt-out value is that hand's conditional payoff from an **exact best response against σ**, computed with σ's searcher reach and card removal. The global exact-BR policy supplies these values at every public state. A root check reproduced the independently evaluated opponent BR win probability: **0.475151069 versus 0.475151067**. The subgame solver optimizes both players and the opponent's enter/opt-out decision.

| Policy | Exact exploitability | BR wins as first / second | Head-to-head advantage over σ |
| --- | ---: | ---: | ---: |
| B2 blueprint σ | **0.022956** | 0.547805 / 0.475151 | — |
| Unsafe U, 500 iterations | **0.177992** | 0.651602 / 0.526389 | +0.017679 |
| SBR-value gadget, 500 iterations | **0.020091** | 0.547754 / 0.472337 | +0.011691 |

The corrected SBR-value policy improves B2 by **0.002865 (12.5%)**, almost entirely through the second seat. It removes U's large failure and still gains against σ head to head; that head-to-head gain is much larger than the improvement in exploitability. The builder solved 130,110 first-seat and 130,083 second-seat states and took **219.4 seconds** on the RTX 4060 Ti, versus U's 135.9 seconds. Its mean measured local gaps were about **5×10⁻⁶ / 4×10⁻⁶** by seat. The exact BR opt-out calculation, neural compilation and final policy evaluation add time beyond the builder. The policy is saved on the VM under `artifacts/cfr_plus_18_search_at_play_time/pilot_20261005/sbr_b2_corrected/search_policy`.

An initial full run had an incorrect opponent reply regret update: it included the opponent's own gadget-entry reach. Its root gap stalled at about 0.003 even after 10,000 iterations, so its policy result is **invalid**. After removing that factor and weighting the opponent's average reply strategy by gadget entry, the root gap fell from **0.000116 at 500 iterations** to **0.000008 at 2,000 iterations** (numerically zero at 10,000). The [invalid result](../../data/cfr_plus_18_search_at_play_time_20261005/full_b2_sbr500_invalid_own_reach.json) is retained only to document this failure. The corrected saved policy has zero illegal-action mass and maximum probability-sum error **4.9×10⁻⁶**. Its mean root total variation from σ is **0.084** across hands.

**What this does and does not test.** The opt-out values are exact *against the original blueprint*. They are not propagated from one re-solve to the next as opponent counterfactual bounds. Also, depth-two leaves force σ continuation even though the actual searcher will re-solve again later. Consequently this is a **BR-value gadget pilot**, not a verified safe-resolving implementation. The B2 gain justifies testing another blueprint before considering 30 claims. A safety-focused extension would carry forward the opponent's promised counterfactual values and check at each nested re-solve that they cannot increase; full-policy exact BR remains decisive.

Archived [corrected full-policy result](../../data/cfr_plus_18_search_at_play_time_20261005/full_b2_sbr500.json), [root convergence](../../data/cfr_plus_18_search_at_play_time_20261005/sbr_root_convergence_corrected.json), and [policy audit](../../data/cfr_plus_18_search_at_play_time_20261005/sbr_strategy_audit.json).

## Pilot interpretation and next gate (5 October 2026)

**1. U's failure is the classic depth-limited trap, not a convergence problem.** Local subgame gaps were about 10⁻⁶, so the re-solves were solved well; what they solved was the wrong problem. Two mechanisms, both expected from the literature:
- **The leaves trust σ's future mistakes.** Each leaf assumes the opponent plays σ after two plies. The re-solve can therefore steer into lines where σ's continuation is weak, and a best responder doesn't make σ's mistakes.
- **The re-solve trusts σ's ranges.** The opponent's range is σ's reach. After a best responder deviates, its hand distribution is not σ's, and the search exploits a range the responder doesn't hold.

U's +0.018 head-to-head gain over σ is a symptom of the same overfitting, not a partial success.

**2. SBR's gain is real but modest, and one-sided.**
- 0.0230 → 0.0201 (12.5%).
- The entire gain is in the **searcher's player-1 strategy**. The responder moving second fell from 0.4752 to 0.4723; the responder moving first was unchanged (0.54781 → 0.54775).
- Searching as player 2 bought nothing on B2. One possibility is that B2's player-2 errors lie beyond two plies; D4 will show whether that's it.

**3. SBR's opt-out values may be inconsistent with its ranges.** They are best-response values against **σ's** searcher range. The subgame, though, is solved against the searcher's **actual** range after nested re-solves. Once the two differ, the gadget compares values computed under different beliefs. That may limit the gain, and it is one reason the construction is not provably safe (see "nested counterfactual promises" above).

**4. The decisive point for 30 claims.** SBR needs exact best-response values against σ at every public state, and those do not exist at 30 claims. The version that can run there is the one not yet tested:
- carry the opponent's promised counterfactual values forward from the previous re-solve (DeepStack-style continual re-solving, the Sσ row above);
- at the searcher's first decision, take them from σ's values.

This is also the principled fix for point 3, because the promises then come from the strategy actually played so far. With σ-continuation leaves it still has no blanket guarantee; exact evaluation decides.

**Next gate, in order.** Each step costs about 2–4 minutes of building plus exact evaluation.

| Step | What | Decides |
| --- | --- | --- |
| 1 | **SBR on B1, B3, B4 and B5** | Does the 12–13% hold, grow for weaker blueprints, or turn negative near equilibrium (B5)? |
| 2 | **Carried-forward values (proper Sσ) on B2** | Near SBR's 0.0201 → 30-claim search is viable with this mode. Near U → it isn't with σ-continuation leaves. |
| 3 | **D4 and multi-valued leaves (ML) on B2**, each with SBR and with carried-forward values | Is the leaf the bottleneck? A large gain, or player-2 search starting to help, says yes. |
| 4 | **Depth-2 responder against the best search players**, next to their exact exploitability | Whether the 30-claim measurement can be trusted for search players |

Only after steps 1–4 should the 30-claim experiment be planned in detail.

**Expectation.** If the gain stays near 12% at a 30-claim-like blueprint, search at play time is a modest addition, not a step change. The gap to equilibrium would still have to close through training. Better leaves (step 3) are what could change this.

## Implementation notes for Codex

- **Reuse:**
  - [`cfr_plus_dense.py`](../../../liars_poker/algo/cfr_plus_dense.py): truth matrices, blocker matrices, terminal utilities, vectorised CFR+ over (state, hand); a subgame is a restriction of this with leaves and a gadget.
  - [`br_exact_dense_to_dense.py`](../../../liars_poker/algo/br_exact_dense_to_dense.py): exact evaluation, plus state values for the SBR alternatives.
  - `compile_neural_to_dense` in [`neural.py`](../../../liars_poker/policies/neural.py) for the bases.
- **New module** `liars_poker/algo/resolve_dense.py`. Write it generic over the spec, so 30 claims reuses it with a learned leaf function:
  - the leaf-table backward pass (U_σ and the two biased variants);
  - the batched subgame CFR+ with an optional gadget;
  - nested range bookkeeping;
  - a builder that returns the search player as a `DenseTabularPolicy`.
- **Correctness checks before the main runs:**
  - With D large enough to reach every terminal, U mode at the root must agree with a full-game CFR+ solve **at the same iteration count**, including the same payoff and averaging conventions. At 2,000 iterations the existing exact reference is around 0.0069; this check must not demand a result below B5's 0.00029.
  - Setting the strategy to σ everywhere must reproduce U_σ at the root, and σ's exact exploitability.
  - Gadget sanity: with alternatives set very low, Sσ must match U on the same ranges.
- **Driver:** `scripts/run_cfr_plus_18_search_at_play_time.py`, one atomic JSON per (base, variant): exploitability by seat, head-to-head, d=2/d=3 results, change statistics, timings. Save each search player's dense table under `artifacts/cfr_plus_18_search_at_play_time/main_<date>/<base>/<variant>/` so it can be loaded in the UI.
