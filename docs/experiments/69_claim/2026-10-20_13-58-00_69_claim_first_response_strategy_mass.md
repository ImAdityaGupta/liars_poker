# 69 claims: where the first-response resolver moves probability mass

**20 October 2026.** This is a read-only analysis of the saved *valid v2 iteration-1* response tables. The [method and score](2026-10-20_13-30-00_69_claim_guarded_first_response_first_iteration.md) are documented separately. The ongoing meta worker was not modified for this analysis.

![P22 opening and resolved first-response action mass](../../figures/cfr69_p22_first_response_probability_mass.png)

## What is being compared

P1 still opens with **P22** and plays **B** after its first response. Only P1's response to P2's *first raise* changes, and only at the selected 100 public `(opening c, raise r)` roots. We compared every saved `policy_P01.npy` action row with B's action probabilities for the same public history and P1 hand. To measure consequential changes, we weighted each `(c,r,h1,h2)` by the exact deal probability, P22's opening probability, and either B's or J's probability of making raise `r` with P2 hand `h2`. These are actual first-response reach weights against **fixed B or J**, including blockers. They differ from the counterfactual weights used inside the root gadget, which intentionally omit P2's raise probability.

The recomputed mass of every selected public root matched the saved independent B/J root-distribution reports to at most `1.2e-8` absolute mass. The 100 roots represent **73.79% of all games against B** and **69.50% against J** under P22. P2 calls immediately or chooses a root outside the panel in the other games; the new response policy cannot affect those paths.

## The overall change

| P2 policy used to weight reach | Total variation from B, conditional on reaching panel | B `CALL` at P1 response | Resolved `CALL` | B mean raise distance in claim IDs | Resolved mean raise distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | **0.243** | 33.63% | **37.08%** | 7.66 | **9.12** |
| J | **0.239** | 35.74% | **39.36%** | 8.20 | **9.68** |

Total variation measures how much of each action distribution is reallocated. The unweighted mean over all 100 roots and all 126 P1 hands was 0.331; the *reached* B/J-weighted mean is about **0.24** because some of the largest changes occur in less visited rows. Across **all** games, including those where this policy never acts, the weighted action mass moved is 0.179 against B and 0.166 against J. These are distributional distances, not observed game-score gains.

Among games that reach one of the 100 roots, the action-family masses are:

| Action | B response vs B P2 | Resolved vs B P2 | B response vs J P2 | Resolved vs J P2 |
| --- | ---: | ---: | ---: | ---: |
| `CALL` | 33.63% | **37.08%** | 35.74% | **39.36%** |
| Rank-high raise | 1.81% | 1.52% | 2.03% | 1.69% |
| Pair raise | **30.89%** | 25.77% | **26.15%** | 21.61% |
| Two-pair raise | 21.46% | 22.55% | 23.16% | 23.56% |
| Trips raise | 8.61% | 8.54% | 8.88% | 8.76% |
| Full-house raise | 3.45% | **4.37%** | 3.88% | **4.85%** |
| Quads raise | 0.15% | 0.18% | 0.16% | 0.17% |

The dominant reallocation is **away from pair raises**, especially `Pair:6` and `Pair:5`, toward `CALL` and some later or stronger claims. Against B, `Pair:6` loses 1.36 percentage points of *all-game* probability mass and `Pair:5` loses 1.05 points; `CALL` gains 2.55 points. The longer average raise distance shows that the non-calling portion also changes: this is not only a higher call frequency. Against J the same pattern holds, with `CALL` gaining 2.51 all-game points and pair raises losing 3.16 points in total.

## Where the changes appear

The largest reached-root contributors under B weighting include:

| P1 opening → P2 raise | Reach, all B games | Conditional TV from B | P1 `CALL`: B → resolved |
| --- | ---: | ---: | ---: |
| `Pair:5 → Pair:6` (10,11) | 3.7% | 0.239 | 49% → 54% |
| `Pair:4 → Pair:5` (9,10) | 3.2% | 0.220 | 46% → 50% |
| `RankHigh:3 → RankHigh:6` (2,5) | 2.1% | 0.303 | about 0% → 0% |
| `RankHigh:6 → Pair:4` (5,9) | 1.9% | 0.324 | 18% → 24% |

The `(2,5)` root illustrates why call rate alone misses part of the story: there the resolver reshuffles *which higher claim* P1 chooses. For hand ranks `[3,4,5,6]`, B puts 51% on `Pair:2`; the resolved row instead puts 28% on `Pair:1` and 23% on `Pair:4`, while almost never calling.

Even at one public root, there is no uniform “call more” rule. After `Pair:5 → Pair:6`, P1 hand `[2,2,3,6]` goes from 2% to 27% `CALL`, with substantial mass moving away from `TwoPair:3,2` toward `TwoPair:6,2`. At that **same** public root, hand `[1,3,4,6]` goes from 85% to 64% `CALL` and gives 20% to `TwoPair:6,5`. The response is hand conditioned and changes both bluff catching and raise selection. These are concrete high-reach rows, but they do not by themselves establish which changes caused the whole-game score gain.

## Relation to the earlier opening policies

The frozen P22 opening itself is a moderate shift from the original B opening: chance-weighted opening-row TV is **0.271**. Rank-high opening mass falls from **48.4% under B to 41.1% under P22**; pair mass rises 50.8% → 52.9%, two-pair 0.6% → 2.7%, and trips 0.2% → 3.2%. The earlier exploratory `S` and `M2000` opening policies moved much farther from B (TV about 0.80 and 0.73); `M2000` pushed rank-high openings down to about 21.6% and proved highly vulnerable to its tailored depth-one responder. P22 retains much more of B's opening structure. The new response policy makes another *local* change of about 0.24 TV where reached, while preserving P22's opening and B's later decisions. Opening and response mass have different denominators, so their percentages should not be added together.

The first v2 [whole-game depth-one result](2026-10-20_13-30-00_69_claim_guarded_first_response_first_iteration.md) improved P1 by 1.784 percentage points on 131,072 paired games per policy. The mass analysis explains **what changed**, not a causal decomposition of that improvement. In particular, these reach weights are for B and J; a fresh responder can alter its first raises and change which response rows matter. A useful follow-up is to repeat the weighting under R1 once its first-raise distribution is saved, then test whether the newly emphasized actions retain their value against held-out continuations.

Reproduction: [analysis script](../../../scripts/analyze_cfr69_first_response_prob_mass.py), [plot script](../../../scripts/plot_cfr69_first_response_prob_mass.py), and local [raw analysis JSON](../../../artifacts/cfr69_guarded_first_response_v2_analysis_20261020/probability_mass_analysis.json). The pinned P22 table and B/J policies are the ones in the active run; the 100 saved response tables were copied read-only from its v2 iteration-1 artifacts.
