# 69 claims: how the nested meta policies M01–M10 and mu02 play

This note began with M02, the second iteration; later sections add M07, M08, M09 and M10, J, and a breakdown of what P1 holds when it claims. Where a comparison included M08, it now includes M10, the last of the series, as well. The opening, claim-support, call and first-response figures also include mu02, from the [mu series](#mu02-the-m-recipe-with-the-hybrid-suffix-26-october-claude), which plays the hybrid suffix instead of B after P1's first two decisions.

The [self-contained HTML version](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.html) covers only the M01/M02 sections, up to *Next meta iteration*.

**22 October 2026.** M02 is the playable P1 policy after adding a fresh depth-one P2 responder to the B/J/call continuation menu. It saves P1's opening and first response, then follows B. This note compares it with pure B, P22 followed by B, and the first nested policy (M01). The [plot script](../../../scripts/plot_cfr69_nested_m02_policy.py) and its [numeric summary](../../figures/cfr69_nested_m02_policy_comparison.json) reproduce the figures from the saved policies.

## Result and cost

| P1 policy | P1 wins vs its own fresh P2 depth-one responder | P1 wins vs fixed B | P1 wins vs fixed J |
| --- | ---: | ---: | ---: |
| Pure B | 45.7154% (historical corrected run) | 49.8686% | 53.4196% |
| P22 then B | 45.9225% (historical corrected run) | — | — |
| M01 | 44.6693% [44.5436, 44.7951] | 50.6880% | 54.0003% |
| **M02** | **46.9272% [46.8206, 47.0338]** | **50.0087%** | **52.8423%** |

M02 improves the one-sided depth-one score by 2.258 percentage points over M01 and by 1.212 points over pure B. Each policy has a fresh, policy-specific responder; the historical B/P22 comparisons are unpaired. The 95% interval for M02 covers game sampling conditional on that responder, not error in finding the responder. M02 is only 0.1401 points better than pure B against fixed B on paired games [0.0222, 0.2581], and it is 0.5774 points worse against fixed J [-0.6921, -0.4627]. The improvement is therefore specific to the current attacker metric, not a uniform improvement against known opponents.

The R1 continuation column took 3,843 seconds with eight workers. The subsequent 1,000 update GPU CFR+ solve took 168 seconds after loading its tables. M02's final depth-one score used 64 replicates of 8,192 whole games. The evaluation initially crashed on a rare float32 opening-row rounding case; the [evaluator fix](../../../scripts/run_cfr69_guarded_first_response.py) clips the sampled action index to the last legal index, and the 64-replicate score above is from the completed corrected run.

## Opening behavior

![Opening claim distributions for B, P22 followed by B, M01, and M02](cfr69_nested_m02_opening_comparison.png)

These are exact marginals over the game’s ordered deal distribution, not counts from sampled games. M02 opens on a high claim 42.48% of the time and a pair 55.27%; M01 uses 43.17% and 55.79%. M02 puts 1.41% on two pair and 0.78% on trips, versus M01’s 0.77% and 0.21%. P22 is still more inclined to open on trips (3.17%). The changes within high and pair claims are much larger than the family totals suggest: the deal-weighted total variation distance between M02 and M01 opening rows is **25.15%**. The corresponding distances are 23.36% to P22 and 21.57% to B. This is a substantial redistribution of opening probabilities, although the score alone cannot tell us which changes helped.

## First-response behavior

![Reach-weighted first-response changes from M01 to M02](cfr69_nested_m02_response_changes.png)

For this figure, P1 uses M02's opening and P2 uses B for its first reply. Each root's reach is summed exactly over ordered deals, with P2's B reply probability for its hand. P1 reaches a first-response decision in **83.62%** of games under this pairing. Conditional on reaching one, the mean hand-weighted total variation between M01 and M02 response rows is **28.80%**. The top chart ranks public roots by `reach × conditional total variation`; the heatmap gives M02 minus M01 action probabilities after averaging over the *reached* P1 hand distribution at each root. Blue means M02 raises or calls more often; red means less often.

| Opening → P2 raise | Reach vs B | Conditional response-row variation | Contribution to overall change |
| --- | ---: | ---: | ---: |
| 55 → 66 | 3.79% | 24.05% | 0.912 pp |
| 44 → 66 | 2.95% | 29.44% | 0.869 pp |
| 5h → 6h | 1.88% | 45.67% | 0.858 pp |
| 44 → 55 | 3.01% | 28.34% | 0.853 pp |
| 4h → 6h | 1.70% | 47.06% | 0.802 pp |

Claims use card shorthand: 5h is "high 5", 55 a pair of fives, 6655 two pair, 555 trips, 55566 fives full of sixes, 5555 quads.

The differences often move probability between *raises*; many large changes are not changes in call frequency. Because this uses M02's opening to weight both response policies, it compares their action choices at the same encountered roots. It does not measure the separate effect of changing the opening on root reach. These policy distances are descriptive, not a decomposition of the depth-one score gain.

## Behavioural summary (22 October; Claude)

[`analyze_cfr69_nested_m02_behaviour.py`](../../../scripts/analyze_cfr69_nested_m02_behaviour.py) summarises the saved policies exactly over ordered deals ([numbers](../../figures/cfr69_nested_m02_behaviour.json)). P2's first reply is B. "P(true)" is the probability that a claim is true for the actual pair of hands, given P1's hand and P2's B reply. "Hand information" is the mutual information between P1's hand and its action. The response columns weight all four policies by **M02's** opening, so differences come from the responses alone. Each policy's own opening gives the same ordering. J is the June production policy, the fixed opponent in the score tables; here it plays P1, with the same B reply.

| | B | J | M01 | M02 |
| --- | ---: | ---: | ---: | ---: |
| First response: call rate | 34.0% | 35.2% | 36.3% | 34.9% |
| First response: P(true) of P1's raise | 0.561 | 0.548 | **0.618** | 0.566 |
| First response: hand information (bits) | 1.21 | 1.14 | **1.58** | 1.30 |
| First response: mean raise jump (claims) | 7.8 | 8.5 | 8.3 | 8.2 |
| Opening: 6h share | 19.0% | 15.0% | 16.8% | **10.7%** |
| Opening: 55 + 66 share | 24.1% | 29.7% | 26.6% | **32.0%** |
| Opening: hand information (bits) | 0.54 | 0.86 | 0.68 | 0.64 |

- **M01's first responses gave away its hand.**
  - Its raises were much more often true than B's, and its actions carried 0.37 more bits about its hand.
  - That suits the fixed B/J/call menu M01 was solved against: those continuations don't adapt to how honest P1's raises are. It is consistent with M01's gains against fixed B and J.
  - A fresh responder that knows M01's policy can read the hand from its raises. M01 had the worst depth-one score of the four.
- **M02 restored B's level of bluffing in the first response.** Its raise truth and hand information are back near B's. Having R1 in the menu evidently made honest raises costly. M02 gave back most of M01's gain against fixed B and J, and lost 0.58 points against J. This is the expected trade between exploiting the known continuations and being robust to a responder that adapts.
- **M02's opening moved towards P22's shape**, though no P22 values were used in its solve:
  - much less 6h (19% under B, 10.7% under M02, 10.6% under P22);
  - less 11 and 22;
  - more 55 and 66.

  For unpaired hands, M01 often opened 6h without holding a six. For example, 1245 opened 6h 27% of the time; M02 opens 55 25% of the time instead. P22 was solved against a menu of 22 depth-one responders (R0–R21), so this convergence weakly suggests the shape is robust rather than noise. *(Later iterations did not keep this shape: by M07 high-card openings had almost disappeared. See [M07 compared with M02](#m07-compared-with-m02-22-october-claude).)*
- **Much of the measured change is reshuffling within a family.**
  - First response, M01 → M02: total variation is 28.8% claim by claim, 17.2% after merging claims into family and call, and 9.0% in call probability alone.
  - Opening: 25.2% claim by claim, but only 11.0% by family.
  - The heatmap's strongest cells are single-claim swaps among neighbouring two-pair and trips raises. P1 may be close to indifferent between those, so they may be solve noise. A second M02 solve with another seed would show how much of the 25–29% is reproducible.

These are associations, not a decomposition of the score. They suggest the depth-one gain comes from **making the first response less informative**, not from calling more accurately.

## Next meta iteration

The next continuation column is the fresh P2 depth-one responder to **M02**. B and J columns remain valid, since P1 follows B after the three-claim cut; only the new responder needs a new column. The third menu will contain B, J, R1, R2, and immediate call. Its CFR+ run is configured for **2,000 updates**, each aggregating **two 32,768-deal microbatches before regret clipping** for each traverser: 131.072 million sampled deals per player. This keeps each GPU batch at the measured efficient size while giving twice as many roots per update. Based on M02 throughput, expect roughly 12–20 minutes for this solve after table loading. R1's previous full responder column took 64 minutes; R2 may differ. Actual time may change with the larger menu and concurrent VM work. The [dashboard](http://127.0.0.1:18789/) shows the column, solve, and scoring stages.

## M07 compared with M02 (22 October; Claude)

M03 to M07 each added the fresh depth-one responder to the previous policy (R2 to R6) to the continuation menu, then solved for 2,000 CFR+ updates. M07's menu is therefore B, J, Call and R1–R6. P1 still follows B after its first response.

[`analyze_cfr69_nested_meta_trajectory.py`](../../../scripts/analyze_cfr69_nested_meta_trajectory.py) computes everything below exactly over ordered deals from the saved snapshots ([numbers](../../figures/cfr69_nested_meta_trajectory.json)). The two M02-versus-M07 figures come from the [plot script](../../../scripts/plot_cfr69_nested_m02_policy.py) run with `--names M02,M07 --tag m07` ([numbers](../../figures/cfr69_nested_m07_policy_comparison.json)). The M04–M07 snapshots and evaluation metrics were copied from the 5090; their SHA-256 hashes match. As above, P2's first reply is B in all behaviour statistics. The solve itself also updates P2's first reply, which these figures don't use.

![Scores, behaviour and step size from M01 to M10](cfr69_nested_meta_trajectory.png)

The figure runs to M10. M08, M09 and M10 ran longer solves of 4,000, 5,000 and 6,000 updates ([M08](#m08-the-final-longer-solve-22-october-claude), [M09 and M10](#m09-and-m10-longer-solves-again-26-october-claude)). Dashed lines are references: B in grey, J in ochre, P22 in teal.

### Scores

| P1 policy | vs own fresh depth-one responder | Gain over pure B vs fixed B | Gain over pure B vs fixed J | Opening claim true |
| --- | ---: | ---: | ---: | ---: |
| Pure B | 45.72% | — | — | 72.6% |
| Pure J | — | — | — | 68.3% |
| M02 | 46.93% [46.82, 47.03] | +0.14 [+0.02, +0.26] | −0.58 [−0.69, −0.46] | 70.9% |
| M03 | 48.32% [48.20, 48.43] | +0.25 [+0.11, +0.40] | −0.72 [−0.86, −0.58] | 64.4% |
| M04 | 48.59% [48.48, 48.69] | +0.13 [−0.02, +0.27] | −0.76 [−0.91, −0.62] | 62.4% |
| M05 | 48.63% [48.52, 48.75] | +0.11 [−0.04, +0.26] | −0.74 [−0.89, −0.60] | 61.7% |
| M06 | 48.67% [48.55, 48.79] | +0.11 [−0.04, +0.26] | −0.78 [−0.92, −0.63] | 61.4% |
| M07 | 48.72% [48.60, 48.84] | +0.10 [−0.05, +0.25] | −0.82 [−0.97, −0.68] | 61.3% |
| M08 (4,000 updates) | 48.87% [48.73, 49.01] | +0.24 [+0.08, +0.39] | −0.67 [−0.82, −0.52] | 61.0% |
| M09 (5,000 updates) | 48.87% [48.74, 49.01] | +0.24 [+0.09, +0.39] | −0.71 [−0.86, −0.56] | 61.0% |
| M10 (6,000 updates) | 48.82% [48.69, 48.96] | +0.22 [+0.07, +0.37] | −0.71 [−0.86, −0.56] | 61.0% |

Gains are in percentage points, paired against pure B on the same games. "Opening claim true" is P1's win rate against a P2 that always calls the opening; it is computed exactly and matches the evaluator. J has only been used as a fixed opponent, so it has no depth-one score. The bullets below describe M07; M08 is discussed in [its own section](#m08-the-final-longer-solve-22-october-claude), and M09 and M10 in [theirs](#m09-and-m10-longer-solves-again-26-october-claude).

- **The depth-one score has levelled off.** M02 → M03 gained 1.39 points; each later step gained 0.04–0.27. M04 → M07 together gained 0.13 points, about one interval width. Each score uses its own responder and is unpaired.
- **Against fixed opponents M07 is no better than B.**
  - Against fixed B the gain is +0.10 points, and its interval has included zero since M04.
  - Against J it has worsened at every iteration but one, reaching −0.82 points.
- **The policy is converging, but slowly at the first response.** The total variation from the previous iteration fell from 25–31% (M01 → M03) to 2.2% for the opening and 4.8% for the first response (M06 → M07). The response step has stopped shrinking near 5%. That may be the noise floor of a 2,000-update solve, or continued drift.

### Opening: high-card openings are gone

![Opening claim distributions for B, J, P22, M02, M07, M08, M10 and mu02](cfr69_nested_m08_opening_comparison.png)

| Opening | B | J | P22 | M02 | M07 | M08 | M10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| High card | 48.4% | 33.1% | 41.1% | 42.5% | 2.5% | 0.9% | **0.5%** |
| Pair | 50.8% | 57.7% | 52.9% | 55.3% | 89.8% | 91.8% | **92.2%** |
| — of which 33 / 44 / 55 / 66 | 43.1% | 49.5% | 50.5% | 50.6% | 87.7% | 90.8% | **91.5%** |
| — of which 11 / 22 | 8.1% | 8.1% | 2.4% | 4.7% | 2.0% | 0.9% | 0.6% |
| Two pair | 0.6% | 5.7% | 2.7% | 1.4% | 4.9% | 4.2% | 4.0% |
| Trips | 0.2% | 2.6% | 3.2% | 0.8% | 2.8% | 3.1% | 3.2% |
| Full house or quads | <0.1% | 0.9% | 0.2% | 0.1% | 0.1% | 0.1% | 0.1% |
| Opening claim true | 72.6% | 68.3% | 69.6% | 70.9% | 61.3% | 61.0% | **61.0%** |
| Hand information (bits) | 0.54 | 0.86 | 0.70 | 0.64 | 1.03 | 1.05 | **1.06** |

- **Hands that used to open high now open a pair.** Hands with no pair opened high 42.7% of the time under M02 and 2.6% under M07. About 30% of pair openings name a rank P1 doesn't hold, under every policy, so the extra bluffs come from opening pairs more often, not from a new bluffing style. [What P1 holds when it claims](#what-p1-holds-when-it-claims-23-october-claude) breaks this down by hand.
- **The opening now says more about P1's hand** (1.03 bits against 0.64): strong hands open what they hold, and which pair P1 names follows the ranks it holds.
- **Most of the move happened at M03, then continued in smaller steps** (high card: 42.5% → 14.6% → 6.5% → 4.0% → 3.0% → 2.5%).
  - A plausible reason: a pair opening leaves P2 less room. P2's cheapest raise is to a higher pair or two pair rather than to the next high card.
  - The menu adds responders that punish P1's later play, so P1 gains by ending its own ranges early. That's an interpretation, not something the solve reports.
- **M07 is far from P22** (deal-weighted opening total variation 45%; 45% from J and 54% from B), so the M02 observation that the nested opening was moving towards P22's shape no longer holds.
  - P22 was solved against its own menu of 22 responders and still opens high 41% of the time.
  - The two methods now disagree about the opening. Neither number is a certificate, so this is worth testing head-to-head: M07's opening with P22's own first response, versus P22.

### First response: the same roots, played much the same way

![Reach-weighted first-response changes from M02 to M07](cfr69_nested_m07_response_changes.png)

With each policy's own opening, the first-response statistics move a lot:
- P(raise true): 0.566 → 0.482;
- call rate: 34.9% → 54.8%;
- mean raise jump: 8.2 → 14.2 claims;
- hand information: 1.30 → 1.01 bits.

With its own opening, J's raises are true 0.508 of the time, it calls 39.2%, jumps 8.7 claims and carries 0.99 bits.

Most of the M02 → M07 change comes from the different opening. When all four responses are weighted by **M07's** opening:

| First response, M07's roots | B | J | M02 | M07 |
| --- | ---: | ---: | ---: | ---: |
| Call rate | 54.0% | 54.1% | 55.0% | 54.8% |
| P(true) of P1's raise | 0.489 | **0.459** | 0.490 | 0.482 |
| Hand information (bits) | 0.99 | **0.81** | 1.05 | 1.01 |
| Mean raise jump (claims) | 12.3 | 11.6 | 13.6 | 14.2 |

- **At pair-versus-pair roots, all four policies call about 54–55% of the time. B, M02 and M07 bluff at about the same rate; J bluffs more.** The roots themselves are what changed: P1 now meets 44 → 55, 55 → 66 and 33 → 66 far more often. Those leave only raises to two pair or above, and B calls them more.
- **The response change is reshuffling between raises, mainly into a few larger jumps.**
  - Total variation from M02 to M07 is 18.7% claim by claim but 14.2% by family and call.
  - In the heatmap, the strongest blue cells at the pair roots are single two-pair or trips raises. At two-pair roots such as 66 → 6622 and 55 → 5511, they are single full-house raises such as 66622.
  - Calls fall at those two-pair roots, and rise at the pair-versus-pair roots.
  - The mean jump grows by about 0.6 claims at fixed roots.

### What this means

- **Most of M07's depth-one gain over M02 comes from the opening, not the response.** At fixed roots the response is close to B's in call rate, bluff rate and information. The opening moved 44% in total variation and gave up 10 points of truth for preemptive pair claims.
- **The false openings have already been tested.** The fresh responder ([`fresh_responder_score`](../../../scripts/run_cfr69_guarded_first_response.py)) replans at every P2 decision. That includes the first reply to each opening, using the exact posterior from M07's opening. So calling the 39% of openings that are false is among the deviations it tried, and M07 still scores 48.7% against it.
- **The robustness trade has widened** *(M08 partly reverses this; see below)*. Each iteration hardens P1 against the newest responder. Against the fixed policies, which P1 isn't solved to exploit, this gives back a little: no gain against B, −0.8 points against J.
- **Before treating M07 or M08 as the result**, two checks:
  1. **An attacker that plans more than one step.** The depth-one responder assumes B for the rest of the game after each deviation. A stronger attacker might still punish the new openings: a two-step lookahead, or P2's own nested average strategy in crossplay.
  2. **A paired comparison of M07's opening against P22's**, as above.

## M08: the final, longer solve (22 October; Claude)

M08 added R7, the fresh responder to M07, giving the menu B, J, Call and R1–R7. Unlike M03–M07, its CFR+ solve ran **4,000 updates with 2–5 microbatches per update**: 458.8M sampled deals per player, against 131.1M for M07. The trajectory figure above now includes M08. The same script computes the numbers, adding M08's 2,000-update snapshot so that the longer solve can be separated from the new responder. The M07-versus-M08 heatmap comes from the plot script with `--names M07,M08 --tag m08` ([numbers](../../figures/cfr69_nested_m08_policy_comparison.json)). Both M08 snapshots were copied from the 5090, with matching SHA-256 hashes.

M08 was the best policy of the series on all three measures in the [scores table](#scores), by about 0.15 points on each over M07. Each margin is about one interval width, and the depth-one comparison is unpaired. The later M09 and M10 match it but do not improve on it.

### The gain comes from the longer solve, not from R7

![Score of every saved snapshot within each solve, M01 to M10](cfr69_nested_meta_sweep.png)

- **Every solve starts again.** Each solve's 200-update snapshot scores 47.6–47.9%, below the previous iteration's final score. The saved policy doesn't carry over from the previous iteration.
- **At equal updates, M04–M08 score the same.** Below are the averages of the 8-replicate snapshot scores at 1,200–1,800 updates (each average about ±0.2 points):

  | M03 | M04 | M05 | M06 | M07 | M08 | M09 | M10 |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 48.44% | 48.49% | 48.52% | 48.48% | 48.59% | 48.54% | 48.68% | 48.58% |

  M08's 2,000-update snapshot scores 48.69%, the same as M07's final 48.72%.
- **The extra updates are what helped.** M08's snapshots from 2,200 to 3,800 average 48.78%, and its final scores 48.87%.
  - Since M04, a new responder in the menu has added at most about 0.1 point.
  - Most of each late iteration's apparent gain is the same solve having run to the same length again.
- **The policy's step from one iteration to the next is mostly the solve still moving.**

  | Comparison | Opening TV | First-response TV |
  | --- | ---: | ---: |
  | M07 → M08 at 2,000 updates (new responder, same length) | 2.9% | 5.3% |
  | M08 at 2,000 → M08 at 4,000 (same menu, longer solve) | 3.8% | 4.9% |
  | M07 → M08 final | 5.2% | 6.6% |

  - The second half of M08's own solve moved the policy as much as adding R7 did.
  - The roughly 5% first-response step seen from M05 to M07 is therefore what a 2,000-update solve still has left to move. It is not new weaknesses being found.
  - The movement keeps going in the same direction. High-card openings went from 2.5% (M07) to 1.8% (M08 at 2,000 updates) to 0.9% (M08 final).

### What changed in the policy

- **The opening continues M03–M07's trend, in small steps** (see the [opening table](#opening-high-card-openings-are-gone)): high card 2.5% → 0.9%, pairs 89.8% → 91.8%, two pair 4.9% → 4.2%, trips 2.8% → 3.1%.
- **The first response is nearly unchanged at the same roots.** Weighted by M07's opening, M08 calls 54.5% (M07: 54.8%), its raises are true 0.482 of the time (0.482), and the mean jump is 14.2 claims (14.2). Its hand information rises slightly, to 1.07 bits from 1.01.

![Reach-weighted first-response changes from M07 to M08](cfr69_nested_m08_response_changes.png)

- Every change between M07 and M08 is under about one percentage point per action.
- At the pair roots (44 → 66, 44 → 55, 33 → 55), probability moves among neighbouring two-pair raises.
- At two-pair roots such as 66 → 6655 and 66 → 6644, it moves onto the top full house, 66655.

### What this means

- **The fixed-opponent losses were partly an unfinished solve.** M08 regained 0.14 points against B and 0.15 against J while also improving the depth-one score. So the M04–M07 drift against J, which the M07 section above calls a widening robustness trade, was at least partly because 2,000-update solves had not finished. I'd weaken that conclusion accordingly. M08 still loses 0.67 points to J relative to pure B.
- **The menu has stopped being the bottleneck; solve length is.** If the series continues, the cheaper improvement is a longer or larger solve, started from the previous solve's state. Another R column costs about an hour and has added at most about 0.1 point since M04. Starting again means each solve spends its first ~1,500 updates getting back to the previous level.
- **M08 is the policy to carry forward.** The two checks above still apply to it: an attacker that plans more than one step, and a paired comparison of its opening against P22's. Its opening is now almost entirely pair claims, and only the depth-one responder has tested that. *(M09 and M10 followed with still longer solves and changed almost nothing; [see below](#m09-and-m10-longer-solves-again-26-october-claude). Later runs use M10 as the M-series P1.)*

## M09 and M10: longer solves again (26 October; Claude)

M09 added R8, the fresh responder to M08, and M10 added R9, the fresh responder to M09. Their menus are B, J, Call and R1–R8, and B, J, Call and R1–R9. Both kept M08's longer schedule, with 2–5 microbatches per update:

- **M09:** 5,000 CFR+ updates, 622.6M sampled deals per player, 35 minutes.
- **M10:** 6,000 CFR+ updates, 786.4M sampled deals per player, 71 minutes.

Like every earlier solve, both started again from scratch, not from the previous solve's state. The trajectory, sweep, opening and claim-support figures above now run to M10, using the same scripts. M09's and M10's final snapshots, their evaluation metrics and the full snapshot sweep were copied from the 5090. The sweep's 90 earlier points are identical to the copy used before.

### Neither the extra responders nor the extra updates helped

| | M08 | M09 | M10 |
| --- | ---: | ---: | ---: |
| CFR+ updates | 4,000 | 5,000 | 6,000 |
| vs own fresh depth-one responder | 48.87% [48.73, 49.01] | 48.87% [48.74, 49.01] | 48.82% [48.69, 48.96] |
| Gain over pure B vs fixed B | +0.24 [+0.08, +0.39] | +0.24 [+0.09, +0.39] | +0.22 [+0.07, +0.37] |
| Gain over pure B vs fixed J | −0.67 [−0.82, −0.52] | −0.71 [−0.86, −0.56] | −0.71 [−0.86, −0.56] |

- **Both solves restarted as usual.** Their 200-update snapshots score 47.9% (M09) and 47.8% (M10), like every solve since M03.
- **Every long solve levels off at about 48.85%.** M09's snapshots from 3,400 to 4,800 updates average 48.86%, and M10's from 4,000 to 5,800 average 48.84%. M08's final 48.87% is already at that level. The [sweep figure](#the-gain-comes-from-the-longer-solve-not-from-r7) shows all three lines overlapping after about 3,500 updates.
- **So the M08 conclusion has a limit.** Solve length was the bottleneck up to about 4,000 updates. Beyond that, the depth-one score of this approach is flat. The scores use separate responders and are unpaired; differences of 0.05 points are well inside the intervals.

### The policy barely moves now

| Comparison | Opening TV | First-response TV |
| --- | ---: | ---: |
| M07 → M08 | 5.2% | 6.6% |
| M08 → M09 | 1.8% | 3.5% |
| M09 → M10 | 1.4% | 3.0% |
| M08 → M10 | 2.2% | 3.6% |

- **The steps are now below the roughly 5% that the 2,000-update solves left.** The first-response distance is measured at the later policy's own roots, as in the trajectory figure.
- **The opening keeps moving the same way, in tiny steps.** From M08 to M09 to M10, high card goes 0.9% → 0.6% → 0.5%, pairs 91.8% → 92.0% → 92.2%, two pair 4.2% → 4.1% → 4.0%, and trips 3.1% → 3.2% → 3.2%. The opening is true 61.0% of the time throughout, and its hand information rises from 1.05 to 1.06 bits.
- **The first response is unchanged at fixed roots.** Weighted by M07's opening, M10 calls 54.4% (M08: 54.5%), its raises are true 0.481 of the time (0.482), and its mean jump is 14.2 claims (14.2). Its hand information is 1.09 bits (1.07).
- **In every comparison table in the following sections, M10 is within about a point of M08.**

### What this means

- **The M series has converged as far as these measures can see.** M10 is M08 with slightly fewer high-card openings.
- **Against fixed opponents it keeps M08's profile:** +0.22 points against B and −0.71 against J, relative to pure B.
- **More of the same is unlikely to move the depth-one score.** That means more responders in the menu, or longer solves that start again. The two open checks from the M08 section still apply: an attacker that plans more than one step, and a paired comparison of the opening against P22's.
- **M10 is the M-series P1 used downstream:** in the Q and R evaluations and as the fixed P1 in the later neural-suffix and hybrid runs.

## mu02: the M recipe with the hybrid suffix (26 October; Claude)

The [mu series](2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md) reruns the M recipe with one change: after its first two decisions P1 plays S1, the frozen hybrid average policy at update 13,500, instead of B.

- **What is solved:** the tabular opening and first response, by nested CFR+ against a P2 menu of B, J, the full hybrid P2 (S2), CALL and D1(S1), plus one fresh depth-one responder per round. Each round restarts from scratch and runs 2,000 updates.
- **mu02** is the second round; its menu adds D1(mu01).
- **Data:** mu01–mu03 and S1's own opening and first-response tables were copied read-only from the mu VM's `cfr69_mu_meta_20261026` to `artifacts/cfr69_mu_meta_20261026/`. mu03 finished during this analysis; its optimized-first-reply score was still being built.

The opening, claim-support, call and first-response figures in this note now include mu02 (orange), from the same scripts. S1, mu01 and mu03 appear only in the tables below, to keep the figures at eight policies. The per-hand numbers below are exact over the deal distribution, like the rest of this note.

### Scores

P1 win rates.

| P1 | Own fresh depth-one P2 | Own optimized first reply, then depth-one | Fixed B | Fixed J | Full S2 | Opening claim true |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 (complete hybrid P1) | 48.60% [48.28, 48.92] | 46.86% [46.55, 47.17] | 50.06% [49.78, 50.34] | 53.04% [52.77, 53.32] | 49.86% [49.58, 50.14] | — |
| mu01 | 48.13% [47.79, 48.46] | 46.69% [46.37, 47.01] | 50.59% [50.31, 50.88] | 53.52% [53.25, 53.80] | 50.14% [49.85, 50.42] | — |
| **mu02** | **48.90%** [48.56, 49.23] | **48.56%** [48.22, 48.89] | 50.29% [50.00, 50.57] | 52.95% [52.67, 53.22] | 49.87% [49.59, 50.16] | 63.9% |
| mu03 | 49.00% [48.67, 49.34] | pending | 50.19% [49.90, 50.47] | 52.87% [52.60, 53.14] | 49.84% [49.56, 50.13] | — |
| M10 | 48.82% [48.69, 48.96] | — (M09: 48.70% [48.58, 48.82]) | 50.09% | 52.71% | — | 61.0% |

- **Sample sizes.** Every mu and S1 score uses 65,536 games. M10's fixed-opponent scores use 262,144 games, and its fresh-responder score 64 × 8,192. No two rows are paired.
- **Each P1 keeps its own later play.** The mu policies and S1 continue with S1; M10 continues with B. Each depth-one responder is built against its own P1, suffix included.
- **The optimized first reply** holds P1's tables fixed, chooses P2's first reply to maximize its value against that P1, then plays the frozen depth-one responder. This is the construction of the [M09 audit](2026-10-24_02-52-30_69_claim_m09_optimized_early_r9_attack.md), so the M09 number is the comparable one; M10 has none. R06's 47.80% is not comparable, because its attacker optimizes two P1 decisions.

What the scores show:

- **mu02 is the first mu policy that the optimized first reply barely exploits.** It costs mu02 0.3 points over plain depth-one, against 1.7 points for S1 and 1.4 for mu01. These gaps compare unpaired runs; M09's paired gap was 0.25 points.
- **On every score mu02 matches M10.** That holds against the fresh responder (48.90% against 48.82%), the optimized first reply (48.56% against M09's 48.70%), fixed B (50.29% against 50.09%) and fixed J (52.95% against 52.71%). All the differences are inside the intervals of unpaired runs. So far the hybrid suffix hasn't produced a measurable gain over the B-suffix M series.

### Openings: high card is fading round by round

| P1 | High card | Of which 6h | Pair | Two pair | Trips | Opening hand information | Opening distance from mu02 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 48.4% | 19.0% | 50.8% | 0.6% | 0.2% | 0.54 bits | 43.2% |
| S1 | 58.3% | 17.5% | 41.3% | 0.2% | 0.2% | 0.40 bits | 51.6% |
| mu01 | 18.4% | 11.0% | 80.0% | 0.4% | 1.1% | 0.84 bits | 12.0% |
| **mu02** | **9.9%** | **6.3%** | **86.6%** | **1.5%** | **2.0%** | **0.90 bits** | — |
| mu03 | 6.1% | 3.9% | 89.1% | 2.5% | 2.2% | 0.95 bits | 5.9% |
| M10 | 0.5% | 0.2% | 92.2% | 4.0% | 3.2% | 1.06 bits | 18.5% |

"Opening distance" is the deal-weighted total-variation distance between the two openings.

- **mu02 still opens high card, but less each round.** The share goes 58% (S1), 18% (mu01), 10% (mu02), 6% (mu03), roughly halving each round. The M series fell at about the same pace from M03 on: 14.6%, 6.5%, 4.0%.
- **Two-thirds of it is 6h,** the highest high card. 1h to 5h are each under 1%. B and S1 also favour 6h, the rung just below 11.
- **Almost every hand opens high at the same rate.**
  - By hand class: no pair 10.4%, one pair 9.5%, two pair 15.8%, trips 3.4%.
  - Across hands, the middle 80% of deal mass opens high 6–13% of the time.
  - The exceptions are low two pairs: 1122 opens high 29% of the time, and two pairs made only of 1s to 4s 21–29%. Hands above 13% are 6% of deals.
  - Holding a 6 makes no difference: no-pair hands open high 10.6% of the time with a 6 and 10.1% without.
  - So the high-card opening is a hand-independent mix laid over an M10-like opening. It is not a value claim. Its pattern across hands correlates 0.83 with mu01's and 0.64 with S1's.
- **The rest of the opening is M10's, slightly blurred.** For one-pair hands (shares of that hand's openings):

| Pair held | S1: high / own pair / other pair | mu02 | M10 |
| --- | --- | --- | --- |
| 11 | 58 / 13 / 28 | 11 / 4 / 77 | 1 / 0 / 86 |
| 22 | 60 / 15 / 24 | 12 / 15 / 68 | 1 / 2 / 85 |
| 33 | 62 / 25 / 13 | 11 / 68 / 19 | 1 / 66 / 28 |
| 44 | 58 / 34 / 7 | 9 / 83 / 7 | 0 / 96 / 2 |
| 55 | 56 / 38 / 7 | 8 / 88 / 5 | 0 / 98 / 2 |
| 66 | 51 / 43 / 5 | 6 / 92 / 2 | 0 / 99 / 0 |

- **Low pairs bluff a higher pair; 33 and up claim their own,** as in M10. Higher pairs open high less often.
- **Strong hands claim their own hand less than in M10.** Two-pair hands open two pair 8% of the time (M10 23%), and trips hands open trips 19% (M10 31%); most of the rest is a pair.
- **Openings are true about as often as M10's within each family:** high card 83% and pair 62% ([claim-support figure](#what-p1-holds-when-it-claims-23-october-claude)). Overall mu02's opening is true 63.9% of the time against M10's 61.0%, because high-card claims are usually true.

### First response: between M10 and S1, and still moving

- **Its distance from the others,** weighted by mu02's own roots with B as P2, is 19% from M10, 17.5% from S1, 15% from mu01 and 8.5% from mu03.
- **At M08's roots (the call and first-response figures), mu02 plays much like M10.**
  - Overall: calls 55.1% (M10 55.5%), raises true 48.3% (47.7%).
  - After P2 raises to a pair, it calls 47.5% of the time (M10 49.4%, B 45.9%). Its calls win as often as M10's at every claim family.
- **After its own high-card openings it responds almost exactly like S1.**
  - These roots are 10% of mu02's first-response reach. It calls 20% of the time and raises mostly to a pair (46% of responses) or two pair (29%).
  - At the same roots M10 calls 21%, raises to two pair 24% and to trips 6%. M10 rarely reaches these roots (0.5% of its openings), so its rows there carry little weight in its training.

### What this means

- **mu02 does open high card, but it looks like a habit being trained out, not a new idea.** The high-card share halves each round, is spread almost evenly over hands, and sits mostly on 6h. That is the B and S1 pattern shrinking.
- **Its menu, not its starting point, drives the decline.** Every round restarts from scratch. The S1 fallback only fills unvisited rows, and opening rows are always visited.
  - In the M series, high-card openings also survived until the menu held responders that punished them: 42.5% at M02, 14.6% at M03, 0.5% by M10. mu01's menu already contained D1(S1), which may be why it starts at 18% rather than near 43%.
  - This analysis doesn't prove that mechanism.
- **The S1 suffix hasn't changed where the opening is heading.** mu03 continues towards M10's opening, and mu02's scores match M10's.
- **Next checks:**
  - mu03's optimized-first-reply score;
  - whether later rounds reach M10's 0.5% high card;
  - a paired comparison of mu02 or mu03 against M10, to resolve differences of 0.1–0.2 points.

## J alongside B and the M series (23 October; Claude)

J, the June production policy, appears in every behaviour table above. Its numbers come from the same two scripts ([behaviour](../../../scripts/analyze_cfr69_nested_m02_behaviour.py), [trajectory](../../../scripts/analyze_cfr69_nested_meta_trajectory.py)), computed exactly over ordered deals, with J playing P1 and P2's first reply B.

| P1 policy | Opening true | Opening high card | Opening bits | Raise true, M07's roots | Call rate, M07's roots | Response bits, M07's roots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 72.6% | 48.4% | 0.54 | 0.489 | 54.0% | 0.99 |
| **J** | **68.3%** | **33.1%** | **0.86** | **0.459** | **54.1%** | **0.81** |
| M02 | 70.9% | 42.5% | 0.64 | 0.490 | 55.0% | 1.05 |
| M07 | 61.3% | 2.5% | 1.03 | 0.482 | 54.8% | 1.01 |
| M08 | 61.0% | 0.9% | 1.05 | 0.482 | 54.5% | 1.07 |
| M10 | 61.0% | 0.5% | 1.06 | 0.481 | 54.4% | 1.09 |

- **J's opening is between B's and the M series'.** It opens high a third of the time, against 48% for B and under 3% for M07, M08 and M10. It is the policy most willing to open above a pair: 9.2% two pair or better, against 0.8% for B and 7.7% for M07.
- **J is the boldest bluffer in the first response.** At the same roots, it calls as often as the others but its raises are true less often (0.459, against 0.48–0.49), with smaller jumps. Its raises also carry the least information about its hand (0.81 bits, against 0.99–1.09).
- **J's first response is also the furthest from M07's:** 33% total variation, against 24% for B.
- **These describe J as P1.** The scores against J above measure our P1 against J's P2 strategy, which this note doesn't break down. A P2 that bluffs its replies as freely as J bluffs its raises would explain why the M series, tuned to call B's replies, loses more against J than against B. That needs J's P2 first reply measured the same way.

## What P1 holds when it claims (23 October; Claude)

[`analyze_cfr69_claim_support.py`](../../../scripts/analyze_cfr69_claim_support.py) splits every opening and every first-response raise and call by how much of the claim P1's own hand holds ([numbers](../../figures/cfr69_nested_claim_support.json)). It is exact over ordered deals. P2's first reply is B, and the first-response roots are weighted by M08's opening. M10's opening differs from M08's by only 2.2% total variation, so this weighting is kept. It also draws the opening figure above. M10 is added to every table and figure here where M08 appears. It is within about a point of M08 throughout, so the bullets about M08 apply to M10 too. The claim-truth rule it uses was checked against the evaluator's truth table.

- **For high card, pair, trips and quads,** "held" counts P1's cards of the claimed rank. A pair claim with three held means P1 holds trips and is underclaiming.
- **For two pair and full house,** it counts P1's cards towards the claim: at most two per pair, and three for the full house's trips. A two-pair claim with four held is made by P1's hand alone. A full house never can be, since a hand has four cards.

![Cards P1 holds towards its opening claims and first-response raises, by claim family](cfr69_nested_claim_support.png)

### Openings: the same bluffs, made by different hands

| Opening | Policy | Share of openings | Held 0 | 1 | 2 | 3 | 4 | True |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair | B | 50.8% | 29.9% | 24.4% | 41.4% | 4.2% | 0.1% | 63.0% |
| | J | 57.7% | 32.6% | 23.4% | 41.8% | 2.2% | 0.0% | 61.1% |
| | M02 | 55.3% | 29.2% | 26.5% | 39.2% | 5.1% | 0.0% | 62.5% |
| | M08 | 91.8% | 30.3% | 26.8% | 39.5% | 3.4% | 0.0% | 61.4% |
| | M10 | 92.2% | 30.0% | 27.1% | 39.6% | 3.3% | 0.0% | 61.5% |
| Two pair | B | 0.6% | 9.1% | 15.0% | 16.8% | 27.8% | 31.4% | 49.6% |
| | J | 5.7% | 6.9% | 10.7% | 10.0% | 26.3% | 46.1% | 62.0% |
| | M02 | 1.4% | 16.3% | 7.8% | 9.1% | 42.0% | 24.9% | 48.7% |
| | M08 | 4.2% | 16.7% | 6.7% | 9.7% | 38.4% | 28.5% | 50.5% |
| | M10 | 4.0% | 16.5% | 6.8% | 9.9% | 38.4% | 28.4% | 50.5% |
| Trips | B | 0.2% | 10.5% | 16.1% | 30.1% | 40.5% | 2.8% | 55.9% |
| | J | 2.7% | 5.6% | 7.7% | 5.5% | 79.1% | 2.1% | 84.0% |
| | M02 | 0.8% | 9.0% | 18.5% | 30.0% | 42.5% | 0.0% | 55.3% |
| | M08 | 3.1% | 8.7% | 18.1% | 30.2% | 42.9% | 0.1% | 55.8% |
| | M10 | 3.2% | 8.6% | 18.7% | 30.0% | 42.6% | 0.1% | 55.5% |
| High card | B | 48.4% | 45.0% | 43.1% | 11.1% | 0.8% | 0.0% | 83.1% |
| | M08 | 0.9% | 45.1% | 44.9% | 9.5% | 0.5% | 0.0% | 83.1% |
| | M10 | 0.5% | 45.0% | 45.3% | 9.1% | 0.5% | 0.1% | 83.1% |

Truth follows mechanically from what P1 holds, almost identically for every policy:
- a pair claim is true 16% of the time with none held and 51% with one held;
- trips is true 1%, 9% and 37% with none, one and two held;
- two pair is true about 1%, 5%, 20% and 51% with zero to three cards towards it.

The policies differ in which hands make each claim, not in how much those claims are worth. So the table below splits openings by P1's own hand. Each cell gives the share of openings that P1's hand makes on its own, then how often the opening is true.

| P1's hand (share of deals) | B | J | M02 | M08 | M10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No pair (36.1%) | 32% / 60% | 22% / 51% | 29% / 59% | **1% / 37%** | **0% / 37%** |
| One pair (54.2%) | 61% / 79% | 59% / 76% | 59% / 77% | 61% / 71% | 60% / 70% |
| Two pair (5.1%) | 51% / 78% | 83% / 91% | 48% / 78% | **97% / 98%** | **97% / 98%** |
| Trips (4.5%) | 66% / 85% | 82% / 91% | 79% / 90% | **98% / 99%** | **99% / 99%** |

- **M08 splits its opening by hand strength.**
  - Its no-pair hands open a pair 94% of the time. That pair is a rank they hold one of 62% of the time, and a rank they don't hold 38% of the time. The opening is true only 37% of the time, against 60% under B.
  - Its two-pair and trips hands open something they already hold 97–98% of the time:
    - two-pair hands open one of their pairs (76%) or their two pair (24%);
    - trips hands open a pair of their rank (70%) or their trips (30%).
  - No-pair hands make up a similar share of pair openings under B and M08 (36% and 37%), so the overall share naming an unheld rank stays near 30%.
- **B underclaims with strong hands.** Its two-pair hands open high card 64% of the time, and its trips hands 46%. That is why B's opening carries only 0.54 bits against M08's 1.05: B's strong and weak hands open alike.
- **J opens strong hands honestly, and higher.** Its two-pair hands open two pair 53% of the time, and its trips hands open trips 47%. Its trips openings are made 81% of the time and true 84%, against 43% and 56% for M08.
- **One-pair hands play similarly under every policy** (59–61% of openings made by their own hand). Under M08, 29% of their pair openings name a different, unheld rank, against 22% under B.

### First-response raises: P1 relies on P2's cards

At M08's roots, P1 raises 44% of the time. Two pair, trips and full house make up 97% of those raises.

| Raise family | Policy | Share of raises | Made by P1's hand | Held 2 | Held 3 | True |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Two pair | B | 48.7% | 10.3% | 30.3% | 40.5% | 49.2% |
| | J | 56.7% | 8.7% | 26.2% | 46.3% | 47.9% |
| | M08 | 49.5% | 10.1% | 34.4% | 32.0% | 46.1% |
| | M10 | 49.7% | 10.1% | 34.4% | 32.0% | 46.0% |
| Trips | B | 29.9% | 22.4% | 34.8% | 22.4% | 51.8% |
| | J | 26.9% | 24.4% | 33.3% | 24.4% | 52.2% |
| | M08 | 23.8% | 26.3% | 36.7% | 26.3% | 53.3% |
| | M10 | 23.7% | 26.4% | 36.6% | 26.4% | 53.4% |
| Full house | B | 15.7% | — | 49.3% | 34.8% | 43.6% |
| | J | 11.4% | — | 42.0% | 17.7% | **21.0%** |
| | M08 | 23.3% | — | 56.7% | 34.4% | 45.1% |
| | M10 | 23.3% | — | 57.1% | 34.2% | 45.2% |

- **First-response raises are mostly semi-bluffs.** P1's hand makes only about 10% of two-pair raises and a quarter of trips raises. The typical raise holds two or three of the cards it needs and counts on P2 for the rest. At these roots P2 has just claimed a pair or two pair, so P2 often holds some of them.
- **M08 has shifted from trips towards full houses** (23% of raises against 16% for B; trips 24% against 30%). Its full-house raises hold as much as B's and are true about as often. M07 and M10 are within a point of M08 throughout ([numbers](../../figures/cfr69_nested_claim_support.json)).
- **J's extra bluffing is in its full houses.** They hold fewer cards towards the claim and are true 21% of the time, against 44–45% for B and M08. That accounts for most of J's lower raise truth in the tables above.

### First-response calls: how much of P2's claim P1 holds

When P1 calls, the question is reversed: how many cards of **P2's** claim does P1 hold? For a pair or trips claim this counts P1's cards of that rank. For two pair and full house it counts P1's cards towards the claim, as above.

![First-response calls by P2's claim: cards of the claim P1 holds, and call rate by cards held](cfr69_nested_call_support.png)

| P2's claim (share of roots) | Policy | Calls | Calls that win | Calls holding part of P2's claim | Call rate holding 0 / 1 / 2 / 3 |
| --- | --- | ---: | ---: | ---: | --- |
| Pair (44.5%) | B | 45.9% | 43.9% | 22.4% | 64 / 24 / 0 / — |
| | J | 40.9% | 43.4% | 26.3% | 54 / 25 / 5 / — |
| | M08 | 49.6% | 43.3% | 27.9% | 64 / **32** / 0 / — |
| | M10 | 49.4% | 43.3% | 27.9% | 64 / **32** / 0 / — |
| | *P2's claim false* | | | | *46 / 35 / 0 / —* |
| Two pair (44.5%) | B | 61.4% | 56.3% | 75.2% | 88 / 81 / 43 / 11 |
| | J | 63.2% | 54.4% | 75.4% | 89 / 77 / 50 / 13 |
| | M08 | 60.0% | 57.4% | 74.4% | 88 / 80 / 39 / 15 |
| | M10 | 59.9% | 57.4% | 74.4% | 88 / 80 / 39 / 15 |
| | *P2's claim false* | | | | *77 / 55 / 34 / 26* |
| Trips (9.2%) | B | 65.4% | 36.3% | 30.3% | 69 / 60 / 56 / — |
| | J | **80.5%** | 35.0% | 34.8% | 79 / 88 / 65 / — |
| | M08 | 63.0% | 35.8% | 30.7% | 66 / 61 / 41 / — |
| | M10 | 62.7% | 35.8% | 30.7% | 65 / 61 / 41 / — |
| | *P2's claim false* | | | | *35 / 35 / 34 / —* |
| Full house (1.4%) | B | 82.7% | 67.7% | 90.3% | 100 / 100 / 99 / 59 |
| | J | **96.8%** | 59.7% | 91.8% | 99 / 99 / 98 / 94 |
| | M08 | 69.9% | **75.4%** | 88.8% | 97 / 93 / 90 / 35 |
| | M10 | 69.6% | **75.7%** | 88.8% | 97 / 93 / 90 / 35 |
| | *P2's claim false* | | | | *100 / 96 / 69 / 20* |

The *P2's claim false* rows give how often P2's claim is false for each number of cards P1 holds. "—" means P1 almost never holds that many. M07 and M10 are within a point of M08 and M02 within about seven ([numbers](../../figures/cfr69_nested_claim_support.json)).

- **P1 often calls while holding part of P2's claim.**
  - Against two pair, three quarters of every policy's calls hold one or two of the cards P2 needs.
  - The call rate falls steeply as P1 holds more, roughly following how often the claim is false: 88% with none held, 80% with one, 39% with two and 15% with three (M08).
  - At one card held, P1 calls 80% of the time although the claim is false only 55% of the time. Presumably raising is worse: over two pair, P1 must claim a higher two pair or more.
- **Pair over pair is the weak spot.** When P2 raises P1's pair to a higher pair, calls win only 43% of the time under every policy. Its calls lose more often than they win.
  - M08 calls these 50% of the time, against 46% for B.
  - All of the difference is in hands holding one card of P2's rank: M08 calls those 32% of the time, B 24%. Those calls win only 34%.
- **Against trips, P1 calls although calls usually lose.** P2's trips claim is false only about 35% of the time, whatever P1 holds, yet every policy calls most of the time. J calls 81%.
- **J over-calls high claims; the M series is selective.**
  - Against a full house, J calls 97% of the time, even holding three or four of the cards. Its calls win 60%.
  - M08 calls only 35% of the time holding three cards and 10% holding four, close to how often the claim is false then (20% and 9%). Its calls win 75%.
  - The full-house roots are rare (1.4%), so this matters little to the score. But it is the clearest case where P1's own cards change the decision.

### What this means

- **M08's opening is a polarised range: strong hands claim what they hold, weak hands bluff a pair.** B mixes its strong hands into high-card openings, so its opening conveys little. M08's shape is easier for P2 to read: a two-pair or trips opening from M08 is almost always backed by P1's hand.
- **The depth-one responder has already tested that readability.** It replans P2's first reply with the exact posterior from M08's opening, and M08 still scores 48.9% against it. An attacker that plans more than one step remains the open check.
- **The first response is mostly about P2's hand.** Calls follow how much of P2's claim P1 holds, and raises rely on cards P2 is likely to hold. Pair over pair, nearly half of all roots under M08's opening, is where P1's calls lose more often than they win.
- **For the first-response raise, P2's cards matter more than P1's.** Most raises hold two or three of the cards they need, so a raise's value depends on what P2's earlier claim implies about P2's hand. This is where a better value model or deeper search would help: it is the posterior over P2's hand, not P1's own holding, that decides the raise.

## How the policies respond to each opening (23 October; Claude)

[`analyze_cfr69_first_response_shape.py`](../../../scripts/analyze_cfr69_first_response_shape.py) groups P1's first response by its own opening and P2's raise, and splits each response into a call or a raise to a claim family ([numbers](../../figures/cfr69_nested_first_response_shape.json)). It is exact over ordered deals. Situations are weighted by M08's opening and B's reply as P2, as in the previous section. The saved snapshots only hold P1's opening and first response. So for the reply to the opening itself, the top row shows B and J playing P2 against M08's openings.

![P2's replies to M08's openings, and P1's first response by opening and P2's raise](cfr69_nested_first_response_shape.png)

### What P1 faces: P2's reply to M08's openings

| M08's opening (share) | P2 | Calls | Raises to pair | Two pair | Trips | Full house | Quads | Mean jump (claims) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair (91.8%) | B | 27.2% | 46% | 45% | 9% | 0% | 0% | 6.7 |
| | J | 24.6% | 39% | 46% | 10% | 4% | 1% | 8.5 |
| Two pair (4.2%) | B | 51.4% | — | 71% | 24% | 5% | 0% | 9.4 |
| | J | 58.9% | — | 58% | 31% | 9% | 1% | 12.0 |
| Trips (3.1%) | B | 69.3% | — | — | 18% | 73% | 9% | 11.0 |
| | J | 69.9% | — | — | 20% | 77% | 4% | 11.5 |

The raise columns are shares of P2's raises. Both P2s raise a pair opening about three quarters of the time, split roughly evenly between a higher pair and two pair. So almost all of P1's first-response situations (86%) are a pair raised to a higher pair or to two pair. J raises a little more often and jumps further.

### P1's first response, by opening and P2's raise

| Opening → P2's raise (share) | Policy | Calls | Raises to pair | Two pair | Trips | Full house | Quads | Mean jump (claims) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair → pair (43.6%) | B | 46.5% | 6% | 74% | 19% | 1% | 0% | 11.2 |
| | J | 41.3% | 4% | 80% | 11% | 4% | 1% | 11.7 |
| | M02 | 47.5% | 5% | 67% | 28% | 1% | 0% | 12.5 |
| | M08 | 50.1% | 2% | 77% | 20% | 1% | 0% | 12.2 |
| | M10 | 50.0% | 2% | 77% | 20% | 1% | 0% | 12.1 |
| Pair → two pair (42.4%) | B | 61.6% | — | 25% | 48% | 27% | 0% | 14.6 |
| | J | 63.8% | — | 29% | 54% | 15% | 2% | 11.7 |
| | M02 | 62.0% | — | 25% | 45% | 30% | 0% | 15.8 |
| | M08 | 59.8% | — | 29% | **34%** | **37%** | 0% | 17.3 |
| | M10 | 59.7% | — | 29% | **34%** | **37%** | 0% | 17.3 |
| Pair → trips (8.2%) | B | 64.9% | — | — | 23% | 68% | 10% | 14.7 |
| | J | **82.8%** | — | — | 22% | 74% | 4% | 14.1 |
| | M02 | 66.0% | — | — | 8% | 90% | 2% | 16.1 |
| | M08 | 62.8% | — | — | 5% | **92%** | 3% | 16.5 |
| | M10 | 62.6% | — | — | 5% | **92%** | 3% | 16.5 |
| Two pair → two pair (2.0%) | B | 57.3% | — | 32% | 46% | 22% | 0% | 11.0 |
| | J | 51.4% | — | 11% | 64% | 23% | 2% | 12.4 |
| | M02 | 67.5% | — | 18% | 12% | 70% | 0% | 19.6 |
| | M08 | 65.5% | — | 11% | 4% | **85%** | 0% | 23.1 |
| | M10 | 65.3% | — | 11% | 4% | **85%** | 0% | 23.2 |
| Trips → full house (1.0%) | B | 76.9% | — | — | — | 52% | 48% | 19.2 |
| | J | **96.3%** | — | — | — | 65% | 35% | 16.3 |
| | M02 | 72.2% | — | — | — | 37% | 63% | 19.9 |
| | M08 | 65.1% | — | — | — | 21% | **79%** | 23.0 |
| | M10 | 64.7% | — | — | — | 20% | **80%** | 23.2 |

The raise columns are shares of P1's raises. M07 is within a point or two of M08 throughout, and M10 within a point.

The most common situations, with the call rate and the single most likely raise (as a share of all responses):

| Opening → P2's raise | Share of situations | B | J | M08 | M10 |
| --- | ---: | --- | --- | --- | --- |
| 55 → 66 | 9.3% | calls 49%; 6655 18% | calls 48%; 6655 17% | calls 54%; 6655 23% | calls 54%; 6655 23% |
| 44 → 55 | 8.7% | calls 45%; 5544 19% | calls 40%; 5544 22% | calls 50%; 5544 21% | calls 50%; 5544 21% |
| 44 → 66 | 8.5% | calls 49%; 6644 19% | calls 40%; 6644 22% | calls 51%; 6644 20% | calls 51%; 6644 20% |
| 33 → 66 | 5.5% | calls 48%; 6633 18% | calls 42%; 6633 19% | calls 49%; 6633 22% | calls 49%; 6633 23% |
| 33 → 55 | 5.4% | calls 46%; 5533 17% | calls 39%; 5533 26% | calls 49%; 5533 23% | calls 49%; 5533 23% |
| 33 → 44 | 5.2% | calls 42%; 4433 15% | calls 39%; 4433 21% | calls 48%; 4433 24% | calls 48%; 4433 24% |
| 66 → 6644 | 3.1% | calls 65%; 444 14% | calls 59%; 666 28% | calls 66%; 66644 21% | calls 66%; 66644 22% |
| 66 → 6655 | 3.0% | calls 68%; 66655 14% | calls 65%; 666 30% | calls 66%; 66655 21% | calls 66%; 66655 20% |
| 66 → 6622 | 2.9% | calls 60%; 222 12% | calls 61%; 666 25% | calls 60%; 66622 20% | calls 60%; 66622 20% |
| 66 → 6633 | 2.8% | calls 62%; 66633 15% | calls 70%; 666 18% | calls 64%; 66633 21% | calls 64%; 66633 21% |
| 55 → 5522 | 2.7% | calls 62%; 55522 11% | calls 59%; 555 20% | calls 59%; 55522 14% | calls 59%; 55522 14% |
| 55 → 5533 | 2.5% | calls 65%; 55533 9% | calls 66%; 555 15% | calls 63%; 55533 16% | calls 63%; 55533 16% |

- **Pair over pair: everyone raises to the two pair that combines both claims.** At 55 → 66 the most likely raise for every policy is 6655, P2's pair plus P1's own. About three quarters of all raises here are two pair. M08 calls a little more (50% against 46% for B) and almost never raises to a higher pair (2% of raises against 6%).
- **Pair raised to two pair: M08 jumps further.** All policies call about 60% of the time. When M08 raises, it more often goes to a full house (37% of raises against 27% for B) and less often to trips (34% against 48%). Its mean jump is 17 claims against 15.
- **M08's favourite raise combines both players' claims.** After 66 → 6644 it claims 66644: trips of the rank it opened, plus the other pair P2 named. It does the same at 66 → 6655, 66 → 6622 and 55 → 5522.
  - B's most likely raise is often trips of P2's other rank instead (444 after 66 → 6644).
  - J's is trips of its own opened rank (666 after every 66 → 66xx root).
- **At the rarer, higher roots M08 goes straight to the top.**
  - After two pair → two pair it raises to a full house 85% of the time (B 22%). After pair → trips it raises to a full house 92% (B 68%). After trips → full house it raises to quads 79% (B 48%).
  - Its jumps there are 16–23 claims, against 11–19 for B.
- **J calls high claims far more often:** 83% against trips and 96% against a full house, against 63–65% for M08. This matches the previous section, where J's calls against full houses win only 60%.
- **The first response hasn't changed much where most play happens.** Pair over pair and pair raised to two pair are 86% of situations. There M08 differs from B by a few points of call rate and some trips raises moved to full houses. The large differences are at the higher roots, mainly pair raised to trips (8% of situations) and two pair over two pair (2%).

## The Q series and R06: how P2's first reply changed (24 October; Claude; R06 added 26 October)

The Q runs train **P2's first reply** to P1's opening. They use nested CFR+ against a growing menu of P1 continuations; P2's later play is B. This section compares the final tables (CFR+ update 2,000) of Q01, Q02 and Q08 with the first replies of B and J.

[`analyze_cfr69_q_first_reply.py`](../../../scripts/analyze_cfr69_q_first_reply.py) does this exactly over ordered deals ([numbers](../../figures/cfr69_q_first_reply.json)). Its inputs and evaluation files were copied read-only from the 5090's `cfr69_p2_nested_meta_20261023` to `artifacts/cfr69_q_policy_compare_20261024/`.

**R06** was added on 26 October. The [R series](2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md) trains P2's first reply and its second decision together, from fresh regrets, against a menu of B, CALL and the earlier rounds' D1 responders; P2's later play is B. R06 (update 2,000) is the R table chosen for suffix training. Its first-reply table and optimized-early attacker were copied read-only from the 5090's `cfr69_r_meta_20261024` to `artifacts/cfr69_r_policy_compare_20261025/`.

- **P1's opening is B's:** 48% high card and 51% pair.
- **"Held"** means P2's cards towards a claim, as in the P1 section above.
- **Check:** B's exported first-reply table matches B's network to within 1e-4.

Only the first reply is compared: J's later play is J's own, the Q tables continue with B, and R06 continues with its own second decision and then B.

![P2's first reply to B's opening by opening family, how often its raises are true or made by its own hand, and its calls after a pair by cards held](cfr69_q_first_reply_shape.png)

### Scores

P2 win rates; higher is better for P2.

| P2 first reply | Against its own fresh depth-one P1 | Against its own optimized-early attacker | P1 = B | P1 = J | P1 = M10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 45.82% [45.72, 45.92] | — | — | — | — |
| Q01 | 48.28% [48.16, 48.39] | 41.79% [41.68, 41.90] | +0.15 [−0.46, 0.77] | +0.40 [−0.28, 1.08] | +0.02 [−0.69, 0.73] |
| Q02 | 47.32% [47.20, 47.43] | 41.22% [41.10, 41.33] | +0.30 [−0.39, 0.98] | +0.54 [−0.17, 1.26] | +0.82 [0.07, 1.57] |
| Q08 | 46.36% [46.03, 46.69] | 45.21% [45.09, 45.33] | **+0.95** [0.15, 1.76] | **+2.61** [1.77, 3.44] | **+1.20** [0.38, 2.02] |
| R06 | **49.16%** [48.52, 49.80] | **47.80%** [47.47, 48.14] | +0.52 [0.19, 0.85] | +1.37 [1.06, 1.68] | +0.58 [0.32, 0.84] |

- **Sample sizes.** The Q tables' two attacker columns use 524,288 games, except Q08's fresh responder, which has only 65,536.
- **The optimized-early attacker** re-optimizes P1's opening and first response against that Q's table using the D1(Q) continuation column, then plays D1(Q) in whole games. B has no attacker of its own; against Q01's, B scores 42.77% [42.46, 43.08] on 65,536 games.
- **The last three columns** are the change in P1's win rate against P2 = Q rather than P2 = B. They use 8,192 matched deals, so positive means the Q table does worse than B.
- **J has no score in the Q pipeline.**
- **R06's row comes from other evaluations.**
  - Its first two columns are the R pipeline's saved scores: 16,384 games against its fresh D1, and 65,536 against its optimized-early attacker. That attacker re-optimizes P1's opening and first response against both of R06's decisions, using the D1(R06) continuation column.
  - Its last three columns come from the [matched Q/R panel](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md): 32,768 matched deals with a different seed. On that panel Q08's changes are +0.99 [0.67, 1.30], +1.55 [1.25, 1.86] and +1.18 [0.91, 1.45]. The two panels agree for B and M10 but not for J, where this table has +2.61.

The trend from Q01 to Q08 runs two ways:

- **Against its own optimized attacker, Q08 is far harder to beat:** 45.2% against about 41.5% for Q01 and Q02.
- **Against everything else it has got worse:**
  - its fresh depth-one score has fallen from 48.3% towards B's 45.8%;
  - it is 1–2.6 points worse than B against the fixed P1 policies B, J and M10, all with intervals that exclude zero.
- **Q01 is the only table that is not significantly worse than B against any fixed P1.**

R06 does better than every Q table on both attacker columns, though from fewer games and a different pipeline:

- **Against its own attackers:** 49.2% against its fresh D1 and 47.8% against its optimized-early attacker, against at best 48.3% and 45.2% for a Q table.
- **Against the fixed P1 policies it is still worse than B, but by about half as much as Q08** on the same panel: 0.5–0.6 points against B and M10 (Q08 1.0–1.2), and 1.4 against J (Q08 1.6).
- **The matched panel also plays each table against the other's attacker** (P2 wins):

| P2 | Against Q08's attacker | Against R06's attacker |
| --- | ---: | ---: |
| B | 44.77% [44.32, 45.22] | 47.56% [47.10, 48.03] |
| Q08 | 44.79% [44.33, 45.26] | 47.10% [46.62, 47.59] |
| R06 | **48.75%** [48.29, 49.21] | **47.92%** [47.44, 48.40] |
| R06 first reply, B second decision | 45.04% [44.57, 45.50] | 47.41% [46.93, 47.89] |

- **B does as well as Q08 against Q08's own attacker.** The matched difference, Q08 minus B, is +0.03 points [−0.47, 0.52]. So Q08's high attacker score shows that its attacker finds less to exploit than Q01's did, not that Q08 is harder to beat than B there.
- **R06 beats Q08's attacker by 4 points, and its second decision does that.** With B's second decision, R06's first reply scores 45.0%, the same as Q08 and B.
- **No table is clearly harder than B for R06's attacker.** R06 is 0.36 points [−0.16, 0.88] above B.

### High-card openings: where the Q tables moved

Each Q's optimized-early attacker opens a high card **94–98%** of the time, and R06's 91%:

| Attacker | Opens high card | Distinct openings |
| --- | ---: | ---: |
| D1(Q01) | 93.8% | 11 |
| D1(Q02) | 97.8% | 12 |
| D1(Q08) | 95.5% | 14 |
| D1(R06) | 90.5% | 13 |

All four open mostly 1h to 4h, so the attack comes through P2's reply to a high card. D1(R06) leans most on 1h (42% of openings) and 2h (22%), and opens a pair more often than the Q attackers (9.5%). P2's reply to a high card is also where the Q tables and R06 changed most. After a high-card opening from B, P2 replies as follows (shares of all replies; calls are under 1% everywhere):

| P2 | Raise to high | To pair | To two pair or higher | Mean jump | Raise true | Raise made by own hand | Distance from B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 23% | 75% | 2% | 4.8 | 68.4% | 49.5% | — |
| J | 17% | 74% | 9% | 6.5 | 66.0% | 47.9% | 21.5% |
| Q01 | 22% | 77% | 1% | 4.8 | 67.0% | 47.6% | 20.2% |
| Q02 | 16% | 81% | 3% | 5.6 | 64.1% | 44.7% | 27.6% |
| **Q08** | **1%** | **87%** | **11%** | **7.6** | **59.6%** | **41.3%** | **37.4%** |
| **R06** | **1%** | **89%** | **10%** | **7.2** | **60.3%** | **41.4%** | **38.6%** |

"Distance from B" is the deal-weighted total-variation distance between that policy's replies and B's.

- **Q08 has almost stopped raising one high card to another.**
  - After 1h to 5h, B's most likely reply is 6h, at 21–30% of replies. Q08's is 66, at about 23%.
  - After 6h, B's commonest opening (19%), Q08's top reply is 55 (24%) where everyone else's is 66.
  - Q01 had hardly moved, and Q02 had moved part of the way.
  - **R06 made the same move on its own.** It raises one high card to another 1.4% of the time, although the R series starts from fresh regrets and a different menu. Its top reply is 66 after every high card, at 26% of replies, including after 6h.
  - R06's jumps above a pair go more to two pair and less to trips than Q08's: 7.0% and 2.7% of replies, against 6.2% and 4.9%.
- **The raises it makes instead are less often backed by its own cards.**
  - Q08's no-pair hands now raise to a high card 1% of the time (B 15%) and to a pair 84% (B 73%).
  - Only 1% of those raises are made by the hand itself (B 10%), and 30% are true (B 37%).
  - Q08's one-pair hands no longer raise to a high card at all (B 12%).
  - R06's hands do the same: its no-pair hands raise to a high card 1% of the time and to a pair 83%, 1% of those raises are made by the hand and 32% are true, and its one-pair hands raise to a high card 1% of the time.
- **Q08's reply to a high card is further from B's than J's is:** 37% against 22%. Its overall distance from B is 0.30, against 0.20 for Q01, 0.24 for Q02 and 0.23 for J. R06's reply to a high card is the furthest from B's (39%), and its overall distance is 0.28.

Against its own attacker's openings, Q08's raises are true 60% of the time. B's are true 71% and Q01's 69%. That holds whichever of the four attackers is used, and R06's raises are true 60–61% against each of them. Fewer true raises after a high card make P2's hand harder to read in exactly the branch the attackers use. That fits Q08's much better score against its own attacker, but this analysis doesn't prove the link. The matched panel above argues against it: R06's first reply, which is just as hard to read here, scores no better than B against Q08's attacker unless its own second decision follows.

### Pair openings: calls have not changed

![Cards P2 holds towards its raises, by raise family](cfr69_q_first_reply_support.png)

After a pair opening (51% of B's), every Q table calls like B, and R06 calls a little less:

| P2 | Call rate | Call wins | Call rate holding 0 of the rank | Holding 1 | Holding 2 | Raise to pair / two pair / trips | Raise true |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| B | 23.8% | 42.9% | 35.0% | 13.6% | 0.2% | 55 / 37 / 7% | 57.8% |
| J | 21.4% | 42.4% | 31.7% | 11.5% | 2.3% | 48 / 40 / 9% | 54.0% |
| Q01 | 23.4% | 43.0% | 35.0% | 12.7% | 0.0% | 59 / 34 / 7% | 55.7% |
| Q02 | 21.9% | 42.8% | 32.2% | 12.4% | 0.0% | 55 / 35 / 9% | 54.1% |
| Q08 | 22.3% | 42.8% | 32.9% | 12.5% | 0.0% | 53 / 36 / 10% | 52.9% |
| R06 | 20.8% | 42.7% | 29.8% | 13.1% | 0.0% | 54 / 37 / 9% | 54.8% |

- **The calling rule is B's.** Every table calls about a third of the time holding none of P1's rank and an eighth holding one.
  - B's pair opening is false 44% of the time when P2 holds none of the rank and 36% when it holds one. So every policy calls less often than the pair is false, by about the same margin, and every call wins about 43%.
  - Holding two of the rank, P1's pair is certainly true. J still calls 2.3% of the time there and always loses; the Q tables and R06 never do.
  - R06 calls least overall (20.8%), because it calls less holding none of the rank (29.8% against B's 35.0%). Its calls still win 43%.
- **The raises drift the same way as after a high card, but much less.**
  - Q08 raises to trips a little more (10% against 7%), and its raises are true 53% of the time against 58%.
  - The distance from B after a pair is 19–23% for all three Q tables, against 20–37% after a high card.
  - R06's reply to a pair is the closest to B's of all (17%), and its raises are true 55% of the time.
- **By raise family** (figure above): Q08's pair raises are 72% of all its raises (B 66%) and true 59% (B 63%).
  - Its trips raises are 7% of raises (B 4%) and true 52% (B 67%). Only 38% of them are made by its own trips (B 56%).
  - R06 is close to Q08: pair raises are 73% of its raises and true 60%; trips raises are 6% and true 55%, and 41% of them are made by its own trips.
- **Hands that make a strong claim on their own moved back and forth.**
  - P2's two-pair hands raise to two pair 37% of the time with B, 27–28% with Q01 and Q02, and 50% with Q08.
  - Its trips hands raise to trips 41% with B, 26% with Q01, 45% with Q02 and 55% with Q08.
  - R06's two-pair hands raise to two pair 54% of the time, and its trips hands raise to trips 45%. Their raises are made by their own hand 93% of the time, against 82–89% for Q08's.
- **Two-pair and trips openings are under 1% of B's openings.**
  - After trips, the Q tables call 62–63% of the time and R06 61%, against 71% for B and 73% for J, with the same call win rate (about 45%).
  - J calls a trips claim 69–73% of the time even when it holds three or four of that rank itself. Those calls always lose, but they are very rare.

### What this means

- **Q changed one thing: P2's reply to a high-card opening.** That is the branch every optimized attacker uses. By Q08, P2 skips the cheap high-card raise, jumps to a pair or higher, and bluffs more. Its calls are B's throughout.
- **R06's first reply reached the same place independently.** After a high card it is almost Q08's, with slightly fewer trips raises. After a pair it is the closest to B of all the tables, but calls a little less.
- **The high-card change on its own bought little over B.** Q08 holds its own optimized attacker to 54.8% P1 wins, against about 58.5% for Q01 and Q02. But on the matched panel B does just as well against that attacker (44.8% P2 wins for both). Q08 is also worse than B against B, J and M10, and its fresh-responder score has fallen most of the way back to B's.
- **R06's gain against Q08's attacker comes from its second decision.** R06 scores 48.8% against that attacker, but only 45.0% with B's second decision. Against the fixed P1 policies, R06's first reply costs about half as much as Q08's: with B's second decision it is 0.3–0.7 points worse than B against B, J and M10, against 1.0–1.6 for Q08 on the same panel. This analysis can't say whether that is because of its pair reply or its high-card reply.
- **The loop is narrowing on one opening family.** All the Q attackers open almost only high cards (R06's opens pairs 9.5% of the time), so each round trains P2 against high-card attacks and leaves the pair reply nearly as B had it. A P1 that opens pairs, as B, J and M10 often do, meets a P2 whose high-card reply is less informative but no better elsewhere. That fits Q08's losses against the fixed opponents, though this analysis doesn't prove it.
- **Q08 can't be taken as an improvement on Q01 or B.** Of the open measurements:
  - B against Q08's attacker is now done (above): no better for Q08.
  - A 524,288-game fresh-responder score for Q08 is still open.
  - Whether the pair reply moves in later rounds: in R06, which also trained the second decision, it moved only a little.
