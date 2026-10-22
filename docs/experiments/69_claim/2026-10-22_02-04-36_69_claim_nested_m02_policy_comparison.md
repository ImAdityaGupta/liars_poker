# 69 claims: what changed in nested meta iteration 2

[Open the self-contained visual report](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.html) if this Markdown viewer does not show local images. Its two PNGs are embedded in the HTML file.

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

[`analyze_cfr69_nested_m02_behaviour.py`](../../../scripts/analyze_cfr69_nested_m02_behaviour.py) summarises the saved policies exactly over ordered deals ([numbers](../../figures/cfr69_nested_m02_behaviour.json)). P2's first reply is B. "P(true)" is the probability that a claim is true for the actual pair of hands, given P1's hand and P2's B reply. "Hand information" is the mutual information between P1's hand and its action. The response columns weight all three policies by **M02's** opening, so differences come from the responses alone. Each policy's own opening gives the same ordering.

| | B | M01 | M02 |
| --- | ---: | ---: | ---: |
| First response: call rate | 34.0% | 36.3% | 34.9% |
| First response: P(true) of P1's raise | 0.561 | **0.618** | 0.566 |
| First response: hand information (bits) | 1.21 | **1.58** | 1.30 |
| First response: mean raise jump (claims) | 7.8 | 8.3 | 8.2 |
| Opening: 6h share | 19.0% | 16.8% | **10.7%** |
| Opening: 55 + 66 share | 24.1% | 26.6% | **32.0%** |
| Opening: hand information (bits) | 0.54 | 0.68 | 0.64 |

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

![Scores, behaviour and step size from M01 to M08](cfr69_nested_meta_trajectory.png)

*The figure now also shows M08, which ran a 4,000-update solve; see [the M08 section](#m08-the-final-longer-solve-22-october-claude).*

### Scores

| P1 policy | vs own fresh depth-one responder | Gain over pure B vs fixed B | Gain over pure B vs fixed J | Opening claim true |
| --- | ---: | ---: | ---: | ---: |
| Pure B | 45.72% | — | — | 72.6% |
| M02 | 46.93% [46.82, 47.03] | +0.14 [+0.02, +0.26] | −0.58 [−0.69, −0.46] | 70.9% |
| M03 | 48.32% [48.20, 48.43] | +0.25 [+0.11, +0.40] | −0.72 [−0.86, −0.58] | 64.4% |
| M04 | 48.59% [48.48, 48.69] | +0.13 [−0.02, +0.27] | −0.76 [−0.91, −0.62] | 62.4% |
| M05 | 48.63% [48.52, 48.75] | +0.11 [−0.04, +0.26] | −0.74 [−0.89, −0.60] | 61.7% |
| M06 | 48.67% [48.55, 48.79] | +0.11 [−0.04, +0.26] | −0.78 [−0.92, −0.63] | 61.4% |
| **M07** | **48.72% [48.60, 48.84]** | **+0.10 [−0.05, +0.25]** | **−0.82 [−0.97, −0.68]** | **61.3%** |

Gains are in percentage points, paired against pure B on the same games. "Opening claim true" is P1's win rate against a P2 that always calls the opening; it is computed exactly and matches the evaluator.

- **The depth-one score has levelled off.** M02 → M03 gained 1.39 points; each later step gained 0.04–0.27. M04 → M07 together gained 0.13 points, about one interval width. Each score uses its own responder and is unpaired.
- **Against fixed opponents M07 is no better than B.**
  - Against fixed B the gain is +0.10 points, and its interval has included zero since M04.
  - Against J it has worsened at every iteration but one, reaching −0.82 points.
- **The policy is converging, but slowly at the first response.** The total variation from the previous iteration fell from 25–31% (M01 → M03) to 2.2% for the opening and 4.8% for the first response (M06 → M07). The response step has stopped shrinking near 5%. That may be the noise floor of a 2,000-update solve, or continued drift.

### Opening: high-card openings are gone

![Opening claim distributions for B, P22 followed by B, M02 and M07](cfr69_nested_m07_opening_comparison.png)

| Opening | B | P22 | M02 | M07 |
| --- | ---: | ---: | ---: | ---: |
| High card | 48.4% | 41.1% | 42.5% | **2.5%** |
| Pair | 50.8% | 52.9% | 55.3% | **89.8%** |
| — of which 33 / 44 / 55 / 66 | 43.1% | 50.5% | 50.6% | **87.7%** |
| — of which 11 / 22 | 8.1% | 2.4% | 4.7% | 2.0% |
| Two pair | 0.6% | 2.7% | 1.4% | 4.9% |
| Trips | 0.2% | 3.2% | 0.8% | 2.8% |
| Opening claim true | 72.6% | 69.6% | 70.9% | **61.3%** |
| Hand information (bits) | 0.54 | 0.70 | 0.64 | **1.03** |

- **Hands that used to open high now open a pair.**
  - Hands with no pair opened high 42.7% of the time under M02 and 2.6% under M07.
  - The new pair openings are bluffed no more often than before. Under B, M02 and M07 alike, about 30% name a rank P1 doesn't hold, 25–27% a rank it holds once, and 43–46% a rank it holds twice or more.
  - So the extra bluffs come from opening pairs more often, not from a new bluffing style. The opening claim is true 61.3% of the time, against 70.9% under M02.
- **The opening now says more about P1's hand** (1.03 bits against 0.64), because which pair P1 names follows the ranks it holds.
- **Most of the move happened at M03, then continued in smaller steps** (high card: 42.5% → 14.6% → 6.5% → 4.0% → 3.0% → 2.5%).
  - A plausible reason: a pair opening leaves P2 less room. P2's cheapest raise is to a higher pair or two pair rather than to the next high card.
  - The menu adds responders that punish P1's later play, so P1 gains by ending its own ranges early. That's an interpretation, not something the solve reports.
- **M07 is far from P22** (deal-weighted opening total variation 45%), so the M02 observation that the nested opening was moving towards P22's shape no longer holds.
  - P22 was solved against its own menu of 22 responders and still opens high 41% of the time.
  - The two methods now disagree about the opening. Neither number is a certificate, so this is worth testing head-to-head: M07's opening with P22's own first response, versus P22.

### First response: the same roots, played much the same way

![Reach-weighted first-response changes from M02 to M07](cfr69_nested_m07_response_changes.png)

With each policy's own opening, the first-response statistics move a lot:
- P(raise true): 0.566 → 0.482;
- call rate: 34.9% → 54.8%;
- mean raise jump: 8.2 → 14.2 claims;
- hand information: 1.30 → 1.01 bits.

Most of that comes from the different opening. When all three responses are weighted by **M07's** opening:

| First response, M07's roots | B | M02 | M07 |
| --- | ---: | ---: | ---: |
| Call rate | 54.0% | 55.0% | 54.8% |
| P(true) of P1's raise | 0.489 | 0.490 | 0.482 |
| Hand information (bits) | 0.99 | 1.05 | 1.01 |
| Mean raise jump (claims) | 12.3 | 13.6 | 14.2 |

- **At pair-versus-pair roots, all three policies call about 54–55% of the time and bluff at about the same rate.** The roots themselves are what changed: P1 now meets 44 → 55, 55 → 66 and 33 → 66 far more often. Those leave only raises to two pair or above, and B calls them more.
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

### Scores

| P1 policy | vs own fresh depth-one responder | Gain over pure B vs fixed B | Gain over pure B vs fixed J | Opening claim true |
| --- | ---: | ---: | ---: | ---: |
| M07 (2,000 updates) | 48.72% [48.60, 48.84] | +0.10 [−0.05, +0.25] | −0.82 [−0.97, −0.68] | 61.3% |
| **M08 (4,000 updates)** | **48.87% [48.73, 49.01]** | **+0.24 [+0.08, +0.39]** | **−0.67 [−0.82, −0.52]** | **61.0%** |

M08 is the best policy of the series on all three measures, by about 0.15 points on each. Each margin over M07 is about one interval width, and the depth-one comparison is unpaired.

### The gain comes from the longer solve, not from R7

![Score of every saved snapshot within each solve, M01 to M08](cfr69_nested_meta_sweep.png)

- **Every solve starts again.** Each solve's 200-update snapshot scores 47.6–47.9%, below the previous iteration's final score. The saved policy doesn't carry over from the previous iteration.
- **At equal updates, M04–M08 score the same.** Below are the averages of the 8-replicate snapshot scores at 1,200–1,800 updates (each average about ±0.2 points):

  | M03 | M04 | M05 | M06 | M07 | M08 |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 48.44% | 48.49% | 48.52% | 48.48% | 48.59% | 48.57% |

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

- **The opening continues M03–M07's trend, in small steps.**
  - High card fell from 2.5% to 0.9%; 6h alone went from 0.86% to 0.36%.
  - Pairs rose from 89.8% to 91.8%; 33/44/55/66 rose from 87.7% to 90.9%.
  - Two pair fell from 4.9% to 4.2%; trips rose from 2.8% to 3.1%.
  - The opening is true 61.0% of the time and carries 1.05 bits about P1's hand.
- **The first response is nearly unchanged at the same roots.** Weighted by M07's opening, M08 calls 54.5% (M07: 54.8%), its raises are true 0.482 of the time (0.482), and the mean jump is 14.2 claims (14.2). Its hand information rises slightly, to 1.07 bits from 1.01.

![Reach-weighted first-response changes from M07 to M08](cfr69_nested_m08_response_changes.png)

- Every change between M07 and M08 is under about one percentage point per action.
- At the pair roots (44 → 66, 44 → 55, 33 → 55), probability moves among neighbouring two-pair raises.
- At two-pair roots such as 66 → 6655 and 66 → 6644, it moves onto the top full house, 66655.

### What this means

- **The fixed-opponent losses were partly an unfinished solve.** M08 regained 0.14 points against B and 0.15 against J while also improving the depth-one score. So the M04–M07 drift against J, which the M07 section above calls a widening robustness trade, was at least partly because 2,000-update solves had not finished. I'd weaken that conclusion accordingly. M08 still loses 0.67 points to J relative to pure B.
- **The menu has stopped being the bottleneck; solve length is.** If the series continues, the cheaper improvement is a longer or larger solve, started from the previous solve's state. Another R column costs about an hour and has added at most about 0.1 point since M04. Starting again means each solve spends its first ~1,500 updates getting back to the previous level.
- **M08 is the policy to carry forward.** The two checks above still apply to it: an attacker that plans more than one step, and a paired comparison of its opening against P22's. Its opening is now almost entirely pair claims, and only the depth-one responder has tested that.
