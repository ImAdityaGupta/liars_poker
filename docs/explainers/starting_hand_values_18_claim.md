# Which starting hands are good (18 claims)

**Status: current (9 October 2026).** Exact per-hand win probabilities for the 18-claim spec, computed from our two best policies playing themselves.

The spec is `r4_s4_h2_hp2pt_ss`:
- 4 ranks (1 is lowest, 4 highest), 4 suits, 2 cards per player, with suit symmetry, so 10 distinct hands;
- the 18 claims in increasing order: rank-high 1–4, pair 1–4, the six two-pairs, and trips 1–4.

The opener is the player who makes the first claim. The responder moves second.

## The table

Each cell is **P(win)** for a player holding that hand in that seat. Both seats are played by **ramp8m**: our least exploitable policy, at 0.000291. The deal column is how often the hand is dealt. Each pair can be made 6 ways from the four suits, and each unpaired hand 16 ways. The last column is the average of the two seats, for a player who opens half their games.

| Hand | Dealt | P(win) as opener | P(win) as responder | Average of both seats |
| --- | ---: | ---: | ---: | ---: |
| 44 | 5.0% | **84.2%** | **88.4%** | 86.3% |
| 33 | 5.0% | 60.0% | 72.1% | 66.0% |
| 22 | 5.0% | 59.0% | 70.1% | 64.6% |
| 11 | 5.0% | 58.0% | 70.0% | 64.0% |
| 12 | 13.3% | 50.5% | 40.8% | 45.7% |
| 14 | 13.3% | 52.5% | 38.0% | 45.3% |
| 24 | 13.3% | 52.4% | 37.7% | 45.0% |
| 23 | 13.3% | 49.3% | 40.4% | 44.9% |
| 13 | 13.3% | 49.3% | 40.4% | 44.9% |
| 34 | 13.3% | 51.0% | 37.0% | 44.0% |
| *All pairs* | *20.0%* | *65.3%* | *75.2%* | *70.2%* |
| *All unpaired* | *80.0%* | *50.8%* | *39.0%* | *44.9%* |
| **Average over deals** | | **53.7%** | **46.3%** | 50.0% |

The averages are weighted by how often each hand is dealt.

![P(win) for each starting hand as opener and as responder](../figures/explainer_starting_hand_values_18_claim.png)

The figure shows the same numbers two ways:
- **Left:** each hand's two seats, joined by a line, with the deal-weighted average at the bottom.
- **Right:** a seat map, with P(win) as opener across and as responder up. Point area shows how often the hand is dealt. Pairs sit above the diagonal: they do better as responder. Unpaired hands sit below it: they do better as opener. The inset zooms in on the six unpaired hands; 13 and 23 overlap.

The figure is made by [`plot_cfr_plus_18_hand_values.py`](../../scripts/plot_cfr_plus_18_hand_values.py).

## Who has the advantage

**The opener does: 53.7% against 46.3%.** That matches this spec's game value, v* = 0.5373, the opener's win probability when both players play an equilibrium. The self-play result is 0.53737.

The edge comes from the **unpaired hands**, which are 80% of deals:
- an unpaired hand is about break-even as opener (50.8%), but loses as responder (39.0%);
- pairs are the other way round: they do better as responder (75.2%) than as opener (65.3%).

So moving first helps weak hands much more than it hurts strong ones.

## What stands out

- **Pairs dominate.** Every pair has a higher win rate than every unpaired hand, in both seats.
- **44 is in a class of its own.** With 44, "pair of 4s", the highest pair claim, is certainly true. To get past it, the other player has to claim two pair or trips, which needs cards they may not have.
- **The pairs 11, 22 and 33 are close together**, with 33 slightly ahead.
- **Holding a 4 flips with seat.** As opener, 14 and 24 are the best unpaired hands. As responder, 14, 24 and 34 are the three worst. We have not worked out why. The [hand-against-hand grid](#hand-against-hand) is where to look.

## How reliable this is

These numbers are exact for each policy: no sampling. The question is how close the policies are to equilibrium, and two checks say very close.

1. **Two independent policies agree.** O_inverse_P is a fully neural policy (exploitability 0.000826) trained by a different method. Its per-hand win rates match ramp8m's to within **0.0008** in every cell of the table above. Its overall opener win rate is 53.72%.
2. **No hand can gain much.** For each hand and seat, we also computed the exact best-response win probability: how often that hand would win if its player best-responded to the policy. The largest gain for any hand is 0.0003 (ramp8m) and 0.0007 (O_inverse_P).

   These gains, weighted by deal frequency, add up to each policy's total exploitability. So the policy is not quietly underplaying some hand that a better policy would do much better with.

The table is therefore close to this spec's equilibrium hand values, not a quirk of one policy.

## Hand against hand

Each cell is P(opener wins) when the opener holds the row hand and the responder holds the column hand, both played by ramp8m. Blue cells favour the opener and orange cells the responder. The margins repeat each hand's average from the table above. The full matrices for both policies are in the data file.

![P(opener wins) for every pair of starting hands](../figures/explainer_starting_hand_matrix_18_claim.png)

The figure is made by [`plot_cfr_plus_18_hand_matrix.py`](../../scripts/plot_cfr_plus_18_hand_matrix.py).

### Why so many cells are near 0% or 100%

14 of the 100 cells are below 2% or above 98%, and 28 are below 10% or above 90%. This is not noise, and it is not the policies being unsure. Once both hands are fixed, which claims are true is fixed. In many matchups, every line both players actually use ends the same way. The players still mix; only about a third of play is at decisions where one action has more than 99% probability. But the mixing changes which claims are made, not who wins.

Some examples, traced exactly under ramp8m:

| Opener | Responder | P(opener wins) | What happens |
| --- | --- | ---: | --- |
| 22 | 14 | 100% | The opener claims pair of 2s, which is true. The responder can't beat it with a true claim, so they call and lose (99%). |
| 22 | 11 | 0% | The opener claims pair of 2s. The responder raises to two pair 1s and 2s, which is true given their 11 and the 2s the opener has just shown. The opener calls and loses (84%), or the opener bluffs trips 1 and the responder calls (16%). Either way the opener loses. |
| 12 | 44 | 0% | Whatever the opener claims, the responder answers with pair of 4s, which is true. The opener calls and loses. |
| 44 | 14 | 100% | Several lines: the opener reaches trips 4 and is called, or the responder bluffs two pair 1s and 4s and is called. Every one ends with a true claim from the opener or a false one from the responder. |
| 12 | 12 | 22% | A real mix: the opener's "rank-high 4" bluff is called 67% of the time, but other lines win. |

Each player's mixing hides their hand from the other. Within one known matchup, it often leaves no doubt about the outcome.

### How far to trust a cell

- **Equilibrium does not pin down individual cells.** In an equilibrium, each hand must do as well as it can on average over the opponent's possible hands. Nothing forces the split across those hands to be unique. Two equilibria can give the same hand averages but different individual matchups.
- **In practice the two policies agree closely.** O_inverse_P's grid matches ramp8m's to within 4 points in every cell (mean 0.6 points). The near-0% and near-100% cells agree to within about 1 point. The largest differences are mixed matchups between unpaired hands, such as 34 against 23 (73.5% against 69.5%).
- **That agreement is not proof of uniqueness.** Both policies were trained with CFR+ from the same kind of starting point, and could both have landed on similar equilibria. Read the grid as one well-supported equilibrium's matchups. Treat differences of a few points between cells as possibly specific to it. The per-hand averages in the table above are better pinned: there, the two policies agree to within 0.08 points.

## How it is computed

A history is the set of claims made so far, since claims only go up. With 18 claims there are 2¹⁸ = 262,144 histories. The script [`hand_values_exact.py`](../../scripts/hand_values_exact.py) does four things:

1. **Reach.** For each history and each of a player's 10 hands, it computes that player's own probability of having played to that history. One forward pass in order of the number of claims made computes this, querying the network only for the player to move.
2. **Calls.** Every call ends the game, and once both hands are known its outcome is fixed: the claimant wins if and only if the claim is true. So

   ```
   V[h1, h2] = Σ over histories H of  r1[H, h1] · r2[H, h2] · P(mover calls at H) · [opener wins that call]
   ```

   That's one 10 × 10 update per history.
3. **Hand values.** Opener: P(win | h1) = Σ_h2 w(h1, h2) V[h1, h2] / Σ_h2 w(h1, h2). The responder's is analogous with 1 − V. The weights w are the number of deals that give the two hands (`adjustment_factor`), so card removal is included. For example, holding 44 leaves only two 4s for the opponent.
4. **Exact best response per hand.** A backward pass over the same histories gives this. The deal-weighted totals must reproduce the policy's saved `p_first` and `p_second`. They do, to six decimals, for both policies: 0.537484 / 0.462807 for ramp8m and 0.537743 / 0.463083 for O_inverse_P. That validates the whole calculation.

Each policy takes about 12 seconds on a laptop CPU, with peak memory of a few hundred MB.

```powershell
.venv\Scripts\python scripts\hand_values_exact.py POLICY_DIR [POLICY_DIR ...] --out FILE.json
```

**Data:** [`docs/data/cfr_plus_18_hand_values_20261009/hand_values.json`](../data/cfr_plus_18_hand_values_20261009/hand_values.json) holds both policies' per-hand values, per-hand best-response values and full V matrices.

**Policies:**
- ramp8m: `artifacts/cfr_plus_18_root_o4_followup/r4_s4_h2_hp2pt_ss___20261003-030754/ramp8m/0885m/average_policy`
- O_inverse_P: `artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/16500/average_policy`

## Larger games

**30 claims (35 hands).** The same exact method works if histories the policy almost never reaches are skipped, with the skipped probability mass recorded. There is no exact best response at this size, so the reliability check would be agreement between policies instead.

**69 claims.** Use stratified self-play with error bars: [`play_policies_head_to_head.py`](../../scripts/play_policies_head_to_head.py) with the same policy on both sides, averaging per hand instead of overall.
