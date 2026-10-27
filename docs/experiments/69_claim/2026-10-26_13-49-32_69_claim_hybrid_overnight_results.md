# Overnight fully trainable hybrid: strength and bidding behavior

## Summary

At **10,500 CFR+ updates**, P1 is weaker against its own fresh D1 than its
starting M10+B policy, while P2 is stronger than its starting R06+B policy.
The respective changes are **−0.812 and +1.109 percentage points**. Both
seat-specific paired 95% sampling intervals exclude zero. The net improvement
in the two-seat D1 score is much smaller and its interval includes zero.

The behavior change is substantial: **P1 high-card openings increase from
0.513% to 57.099%**. Games between the two new policies reach P1's third
decision **37.963%** of the time, compared with **12.836%** between the two
starting policies. P2 also uses more high-card replies when facing the new
opening distribution.

This is evidence that joint training can escape M10's short-game style. It
does **not yet establish that the longer-game P1 policy is stronger**, or
that M10's early raises were a mistake in equilibrium.

Related: [experiment design and launch](2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md),
[research roadmap](2026-10-26_06-04-00_69_and_117_claim_research_roadmap.md).

## Which policies and measurements?

- **Starting P1:** M10 update 6,000 for its first two decisions, B thereafter.
- **Starting P2:** R06 update 2,000 for its first two decisions, B thereafter.
- **New policies:** published hybrid average strategy at update 10,500. Both
  early tables and both neural suffixes have been trainable throughout.
- **Strength:** existing dashboard evaluations, 65,536 deals per cell,
  seed `202610258`, batch 4,096. D1 is reconstructed against each published
  composite policy, including its actual tables and neural suffix.
- **Behavior:** a new, independent stream of 65,536 paired deals for each of
  four matchups, seed `202610269`, batch 4,096. Opponents are held fixed in
  the comparisons that attribute changes to one seat.

All percentages in the strength tables below are **the named player's win
rate**. Higher is better. “Fresh D1” is the restricted depth-one attacker,
not an exact best response. In particular, the previously demonstrated weak
D1 opening when attacking P2 still matters: an optimized-early + continuation
attack could change the P2 ranking. That stronger evaluation was not run here.

## 1. Strength: P2 gains; P1 is still recovering

![Strength trajectory and paired changes](../../figures/cfr69_hybrid_overnight_scores.png)

| Seat / opponent | Starting win rate | Hybrid 10,500 win rate, 95% CI | Paired change, percentage points, 95% CI |
|---|---:|---:|---:|
| P1 / own fresh D1 | 49.079% | 48.267% [47.947, 48.587] | −0.812 [−1.208, −0.416] |
| P1 / B | 50.140% | 49.774% [49.494, 50.054] | −0.366 [−0.678, −0.055] |
| P1 / J | 52.788% | 52.713% [52.437, 52.988] | −0.075 [−0.380, +0.229] |
| P1 / R06+B | 50.718% | 50.416% [50.140, 50.691] | −0.302 [−0.614, +0.009] |
| P2 / own fresh D1 | 48.198% | 49.307% [48.977, 49.637] | +1.109 [+0.769, +1.449] |
| P2 / B | 49.627% | 50.253% [49.978, 50.529] | +0.626 [+0.396, +0.857] |
| P2 / J | 51.744% | 52.831% [52.555, 53.106] | +1.087 [+0.876, +1.298] |
| P2 / M10+B | 49.282% | 49.998% [49.708, 50.288] | +0.716 [+0.549, +0.883] |

The dashboard's **Whole-game scores** now labels these fixed-opponent
columns explicitly as **P1 vs R06+B** and **P2 vs M10+B**. They were already
evaluated at every snapshot under the internal keys `P1_prefix_B` and
`P2_prefix_B`; no new games are required to display them. R06 here means
its two saved P2 decisions followed by B.

These are paired differences, not differences inferred from overlap of two
separate marginal CIs. The intervals quantify evaluation sampling noise;
they do not cover training-seed variability or the attacker's limitations.

P1 is recovering gradually rather than deteriorating throughout the night:

| Update | P1 vs own fresh D1 | P2 vs own fresh D1 |
|---:|---:|---:|
| Start | 49.079% | 48.198% |
| 2,000 | 46.792% | 48.206% |
| 4,000 | 47.468% | 48.974% |
| 6,000 | 47.819% | 49.146% |
| 8,000 | 48.081% | 49.237% |
| 10,000 | 48.167% | 49.323% |
| 10,500 | 48.267% | 49.307% |

The aggregate probability-unit D1 gap, defined here as
`1 − P1_win_vs_own_D1 − P2_win_vs_own_D1`, changes from **0.027231 to
0.024264**. Its improvement is **0.002967**, with paired 95% CI
**[−0.002244, +0.008179]**. Thus the combined gain is not clearly separated
from sampling noise, even though the two individual directions are clear.
The calculation uses the saved per-game arrays and retains covariance between
seats. This restricted-attacker gap is not a certificate of true exploitability.

## 2. P1 has fundamentally changed its opening

![Bidding families, game endings and later-decision reach](../../figures/cfr69_hybrid_overnight_behavior.png)

Exact opening probabilities, weighted by the actual chance distribution over
private hands rather than treating all 126 rank hands as equally likely:

| Opening family | M10 | Hybrid 10,500 |
|---|---:|---:|
| High card | 0.513% | **57.099%** |
| Pair | 92.162% | **42.377%** |
| Two pair | 4.027% | 0.215% |
| Trips | 3.247% | 0.260% |
| Full house | effectively 0% | 0.001% |
| Quads | 0.051% | 0.048% |

This is not just one high-card claim taking the mass. Rank-high 1 through 6
now receive **7.659%, 7.633%, 7.807%, 8.317%, 9.137%, and 16.546%** of
openings respectively. The old concentrations on pair 4/5/6 fall from
**23.529/25.282/27.268%** to **8.281/9.502/11.051%**.

The chance-weighted mean total-variation distance between the two opening
distributions **within the same private hand** is **64.386%**. This is a
large strategic change, not merely a change in the observed hand mixture.

For a concrete example, holding ranks **1,2,3,4**, M10 opened high card only
**0.488%** of the time and pair **91.092%**. The hybrid opens high card
**81.566%** and pair **18.154%**. The saved audit includes other frequently
dealt hands with large changes.

## 3. P2's changes depend on which openings it faces

Against the **same M10 opening distribution**, P2's aggregate first-reply
families change relatively little. These are exact enumerations over the
joint private-hand law and M10's opening probabilities:

| P2 first action | R06 | New P2 |
|---|---:|---:|
| Call | 26.001% | 27.143% |
| High-card raise | 0.007% | 0.123% |
| Pair raise | 32.255% | 32.050% |
| Two-pair raise | 32.437% | 31.798% |
| Trips raise | 7.670% | 7.558% |
| Full-house raise | 1.500% | 1.264% |
| Quads raise | 0.130% | 0.063% |

But against the **same new P1**, there is a large difference:

| P2 first action against new P1 | R06 | New P2 |
|---|---:|---:|
| Call | 9.146% | 9.651% |
| High-card raise | **0.975%** | **17.235%** |
| Pair raise | 68.635% | 57.303% |
| Two-pair raise | 16.478% | 12.488% |
| Trips raise | 4.513% | 3.124% |

The latter table uses the paired behavior games; the omitted full-house and
quads probabilities total less than 0.3% in either column. New P2 has learned
to continue bidding within the high-card block much more often. Restricting
the analysis to replies to M10 would hide this change because M10 almost
never opens high card.

For an additional same-context check, query both policies at the states and
private hands visited by the **starting pair**, retaining those original
reach weights:

| Decision | Starting call probability | New call probability | Mean action-distribution TV |
|---|---:|---:|---:|
| P2 first | 25.885% | 27.044% | 13.871% |
| P1 second | 55.397% | 53.269% | 23.629% |
| P2 second | 61.171% | 62.630% | 13.437% |

These sampled conditional numbers differ slightly from the exact first-reply
enumeration above. They isolate changes in action probabilities at the same
inputs. They are **not** the conditional call frequencies in new self-play,
whose histories and ranges have also changed.

## 4. Games are longer, and the cross-play identifies why

Each row below uses 65,536 paired deals. A claim is a raise; the final CALL
is not counted as a claim. “Third decision reached” means the player actually
gets to choose an action there.

| P1 / P2 | Mean claims before CALL | P1 third decision reached | P2 third decision reached |
|---|---:|---:|---:|
| M10+B / R06+B | 2.231 [2.225, 2.237] | 12.836% [12.666, 13.005] | 2.614% [2.542, 2.686] |
| New P1 / R06+B | 2.870 [2.864, 2.877] | **26.432%** [26.204, 26.659] | 8.367% [8.232, 8.502] |
| M10+B / new P2 | 2.220 [2.214, 2.226] | 12.826% [12.649, 13.003] | 2.817% [2.739, 2.895] |
| New P1 / new P2 | **3.180** [3.172, 3.189] | **37.963%** [37.677, 38.248] | **15.591%** [15.394, 15.789] |

Replacing P1 alone more than doubles its third-decision reach. Replacing P2
alone against M10 barely changes game length. However, pairing the two new
policies extends games further, consistent with P2's newly common high-card
replies to the new opening range.

Here is the full distribution requested in earlier game-length discussions:

| P1 decisions made when game ends | Starting pair | New P1 / old P2 | Old P1 / new P2 | Both new |
|---|---:|---:|---:|---:|
| 1 | 25.885% | 9.146% | 27.044% | 9.651% |
| 2 | 61.279% | 64.423% | 60.130% | 52.386% |
| 3 | 12.401% | 24.545% | 12.228% | 32.375% |
| 4 | 0.430% | 1.834% | 0.591% | 5.211% |
| 5 or more | 0.005% | 0.053% | 0.007% | 0.377% |

For example, “2” includes P1 calling at its second decision, or P2 calling
after P1's second raise. These are **fixed-opponent/self-play** reach figures,
not measurements against fresh D1. An attacker may induce different lengths.

## 5. Interpretation and implications

Follow-up: [direct B-versus-hybrid suffix behavior at update 12,500](2026-10-26_15-20-50_69_claim_hybrid_suffix_behavior.md)
now compares calls, entropy, raise sizes and action distributions at identical
third-and-later decision inputs. It addresses later-policy behavior separately
from the early-table and game-length changes measured here.

1. **The behavior concern was real enough to test, and joint training changes
   it dramatically.** Removing frozen B continuation targets has not trapped
   us in M10's original pair-heavy opening. Both sides now support longer
   high-card bidding sequences.
2. **This is compatible with the B-suffix-bias hypothesis, but does not prove
   it.** The run changes early strategies, later strategies, opponent play,
   and the training/averaging procedure together. We have not isolated which
   caused the lower openings. A slower-recovering, more exploitable P1 can
   also play longer games.
3. **P2 has the stronger result so far.** Its gains appear against fresh D1,
   B, J, and frozen M10+B. That is broader evidence than a self-play score
   near 50%, though the optimized-early attacker remains the important
   stronger check for P2.
4. **P1 deserves continued observation rather than a claim of improvement.**
   It is recovering over thousands of updates, but currently trades a large
   style change for a measurable D1 loss. We cannot infer that additional
   compute will close the remaining gap.
5. **Later play is now much more relevant on the actual training matchup.**
   The argument that third decisions are too rare was based on other policies
   and opponents. New self-play reaches P1's neural suffix roughly three times
   as often as the starting pair. This makes later-policy accuracy a more
   substantial part of whole-game strength; it is not itself proof that the
   suffix improved.

A useful subsequent attribution test would cross the new early tables with
the old suffix, and the old tables with the new suffix, followed by fresh
attacks. The four matchups here swap whole players, not early/suffix components.
No such additional experiment was launched in this review.

## Reproducibility and run state

- Run: `/root/liars_poker/artifacts/cfr69_hybrid_both_20261026`.
- Snapshot: `snapshots/00010500i`, including its `average_policy` and both
  compressed table files.
- Numerical audit: [JSON](../../figures/cfr69_hybrid_overnight_10500.json).
- Audit code: `scripts/analyze_cfr69_hybrid_overnight.py`.
- Plot code: `scripts/plot_cfr69_hybrid_overnight.py`.
- Checks: each queried action row sums to one; probability of eventual
  termination sums to one per deal; raises are legal; first batch of every
  matchup reproduces the existing evaluator's per-deal payoffs within `1e-6`.
- Correct joint hand weights are used. CALL outcomes are integrated exactly;
  continuing raises are sampled. CIs reflect that estimator's sampling noise.
- GPU audit including policy loading took **5.69 seconds**. Training was
  checkpointed and briefly paused to avoid competing for GPU memory, then
  resumed from update **10,693** with its original settings. Actual progress
  beyond **10,717** was verified, at roughly **2 seconds/update**, batches
  **2,048 / 4,096**. Dashboard remains port **18800**.
- At the final VM check, **4.2 GiB disk space remained**. No historical
  artifacts were deleted by this analysis.

## Later results and current interpretation — 27 October

This report's figures and behavior tables remain the **10,500-update** audit.
The run later paused at 13,514, after publishing **13,500** as S. The
[main report's final-results section](2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md#final-snapshot-and-documentation-review--27-october)
now contains all eight final whole-game scores, paired CIs, archived dashboard
history, and the subsequent stronger attacker results.

The key qualification to the earlier P2 interpretation is now measured:
S2 wins **45.094% [44.790, 45.397]** against optimized early play + own D1,
versus the historical R06 result **47.805% [47.468, 48.142]**. Thus improvement
against direct D1 did not establish improvement against this stronger attack.
No new behavior measurements were run for this documentation update.
