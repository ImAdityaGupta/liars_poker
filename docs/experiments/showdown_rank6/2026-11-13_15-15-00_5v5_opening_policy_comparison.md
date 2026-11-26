# 5v5: opening behaviour of hybrid and search policies

13 November 2026. This compares H074/H152 (hybrid74k/152k), L030 (legacy depth2 research round30), A011 (broad round11) and B005 (selective round5), matching the frozen pairwise evaluation panel.

**Complete.** All five tables and both figures are downloaded and SHA-256 verified (2.01 MiB compressed bundle). A011/B005 extraction took 32.03/32.01 minutes; L030 took 5.14 seconds. A automatically resumed the same learner. At 17:27 UTC, A was collecting round 14 and B was labeling queries for round 8. No new learning recipe or evaluation matches were introduced.

## Method

Only P1's first action is analyzed. Enumerate all 246 rank-count hands and weight them by the exact 24-card, five-card deal distribution. Hands are not uniformly weighted. Search rows use the exact linear mixture of pre-update CFR strategies over all 4,096 iterations; at the root own reach is constant, so this equals the root row of the final matching average. This is not the final current iterate and uses no sampled games. All six claim types and all 69 claims are retained.

The small saved arrays are first-action marginals for analysis. They do not replace the correlated sampled whole-block policies used in matches. Uniform root likelihood factors enter search; the nonuniform deal probabilities are already represented by its chance matrix.

This is 5v5. The older M/mu opening analysis was 4v4, so similar behavioural changes do not establish that the same strategy is optimal in both games. Category changes describe behaviour, not their causal effect on strength.

![Opening category shares and individual claims](../../figures/pbs55_opening_comparison_20261113.png)

## Reading the comparison

The hybrids change little: high-card openings go from **59.19% to 60.47%**, with **3.21%** deal-weighted within-hand action variation. The historical 4v4 B-to-M10 comparison went from 48.4% to 0.5% high-card openings and from 50.8% to 92.2% pairs. The 5v5 hybrid trajectory does not show that shift.

**L030 versus hybrid152k:** high card 72.10% (+11.64 pp); pairs 25.26% (-11.14 pp); two pair 1.95%; trips 0.47%. Within-hand action variation is 15.38%.

**A011 versus hybrid152k:** high card 54.64% (-5.83 pp); pairs 45.01% (+8.61 pp); two pair 0.22%; trips 0.02%. Within-hand action variation is 28.91%.

**B005 versus hybrid152k:** high card 65.83% (+5.37 pp); pairs 33.61% (-2.79 pp); two pair 0.42%; trips 0.05%. Within-hand action variation is 22.78%.

A011 and B005 both use a full four-ply opening here; B's selective tree applies to later blocks. Their opening differences therefore reflect different learned continuation values, rather than different opening action coverage. L030 uses a two-ply opening. All use 4,096 updates. This analysis isolates behaviour; it does not show that any particular opening change caused the pairwise score differences.

### Interpretation after completing the panel

**A011's extra pairs do not reproduce M10's high-pair-heavy opening.** Much of the movement is toward lower claims within each category:

| Specific opening | Hybrid152k | A011 | B005 |
|---|---:|---:|---:|
| High 1 | 10.03% | 19.65% | 15.37% |
| Pair 22 | 4.63% | 10.82% | 2.65% |
| Pair 33 | 5.35% | 9.73% | 11.21% |
| Pair 44 | 6.15% | 9.90% | 8.18% |
| Pair 66 | 9.41% | 2.60% | 2.04% |

Both new search policies almost eliminate two-pair/trips openings: combined probability falls from 2.86% under hybrid152k to 0.24% under A011 and 0.47% under B005. A011 uses more pairs overall, but its mean claim index is lower than the hybrid's (5.85 versus 6.57). Category frequency alone misses this redistribution.

**Private hands change the story substantially.** With `11226`, pair openings are 28.0% under hybrid152k, 47.2% under A011, and 23.4% under B005. With the full house `44666`, high-card openings instead rise from 68.4% to 99.1% and 94.9%; A011/B005 heavily favour high 1 and high 2 despite holding neither rank. This could reflect concealment and continuation incentives, or inaccurate learned continuation values. The opening distributions alone cannot distinguish these explanations.

The measurements establish substantial behavioural differences, not a universal trend toward larger opening claims. This remains a 5v5 comparison; the old 4v4 M-series result should be treated as historical context. The strongest current behavioural question is why the search policies so strongly prefer lower ranks and avoid the higher opening categories.

## Opening categories

| Policy | High card | Pair | Two pair | Trips | Full house | Quads |
|---|---:|---:|---:|---:|---:|---:|
| H074 | 59.193% | 36.544% | 3.288% | 0.685% | 0.029% | 0.262% |
| H152 | 60.467% | 36.400% | 2.328% | 0.529% | 0.016% | 0.259% |
| L030 | 72.104% | 25.257% | 1.946% | 0.469% | 0.195% | 0.029% |
| A011 | 54.635% | 45.010% | 0.220% | 0.022% | 0.013% | 0.100% |
| B005 | 65.833% | 33.608% | 0.415% | 0.052% | 0.014% | 0.079% |

## Additional descriptive measures

| Policy | Mean claim number | Entropy given hand, bits | Hand/action information, bits | Claim true | Own hand alone proves claim |
|---|---:|---:|---:|---:|---:|
| H074 | 6.76 | 3.600 | 0.217 | 80.60% | 53.94% |
| H152 | 6.57 | 3.548 | 0.200 | 81.09% | 54.41% |
| L030 | 5.69 | 3.444 | 0.169 | 84.08% | 57.60% |
| A011 | 5.85 | 3.175 | 0.263 | 81.25% | 55.60% |
| B005 | 5.45 | 3.212 | 0.215 | 83.44% | 57.35% |

Claim truth integrates over the opponent's compatible random hand before any action. It is not a continuation win rate. Own-hand support means all claimed ranks/counts are already present in P1's five cards. The mean claim index is descriptive, not a linear measure of strategic aggression.

## Concrete hands

Repeated digits denote rank multiplicity: `12366` means one each of ranks 1, 2, 3 and two sixes. Listed probabilities are conditioned on exactly that rank-count hand.

![Opening choices for six fixed private hands](../../figures/pbs55_opening_comparison_20261113_hands.png)

### Hand 12345

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 73.9% | 24.7% | 1.1% | 0.3% | 0.0% | 6 high (15.1%), 5 high (12.6%), 1 high (12.1%) |
| H152 | 74.3% | 24.8% | 0.6% | 0.2% | 0.0% | 6 high (15.4%), 5 high (12.4%), 1 high (12.1%) |
| L030 | 76.3% | 22.0% | 1.2% | 0.4% | 0.1% | 6 high (16.0%), 3 high (14.1%), 5 high (13.9%) |
| A011 | 78.0% | 21.9% | 0.1% | 0.0% | 0.0% | 1 high (27.9%), 2 high (15.0%), 6 high (13.8%) |
| B005 | 84.1% | 15.6% | 0.2% | 0.0% | 0.0% | 6 high (18.3%), 2 high (18.2%), 1 high (17.7%) |

### Hand 23456

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 59.8% | 36.8% | 2.2% | 1.2% | 0.0% | 66 (12.3%), 6 high (10.9%), 1 high (10.5%) |
| H152 | 60.8% | 36.7% | 1.6% | 1.0% | 0.0% | 66 (11.7%), 6 high (10.8%), 5 high (10.5%) |
| L030 | 73.1% | 24.9% | 1.1% | 0.7% | 0.3% | 6 high (14.9%), 3 high (13.5%), 5 high (13.2%) |
| A011 | 48.8% | 51.0% | 0.1% | 0.0% | 0.0% | 1 high (17.4%), 22 (11.5%), 44 (10.9%) |
| B005 | 59.6% | 40.0% | 0.3% | 0.1% | 0.0% | 1 high (12.9%), 6 high (11.9%), 2 high (11.8%) |

### Hand 11234

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 57.0% | 39.4% | 3.3% | 0.3% | 0.0% | 66 (19.4%), 6 high (10.8%), 5 high (9.6%) |
| H152 | 59.2% | 38.0% | 2.4% | 0.4% | 0.0% | 66 (17.7%), 6 high (11.3%), 5 high (10.1%) |
| L030 | 67.4% | 29.7% | 2.3% | 0.3% | 0.3% | 3 high (12.6%), 6 high (12.1%), 5 high (11.6%) |
| A011 | 55.4% | 44.4% | 0.2% | 0.0% | 0.0% | 1 high (20.4%), 2 high (12.3%), 11 (10.7%) |
| B005 | 69.7% | 29.9% | 0.4% | 0.0% | 0.0% | 1 high (17.4%), 2 high (16.2%), 6 high (10.8%) |

### Hand 12366

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 54.5% | 43.6% | 1.8% | 0.1% | 0.0% | 66 (25.6%), 6 high (10.6%), 5 high (9.2%) |
| H152 | 56.7% | 42.0% | 1.3% | 0.1% | 0.0% | 66 (23.7%), 6 high (11.2%), 5 high (9.6%) |
| L030 | 68.8% | 29.1% | 1.5% | 0.3% | 0.4% | 6 high (13.3%), 3 high (12.7%), 5 high (12.3%) |
| A011 | 59.0% | 40.9% | 0.1% | 0.0% | 0.0% | 1 high (22.7%), 2 high (12.2%), 44 (9.1%) |
| B005 | 78.1% | 21.6% | 0.2% | 0.0% | 0.0% | 1 high (17.7%), 2 high (15.8%), 6 high (13.6%) |

### Hand 11226

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 60.5% | 29.7% | 9.6% | 0.2% | 0.1% | 6 high (11.0%), 1 high (10.6%), 2 high (10.3%) |
| H152 | 64.5% | 28.0% | 7.2% | 0.1% | 0.1% | 6 high (11.7%), 1 high (11.3%), 2 high (10.7%) |
| L030 | 72.4% | 23.5% | 3.8% | 0.1% | 0.2% | 3 high (15.3%), 6 high (12.4%), 5 high (12.3%) |
| A011 | 52.1% | 47.2% | 0.7% | 0.0% | 0.0% | 1 high (19.0%), 22 (16.3%), 44 (10.6%) |
| B005 | 75.7% | 23.4% | 0.8% | 0.0% | 0.0% | 1 high (18.9%), 2 high (16.6%), 3 high (12.8%) |

### Hand 11126

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 62.4% | 31.3% | 1.4% | 4.8% | 0.1% | 11 (12.7%), 1 high (11.3%), 5 high (10.9%) |
| H152 | 61.6% | 32.4% | 1.2% | 4.7% | 0.1% | 11 (16.1%), 1 high (11.2%), 6 high (10.6%) |
| L030 | 67.1% | 28.6% | 2.1% | 2.1% | 0.1% | 11 (23.0%), 6 high (13.3%), 5 high (12.1%) |
| A011 | 51.9% | 47.8% | 0.2% | 0.1% | 0.0% | 1 high (19.8%), 11 (19.4%), 2 high (11.4%) |
| B005 | 60.5% | 39.0% | 0.2% | 0.3% | 0.0% | 11 (19.1%), 1 high (15.4%), 6 high (15.2%) |

### Hand 44666

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 66.7% | 26.2% | 6.9% | 0.0% | 0.1% | 6 high (15.5%), 44 (14.0%), 5 high (12.4%) |
| H152 | 68.4% | 27.1% | 4.5% | 0.0% | 0.0% | 6 high (15.5%), 44 (13.8%), 4 high (12.8%) |
| L030 | 53.5% | 40.9% | 4.9% | 0.2% | 0.4% | 44 (20.0%), 1 high (17.0%), 6 high (14.3%) |
| A011 | 99.1% | 0.6% | 0.2% | 0.0% | 0.0% | 1 high (36.7%), 2 high (32.9%), 3 high (9.4%) |
| B005 | 94.9% | 3.9% | 0.9% | 0.1% | 0.1% | 1 high (39.7%), 2 high (27.4%), 3 high (17.1%) |

### Hand 16666

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 2.1% | 1.7% | 1.8% | 0.6% | 93.8% | 6666 (93.7%), 666 (0.5%), 5 high (0.4%) |
| H152 | 2.4% | 2.0% | 1.6% | 0.7% | 93.3% | 6666 (93.2%), 666 (0.6%), 5 high (0.4%) |
| L030 | 69.8% | 12.3% | 0.0% | 0.2% | 17.7% | 6666 (17.7%), 1 high (13.3%), 6 high (12.6%) |
| A011 | 0.9% | 23.4% | 0.0% | 0.0% | 75.7% | 6666 (75.7%), 66 (23.1%), 6 high (0.2%) |
| B005 | 9.2% | 5.9% | 0.0% | 0.2% | 84.7% | 6666 (84.7%), 66 (3.4%), 6 high (2.0%) |

### Hand 13456

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 61.3% | 35.0% | 2.5% | 1.2% | 0.0% | 6 high (11.2%), 66 (11.2%), 1 high (10.4%) |
| H152 | 63.2% | 34.2% | 1.7% | 0.9% | 0.0% | 6 high (11.5%), 66 (10.9%), 5 high (10.6%) |
| L030 | 71.9% | 25.7% | 1.5% | 0.5% | 0.4% | 6 high (14.7%), 3 high (13.6%), 5 high (12.8%) |
| A011 | 49.0% | 50.8% | 0.1% | 0.0% | 0.0% | 1 high (17.5%), 22 (17.1%), 44 (10.2%) |
| B005 | 63.3% | 36.3% | 0.3% | 0.1% | 0.0% | 1 high (14.1%), 2 high (13.3%), 3 high (11.2%) |

### Hand 12456

| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |
|---|---:|---:|---:|---:|---:|---|
| H074 | 63.0% | 33.3% | 2.8% | 1.0% | 0.0% | 6 high (12.0%), 5 high (10.7%), 1 high (10.5%) |
| H152 | 63.6% | 33.8% | 1.9% | 0.7% | 0.0% | 6 high (11.8%), 5 high (10.9%), 1 high (10.4%) |
| L030 | 73.0% | 24.8% | 1.4% | 0.6% | 0.3% | 6 high (14.1%), 3 high (13.2%), 5 high (13.1%) |
| A011 | 51.0% | 48.8% | 0.1% | 0.0% | 0.0% | 1 high (18.0%), 33 (17.3%), 2 high (10.1%) |
| B005 | 58.6% | 41.1% | 0.3% | 0.1% | 0.0% | 33 (19.7%), 1 high (12.7%), 2 high (11.3%) |

## Within-hand policy differences

Deal-weighted total variation measures how much first-action probability moves for the same hand. It is distinct from changes in category totals.

| Policy | H074 | H152 | L030 | A011 | B005 |
|---|---:|---:|---:|---:|---:|
| H074 | 0.00% | 3.21% | 16.23% | 29.08% | 23.74% |
| H152 | 3.21% | 0.00% | 15.38% | 28.91% | 22.78% |
| L030 | 16.23% | 15.38% | 0.00% | 33.39% | 23.51% |
| A011 | 29.08% | 28.91% | 33.39% | 0.00% | 20.22% |
| B005 | 23.74% | 22.78% | 23.51% | 20.22% | 0.00% |

## Reproduction

Driver: `scripts/analyze_pbs_opening_policies.py`. Retained evidence: `artifacts/pbs_opening_comparison_20261113/`, with compact per-policy hand/action tables, metadata, exact deal weights, manifests, and machine-readable analysis. Search table extraction does not alter any policy or training recipe.
