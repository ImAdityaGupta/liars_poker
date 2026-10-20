# Where 69-claim games end, and when the blueprint can resolve

**Run date:** 19 October 2026  
**Purpose:** Measure the complete distribution of terminal claim IDs and the probability that the blueprint itself gets a decision when the latest claim is ID 60 or higher. This estimates how much ordinary play exposes to a late-only resolver.

## Policy and setup

All matchups use the same pinned D8M average policy, `artifacts/cfr69_plateau_D8M_42752i/average_policy` (policy SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`). This is the mature 69-claim plateau snapshot selected for a common-policy comparison.

We ran 100,000 weighted trajectories in each matchup, seed 604069, on the RTX 3060 VM (CUDA):

1. Blueprint versus itself.
2. Depth-one CALL responder in seat 1 versus blueprint in seat 2.
3. Blueprint in seat 1 versus depth-one CALL responder in seat 2.

The responder is the repository's existing `BatchedLimitedBestResponse` at depth one; it is a concrete responder, not a full best response. Starting private hands are sampled from their exact chance distribution. For each blueprint action, the simulation banks its CALL probability into terminal mass and samples only among continuing claims. This Rao-Blackwellized estimator tracks the terminal-claim distribution with less action-sampling noise. The per-game estimates are used to calculate standard errors.

Claim IDs are zero-based: the plotted threshold is claim ID 60, not the sixtieth claim in an ordinary one-based count. “Reaches 60+” means play reaches a history whose latest claim has ID 60 or greater. “Blueprint gets a 60+ decision” means the first such decision encountered for that blueprint seat; in self-play, both seats are reported separately.

## Results

| Matchup | P(reach claim ID 60+) | P(blueprint gets a 60+ decision, seat 1) | P(blueprint gets a 60+ decision, seat 2) |
|---|---:|---:|---:|
| Blueprint vs blueprint | 4.256% ± 0.083 pp | 2.326% ± 0.063 pp | 2.327% ± 0.063 pp |
| Responder seat 1, blueprint seat 2 | 6.395% ± 0.120 pp | — | 2.419% ± 0.079 pp |
| Blueprint seat 1, responder seat 2 | 6.877% ± 0.120 pp | 2.342% ± 0.075 pp | — |

Intervals are mean ± 1.96 standard errors, in percentage points. The full 69-bin terminal distribution, reach tail, and first eligible decision distribution are shown below. The exact values and standard errors for every bin are preserved in the JSON result.

## Figure

![Grouped bars show the terminal-claim distribution (top) and the blueprint's first decision at each eligible claim ID (bottom). The middle panel shows the probability of reaching each claim ID or higher. Dashed lines mark claim ID 60.](../../figures/cfr69_claim_reach_distribution_20261019.png)

The pale alternating bands and vertical rules mark the hand-category blocks: **Rank high 0–5**, **Pair 6–11**, **Two pair 12–26**, **Trips 27–32**, **Full house 33–62**, and **Quads 63–68**. The bar panels compare all three matchups at each claim ID; colors are identified in the bottom-panel legend. The bottom panel is zoomed to claim IDs 55–68 so the sparse resolver opportunities and the full-house/quads boundary are visible.

## What this says about late-only resolving

Under this blueprint self-play, a decision at claim ID 60+ is available to a given blueprint seat in only about 2.33% of games. Against the depth-one CALL responder, that seat-level opportunity is about 2.34–2.42%. The game reaches claim ID 60+ more often (4.26% in self-play and 6.40–6.88% with this responder) because some late decisions belong to the responder, and games may pass through several late claims before ending.

This makes late resolving a plausible targeted experiment, but it is unlikely to move the whole-game plateau substantially by itself unless those rare states carry unusually large strategic value. A useful next step is to run a resolver only on these reached late infosets and compare its paired whole-game value against the same pinned blueprint, while separately reporting the conditional value change inside the resolved region. The current experiment measures reach and opportunity; it does not measure a resolver’s improvement or give a guarantee against arbitrary opponents. The two responder arms also show seat asymmetry in how play reaches late claims, so both seats should remain in future evaluations.

## Reproduction and artifacts

- Runner: `scripts/measure_cfr69_claim_reach.py`
- Plotter: `scripts/plot_cfr69_claim_reach.py`
- Raw means and standard errors for all claim IDs: [`main100k.json`](../../../artifacts/cfr69_claim_reach_20261019/main100k.json)
- Figure: [`cfr69_claim_reach_distribution_20261019.png`](../../figures/cfr69_claim_reach_distribution_20261019.png)
- Seed: 604069; trajectories per matchup: 100,000; cutoff: 60; device: CUDA.
- Result-file SHA256: `84e3bcfd474865d5fa2378ed0f62782a8c059d2a9d027a1316dd40761a8d67cb`.

The replacement VM remains running by request. A first attempted low-cost VM rejected the existing SSH key and remains stopped rather than destroyed.
