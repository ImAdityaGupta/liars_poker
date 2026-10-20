# Expansion breadth, regret fitting and learning rate

## Purpose

The first 18-arm screen favors sustained expansion: at 500 iterations and roughly 100M own-claim edges, full/8/8 with LR 3e-4 scored about 0.389 against depth-one CALL, compared with 0.474 for full/30/15/2. This is early, single-seed evidence, not a conclusion about asymptotic exploitability.

This follow-up asks whether broader sustained expansion helps, whether expansion proportional to the remaining legal claims is preferable, and whether the full/8/8 recipe needs more regret fitting or a higher learning rate.

## Arms

All ten start from scratch, seed 17, on a separate RTX 5090. There are no transferred training checkpoints.

| Identifier | Own-claim expansion | Regret LR | Steps/player/iteration |
|---|---|---:|---:|
| N8Ref_L3 | full/8/8/... | 3e-4 | 24 |
| N12_L3 | full/12/12/... | 3e-4 | 24 |
| N16_L3 | full/16/16/... | 3e-4 | 24 |
| N24_L3 | full/24/24/... | 3e-4 | 24 |
| NP25_L3 | full, then 25% of remaining legal claims | 3e-4 | 24 |
| NP50_L3 | full, then 50% of remaining legal claims | 3e-4 | 24 |
| NFit48_L3 | full/8/8/... | 3e-4 | 48 |
| NFit96_L3 | full/8/8/... | 3e-4 | 96 |
| NLR6_L6 | full/8/8/... | 6e-4 | 24 |
| NLR10_L10 | full/8/8/... | 1e-3 | 24 |

The new reference checks reproducibility across hosts and operational changes; it is not a second seed. For fraction `f` and `m` legal claims, the budget after the first own decision is `min(m, max(2, ceil(f*m)))`. CALL is excluded from this count and always evaluated separately. The first own decision is fully expanded. The highest-regret claim is guaranteed within the budget; the remaining claims are sampled uniformly without replacement. Their inclusion probabilities feed the existing baseline correction without modification.

## Shared recipe

The game and trainer match the [18-arm screen](2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md): ranks 6, suits 4, hand size 4, six claim kinds, suit symmetry; cumulative conditional aggregate-then-clip targets, plain MSE; 2048x2048 regret networks; 1024x1024 average networks; no reach multiplier, no division by iteration and no call averaging.

Each iteration targets 200k sampled own-claim edges across both players. The controller adjusts total roots every five iterations, retaining the 1:4 player split. Wider trees therefore receive fewer roots. The target can be exceeded if even the minimum one/four-root allocation is too large; calibration and iteration logs reveal this rather than silently changing the experiment budget.

Regret fitting batches are 4096; online average fitting remains six steps/player with batch 1024. Regret and strategy capacities are 8M/player. Recursive Q256 uses the existing collection and fitting recipe. Traversal microbatch sizes are selected operationally after GPU checks; Q record collection retains its 128-root reference normalization.

## Execution and evaluation

Rotate through all ten arms in 500-iteration blocks, indefinitely until requested to pause. At each block boundary, fit O4 on a frozen strategy reservoir: warm Adam, weighted CE, 5000 steps/player, batch 16384, cosine LR 1e-3 to 1e-5. This does not modify the online average network. O4 runs on the trainer GPU; its time is excluded from measured training minutes but is real wall time.

Only O4 policies and metadata go to the existing A4000 evaluator. Its shared continuous depth-one CALL queue prioritizes new snapshots, first to 2000 and then 10000 games/seat; after coverage it keeps evaluating the least-covered policies. Unique arm identifiers prevent collisions with the original screen. Both publishers use distinct upload archives and isolated extraction staging.

The existing dashboard at **http://127.0.0.1:18783/** combines both screens. Select the new screen to see its ten curves, or all arms to compare. Training logs and small status files are mirrored incrementally to the original trainer with rsync. No replay or checkpoint files are mirrored or offloaded.

New trainer: Vast instance **55946349**, RTX 5090, approximately 63 GiB RAM, 24 allocated CPU cores, 150 GB disk, about **$0.6472/hour** including allocated storage at launch; bandwidth is billed separately. Run root: `artifacts/cfr69_expansion_fit_screen_20261014`. One compressed rolling checkpoint per arm stays on this trainer. Checkpoint writes/restores reserve disk headroom. Use `PAUSE` in this root for a graceful pause of this screen only.

## Interpretation

- Better fixed-12/16/24 results would favor broader sustained expansion at matched sampled edges, but also reflect different record counts, importance corrections and fitting exposure.
- Better percentage arms would favor allocating breadth by remaining action count rather than a fixed cap. They do not change sampling priorities.
- Better 48/96-step results would support a fitting bottleneck for full/8/8. They spend more optimizer compute, so also compare wall time, not just cumulative edges.
- Better higher-LR results would show that the early full/8/8 trajectory was conservative. Check later stability before recommending the higher rate generally.

Compare depth-one scores versus iterations, cumulative own-claim edges and time, together with roots, edges/root, regret rows and fitting costs. Confidence intervals measure evaluation sampling uncertainty only, not seed variability or the responder's gap to exact BR. One early snapshot is insufficient to establish a lower eventual floor.

## Results (scores as of 14 October, 23:28 UTC)

**More regret fitting gave the largest gain. Wider sustained expansion also
helped, up to about 12–16 claims.** At 1,000 iterations, about 198M sampled
own-claim edges, full/8/8 with 96 regret steps scores **0.254**. That is level
with the [first screen's](2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md)
best policy after 2.5× the edges (0.252 at 498M).

These are one-seed, early results from the fixed depth-one CALL responder:
lower bounds that show which recipes are ahead, not exact exploitability or a
floor. Full figures for both screens are in
[section 8 of the work-unit explainer](../../explainers/training_work_units_roots_edges_updates_and_fitting.md).

| Arm | Regret steps | LR | Edges per root | 500 iterations | 1,000 iterations | 95% interval at 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full/8/8 reference | 24 | 3e-4 | 231 | 0.376 | 0.306 | 0.301–0.310 |
| full/12/12 | 24 | 3e-4 | 348 | 0.323 | 0.272 | 0.268–0.277 |
| full/16/16 | 24 | 3e-4 | 494 | 0.316 | 0.273 | 0.269–0.278 |
| full/24/24 | 24 | 3e-4 | 773 | 0.321 | 0.281 | 0.277–0.286 |
| 25% of remaining claims | 24 | 3e-4 | 277 | 0.352 | 0.275 | 0.270–0.279 |
| 50% of remaining claims | 24 | 3e-4 | 710 | 0.318 | 0.279 | 0.274–0.283 |
| full/8/8 | 48 | 3e-4 | 244 | 0.341 | 0.275 | 0.270–0.280 |
| **full/8/8** | **96** | 3e-4 | 228 | 0.311 | **0.254** | 0.249–0.259 |
| full/8/8 | 24 | 6e-4 | 253 | 0.340 | 0.278 | 0.274–0.282 |
| full/8/8 | 24 | 1e-3 | 252 | 0.344 | 0.302 | 0.253–0.351, few games yet |

Edges per root is the window ending at 1,000 iterations.

![Depth-one CALL score against cumulative edges for every scored snapshot; the right panel is this screen](../../figures/natural_units_69_screens_trajectories.png)

The right panel highlights this screen. Every first-screen arm is in grey
behind it, so the comparison is at equal cumulative edges.

### What the results say

1. **Fitting effort: 96 < 48 < 24 steps, well outside scoring noise,** at
   equal iterations and edges. This supports the view that the full/8/8 recipe
   was under-fitted early. It is **not** a wall-time comparison: 96 steps
   makes an iteration about 1.9× as long (see the cost figure below). Longer
   fits also shift when the time-based Q refits happen. The 18-claim fit-step
   study did not find a lasting gain from more steps, so the next 500
   iterations matter before 96 steps becomes a default.
2. **Wider sustained expansion helps up to 12–16 claims.** full/12/12 and
   full/16/16 beat the full/8/8 reference by about 0.03; full/24/24 adds
   nothing more so far. Expanding a share of the remaining legal claims
   (25% or 50%) does about as well as a fixed cap of similar breadth.
3. **A moderately higher LR helps; 1e-3 is unclear.** At 1,000 iterations,
   6e-4 (0.278) beats the 3e-4 reference (0.306). 1e-3 led at 500 iterations
   but now reads 0.302, with too few games scored for a ranking. Its
   regret-fit movement ratio is about 0.5, like the wider and longer-fitted
   arms, against about 0.43 for the reference. It is premature to pick a
   higher constant LR.
4. **The duplicated reference reproduces quality, not throughput.** It scored
   0.306 against 0.307 for the same recipe on the first trainer. But it needed
   25.66 measured minutes for 1,000 iterations, against 6.12 there. At
   iteration 1,000, with the same batch of 512 and about 194k edges:

   | Component | First 5090 | Second 5090 |
   | --- | ---: | ---: |
   | Traversal | 0.179 s | 0.660 s |
   | Regret fit | 0.117 s | 0.316 s |
   | Strategy fit | 0.042 s | 0.047 s |

   That gap matters for cost and for time-based Q refits. It is not caused by
   O4 or evaluation, which are off the measured path. The microbatch and
   Q-row settings changed during the screen, so don't attribute it to the GPU
   without a matched profile.
5. **More steps are not just "seeing more rows".** At 24 steps each player
   already draws 98,304 rows per update, with replacement. The reference has
   about 800–900 roots per update and tens of regret records per root. Extra
   steps may track the moving targets better, but they cannot remove the
   targets' Monte Carlo noise. As a fitting-intensity measure, 24/48/96 steps
   are about 1/2/4 optimizer row draws per sampled edge.

### Breadth and quality together

![Depth-one CALL score against window edges per root, every arm joined over training](../../figures/natural_units_69_screens_breadth_trajectories.png)

The wide arms sit lowest at 350–800 edges per root. The 48- and 96-step arms
get as low or lower at about 230–245, through more fitting rather than more
breadth.

### Cost per iteration

![Median time per iteration split into traversal, regret fit and online strategy fit, for every arm](../../figures/natural_units_69_screens_iteration_time.png)

On this trainer, 24-step arms take 1.03–1.24 s per iteration, except
full/24/24 at 2.07 s. Its broad trees need a traversal batch of 32, so
traversal is 81% of its time. More fit steps raise the regret-fit time from
about 0.32 s to 0.58 s (48 steps) and 1.08 s (96 steps).

Block boundaries add about 220 s of O4 and about 140 s of checkpointing and
arm switching per 500 iterations. That is 26–41% of this trainer's wall time.
Counting them, 96 steps costs about 1.5× the reference's wall time per
iteration, against 1.9× in training time alone.

### Next decision

Compare quality against **both** sampled edges and full wall time on this
trainer, including O4, Q fitting and evaluator latency. Then test a Q-guided
selection rule at a fixed sustained budget of 8–16 claims, rather than
widening the cap again.

## Validation and launch

Implementation adds a checkpointed minimum claim count for fractional sampling, per-arm regret steps and a configurable recipe list. Fixed-cap defaults and the original screen remain unchanged. CPU tests cover fractional budgets, guaranteed top claims, exact inclusion probabilities, full-first behavior, distinct launch commands, evaluator discovery and merged dashboard data.

The final focused test suite passed 41 tests. The deployed dashboard was checked locally: 28 registered arms, live rows from the second trainer, and the original rotation still active. Production reference logs confirmed the edge controller approaching 200k edges/update with finite losses.

All ten arms passed GPU iterations using their actual 24/48/96 regret-step settings and full replay capacities, with one/four roots and microbatch one. Peak allocated memory was 10.02–10.18 GiB. These tiny checks establish functionality, not maximum safe microbatch sizes or steady-state throughput. Conservative production microbatches start at 128 for full/8/8 arms, 32 for fixed-12 and fraction-25, 16 for fixed-16, and five for fixed-24 and fraction-50. Q collection retains the existing reference-group rule; its rounded per-microbatch budget is another comparison detail when microbatches are very small.

The fractional checkpoint restored at iteration one with fraction 0.25 and floor two intact. A two-step O4 refit published a valid policy without changing the online average weights. That policy transferred successfully to an isolated evaluator smoke root and completed four depth-one games per seat with finite results; it does not enter the production comparison.

Calibration data: [GPU checks](../../data/cfr69_expansion_fit_pilot_20261014.json). The original priority-sampling validator rejected fractions despite the traversal supporting them; it was extended to accept fraction-based priority sampling and retested before launch.

Launched 14 October at approximately 15:29 UTC. Both trainers and the evaluator remained running. The dashboard has separate screen and LR filters so 28 curves do not have to share one legend.

### Traversal microbatch adjustment

The second trainer was paused after its fixed-16 arm reached iteration 475. GPU sweeps used frozen trained regret and Q weights, plus a cold-policy stress case. Each candidate traversed the same root counts with its own microbatch size; no benchmark state was written back to a training checkpoint. The first sweep showed that simply increasing a microbatch sharply reduced Q training rows, so the final sweep raised the per-layer Q record cap to keep row counts roughly comparable.

| Expansion | Batch before → after | Q cap after | Trained-proxy traversal seconds before → after | Cold peak GPU GiB after |
|---|---:|---:|---:|---:|
| full/8/8, all fitting/LR variants | 128 → 512 | 128 | 1.37 → 0.64 | 12.1 |
| full/12/12 | 32 → 256 | 512 | 3.14 → 0.65 | 15.7 |
| full/16/16 | 16 → 128 | 1024 | 4.31 → 0.81 | 19.9 |
| full/24/24 | 5 → 32 | 820 | 6.32 → 1.36 | 21.6 |
| 25% of remaining claims | 32 → 512 | 512 | 2.68 → 0.46 | 10.8 |
| 50% of remaining claims | 5 → 64 | 1639 | 6.07 → 0.81 | 15.4 |

The cold stress case used 64/256 roots and the trained proxy used each arm's measured roots when available. The proxy used the fixed-16 arm's saved weights for broad expansion and the full/8/8 arm's saved weights for narrower expansion; it was not a full training-iteration benchmark. Full/24/24 at batch 64 ran out of GPU memory under cold stress, so it stays at 32. Fixed-16 at 256 and fraction-50 at 256 benchmarked faster, but 128 and 64 leave more headroom and limit changes in Q sampling. All selected cold peaks are below 22 GiB of the 32 GiB GPU.

The Q row counts in the trained-proxy sweep changed by roughly +3% to +37% across the selected settings. Raising the cap keeps the Q data scale similar but does not make the random traversal identical, so comparisons spanning this pause must account for the operational change. The benchmark measured traversal only; fitting, O4 and checkpoint time are unchanged. [Narrow sweep](../../data/cfr69_fit_microbatch_narrow_20261014.json), [broad sweep with Q caps](../../data/cfr69_fit_microbatch_broad_q_20261014.json), [initial broad sweep](../../data/cfr69_fit_microbatch_broad_20261014.json), [batch overrides](../../data/cfr69_fit_traversal_batches_20261014.json), [Q caps](../../data/cfr69_fit_q_record_limits_20261014.json).

The second trainer resumed from its saved fixed-16 checkpoint at iteration 478. In production, iterations 455–475 averaged 4.98 seconds at batch 16; iterations 480–499 averaged 1.28 seconds at batch 128, with approximately 410 roots, 200k sampled claim edges and 14k regret rows per iteration in both windows. Traversal fell from 4.62 to 0.92 seconds; regret and strategy fitting together stayed at about 0.36 seconds. That is a 3.9× iteration speedup driven by roughly 5× faster traversal. Each call runs a sequential forward and backward tree pass and synchronizes several GPU counts, so the larger batch amortizes that per-call work over more edges. The fixed-16 arm completed its 500-iteration O4 snapshot and the scheduler advanced to full/24/24 at batch 32. The other arms' realized end-to-end speed and learning curves still need observation as the rotation reaches them.
