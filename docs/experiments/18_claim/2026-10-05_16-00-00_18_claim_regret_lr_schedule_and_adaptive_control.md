# 18-claim: regret learning-rate schedule and adaptive step-size control

**Status: proposed (5 October 2026), for review.** Builds on the [regret-fit probe](2026-10-05_11-20-00_18_claim_regret_fit_probe.md) and the [C continuation forks](2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md). If adopted, test 2 replaces the learning-rate arms (L½, L1) of the [regret-network ablations](2026-10-05_06-00-00_18_claim_regret_network_ablations.md).

## Summary

- **Problem.** Late in training, one regret fit at the current settings (24 Adam steps at `1e-3`) moves the network's outputs two to seven times further than the targets ask. That moves both players' policies **away** from the ideal update. A lower learning rate fixes this at iteration 14,500, but we only know the right rate at that one point.
- **Best guess so far.** About `1e-3` for the first 1,000–2,000 iterations, decaying roughly like 1/t to about `1e-4` by iteration 15,000, with a floor of `3e-5`. Keep 24 steps and batch 1,024, and use the same rate for both players.
- **Better: an adaptive controller.** Each iteration, measure how far the targets want the outputs to move, and how far the fit actually moved them. Adjust the learning rate to keep the ratio in a band fixed from data. It uses only the regret buffer and two forward passes, so it **works unchanged at 30 claims**, where a schedule calibrated in 18-claim iterations would not transfer.
- **Two tests.**
  - **Test 1 (calibration, cheap):** a fresh run of O's recipe with light checkpoints across training, probed at each. It gives the best learning rate and the needed change as functions of iteration, and the controller's target band.
  - **Test 2 (decisive):** from-scratch runs comparing constant `1e-3`, the fitted schedule and the controller, by exploitability per seat and slope against samples.

## Background

**The probe**, at arm O's checkpoint at iteration 14,500 (K=12,032), refit one iteration's targets from the same starting state with different learning rates and steps. The **signed share** measures whether a fit moves the policy towards the update a perfect table would make in expectation: 1 is perfect, 0 is no progress, negative is away. It was validated against sampled increments (correlation 0.997 or higher).
- The current recipe moves both players away, at visited and unvisited sets.
- At `1e-4` and below, player 1 closes a third to a half of the way at unvisited sets, which a table cannot do.
- Player 2 moves away at unvisited sets in every setting, least at low rates with few steps.

**The forks** continue C from iteration 20,000 at `1e-4` against `1e-3`. At the first snapshot (20,500), the current policy's player-2 component was 8.9 × 10⁻³ against 16.0 × 10⁻³, below anything C showed over its last five snapshots. It is one snapshot so far.

## The adaptive step size

### What is measured

Each iteration, per player, on the **unique sets visited this iteration** (from the regret buffer):
- Y: the aggregated, clipped targets, exactly what a table would store;
- N₀: the network's outputs before the fit, from one forward pass;
- N₁: the outputs after the fit, from a second forward pass.

All quantities are pooled over sets, weighted by visits, and divided by Σ|Y|:

| Quantity | Formula | Meaning |
| --- | --- | --- |
| **Needed change** n | Σ\|Y − N₀\| / Σ\|Y\| | How far the outputs must move to land on the targets: 0.38% at iteration 14,500 |
| **Movement** m | Σ\|N₁ − N₀\| / Σ\|Y\| | How far the fit actually moved them |
| **Error** e | Σ\|N₁ − Y\| / Σ\|Y\| | How far they still are after the fit |

How to read them:
- **perfect fit:** m = n and e = 0;
- **noise-dominated fit:** m much larger than n, and often e larger than n. It moved a lot, mostly in wrong directions;
- **under-fit:** m much smaller than n, and e close to n.

### The controller

Per player, compute r = m / n after each fit, smoothed over a few iterations.
- If r is above the band, or e > n (the fit made things worse): multiply the learning rate by about 0.8.
- If r is below the band: multiply it by about 1.1.
- Keep it within `1e-5` to `1e-3`, starting at `1e-3`.

### Where the band comes from

The probe already gives m/n alongside the signed shares, at iteration 14,500 with 24 steps:

| Learning rate | P1: m/n | P1 share visited / unvisited | P2: m/n | P2 share visited / unvisited |
| ---: | ---: | --- | ---: | --- |
| `1e-3` | 1.42 | −0.29 / −0.15 | 1.33 | −0.15 / −1.17 |
| `3e-4` | 0.94 | +0.14 / +0.44 | 0.98 | +0.05 / −0.49 |
| `1e-4` | 0.78 | +0.23 / +0.33 | 0.88 | +0.07 / −0.26 |
| `3e-5` | 0.62 | +0.23 / +0.35 | 0.74 | +0.05 / −0.25 |

The good settings **move somewhat less than the targets ask, about 0.75–0.9×**, and the bad ones more. The provisional band is **0.7–0.95**: damp each update a little rather than chasing noisy targets in full. Test 1 checks whether this band holds across training.

### What it doesn't see, and a guard

The controller measures fit quality only at visited sets. **Drift at unvisited sets**, which was player 2's problem, is invisible to it.
- At 30 claims we cannot tell good drift from bad without exact values.
- We can measure its **size** on a fixed sample of sets not visited this iteration, relative to n, and cap it.
- At 18 claims the harmful drift grew with both learning rate and steps, so a cap on size is a plausible guard. Test 1 checks whether the size of the drift tracks the signed harm.

### Why it transfers to 30 claims

- n, m and e use only the regret buffer and two forward passes over the iteration's unique visited sets. No full tree and no exact advantages; the cost is negligible next to traversal.
- It adapts to whatever drives the right step size there: K, rows per set, how fast regrets grow, and differences between the players.

## Test 1: calibration across training

**Goal.** Learn how the right step size and the needed change evolve from early to late training, and fix the controller's band from data rather than a single checkpoint.

**Run.**
- A fresh run of **arm O's recipe** with constant `1e-3`: seed 17, K ramped by iteration from 512 to 16,384 over 20,000 iterations, call averaging, 8M reservoirs and O4.
- **Light checkpoints** at iterations 250, 500, 1,000, 2,000, 4,000, 8,000, 12,000, 16,000 and 20,000. Each holds only the regret networks, their Adam states, the iteration and the scheduled K: a few tens of MB. The probe does not need the reservoirs.
- **If run to 20,000, it doubles as a replicate of O,** giving the run-to-run noise estimate test 2 needs.

**Probe** at each light checkpoint, on CPU and in parallel ([`probe_cfr_plus_18_regret_fit_steps.py`](../../../scripts/probe_cfr_plus_18_regret_fit_steps.py)):
- the signed probe at the checkpoint's own K;
- learning rates `1e-3`, `3e-4`, `1e-4`, `3e-5` and `1e-5`, with 24 steps and two fit seeds;
- recording n, m, e, the signed shares at visited and unvisited sets, and the size of the unvisited drift.

**Outputs:**
1. **The best learning rate as a function of t, per player.** Is it really `1e-3` early, where does it start falling, and how fast: 1/t, 1/√t, or not a power law?
2. **The needed change n(t).** If it falls like 1/√t (stored regrets growing like √t, as the N/T diagnostics hint) or like 1/t, that is the decay a schedule should follow.
3. **The m/n band at the best learning rate.** Constant at about 0.7–0.95 throughout would confirm a fixed target for the controller. If it drifts, the band has to change over training.
4. **Whether the size of the unvisited drift tracks the signed harm.** This decides whether a size cap is meaningful at 30 claims.

**Cost.** About 9–10 GPU hours to run to 20,000, or about 1.5 hours to 8,000 using O's existing probe for the late point. Then about 3 CPU hours of probes, in parallel. Negligible disk.

**Caveat.** Every probe starts from a state trained at `1e-3`. A run trained at a lower rate would be in a different state by iteration 15,000. That is fine for finding the shape, and it is why test 2 is needed.

## Test 2: the decisive comparison

**Arms**, all on arm O's recipe from scratch, 20,000 iterations, same seed and K ramp:

| Arm | Regret learning rate |
| --- | --- |
| **O** | Constant `1e-3`. It already exists, and test 1's run is a replicate. |
| **Sch** | The schedule fitted in test 1. If test 1 agrees with it, use L1: 1e-3 × min(1, 1,000 / t), floored at `3e-5`. |
| **A** | The adaptive controller, with the band from test 1, per player, and the unvisited-drift cap if test 1 supports it |

Add L½ (1e-3 × min(1, (1,000 / t)^½)) as a third arm only if test 1 cannot separate the two decay shapes.

**Measurements:**
- O4, online and current exploitability **split by seat**, every 500 iterations;
- **slopes against cumulative roots** over 10–40M and 40–100M;
- the signed measure at snapshots (exact advantages from one full-tree pass, about 5 s per player);
- per iteration, per player: the learning rate used, n, m, e and the unvisited-drift size;
- for arm A, the learning-rate trajectory it settles on, which can then be compared with test 1's best rate.

**Decision point at iteration 10,000** (about 45M roots per player). Stop an arm that is within ±10% of O over the last four snapshots and whose slope over 10–40M roots is not steeper. Continue the others to 20,000.

**What success looks like:**
- the slope over 40–100M roots steepens from O's roughly −0.32 towards the tables' roughly −0.58;
- **no late rise in player 2's contribution** (the "first-player contribution" on the dashboard);
- player 1 at least as good as in O.

| Outcome | Consequence |
| --- | --- |
| A ≈ Sch, both better than O | Use the controller at 30 claims, since it needs no recalibration there |
| Sch better than A | Keep the schedule; recalibrate the band, or use the controller only as a guard (lower the rate if r leaves the band) |
| Neither beats O | The step size is not the limit over a full run. Move on to W and R in the regret-network ablations, and to player-2 data and inputs. |
| Player 1 improves, player 2 still rises late | Per-player learning rates or the drift cap; player 2's data and inputs (arm P, features) |

**Cost.** About 4 hours to the decision point and 9–10 hours in total, with up to three arms on the GPU. Disk is 3 GB per arm with today's checkpoints, or about 0.75 GB with packed reservoirs, which is recommended before this runs.

## At 30 claims

- **The controller transfers as is.** The signed probe cannot run there (no full tree), but n, m, e and the unvisited-drift size can all be logged, to check they stay in the band.
- **The decisive comparison** would be precise depth-2 best-response scores of the controller against constant `1e-3`, paired as in the earlier 30-claim screens.

## Implementation notes for Codex

- **Light checkpoints (test 1).** A runner option that saves `{regret_nets, regret_optimizers, iteration, scheduled K, roots}` at a list of iterations. The probe already loads trainers from full checkpoints; add a loader for light ones that builds the trainer without reservoirs.
- **Learning rate.** Set it on the **regret optimizers' parameter groups** every iteration. The strategy optimizers stay at `1e-3`. Log both rates.
- **Schedule (Sch):** `constant`, `inverse` or `inverse_sqrt`, with base, start iteration and floor.
- **Controller (A).**
  - Per player, keep lr and a smoothed r.
  - After each regret fit, compute n, m and e on the unique visited sets. The unique sets are already computed for aggregation, so this costs two forward passes.
  - Update lr multiplicatively within its bounds.
  - Log n, m, e, r and lr every iteration.
  - **Drift cap, if enabled:** keep a fixed sample of 4,096 sets per player, drawn from earlier iterations' visits, and measure their output change on the subset not visited this iteration. If its size exceeds a set multiple of n, apply the down-step.
- **Signed measure at snapshots:** reuse `exact_advantage`, `dense_raw_regrets` and the share computation from the probe script. Payoffs are in ±1 units, and chance weights include hand-type multiplicities.
- **Packed reservoirs in checkpoints**, if not already done: about 47 bytes per record instead of 187.
