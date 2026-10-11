# Experiment index (September–October 2026)

**Running (10 October):** [Recursive Q at opponent nodes](30_claim/2026-10-10_00-40-00_30_claim_recursive_q_baseline.md) compares matched 30-claim training forks from a new common prefix. Policy evaluation is pending.

**Exact 30-claim result (9 October):** [Streaming exact best response](30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md) measured the selected 1,110-minute 5090 fork policy at **0.017200 exact exploitability**. Its earlier depth-2 estimate was 0.012447 ± 0.002847 (95% Monte Carlo half-width). The point gap is about 0.00475; the other 30-claim policies still have only depth-2 scores.

**New CPU-only 30-claim pilot (8 October):** [Can a few opponent hands approximate call averaging?](30_claim/2026-10-08_15-20-00_30_claim_call_value_hand_sampling.md) tests exact versus sampled call values on saved 120m and 1110m policies. Claim-stratified sampling helps on common shallow histories, but fails on deliberately deep histories; selective exact averaging at early call opportunities is the next trainer-level test.

**Planned (8 October):** [Partial opponent and traverser action expansion](18_claim/2026-10-08_16-00-00_partial_action_expansion.md) proposes an exactly evaluated 18-claim test of spending branches on both players, with a learned action-value baseline as a separate follow-up. No results yet.

One place to see every experiment in this folder: what it tested, what it found, and whether it still matters. Each entry links to its full report. Background notes and proposals are indexed separately in the [explainers index](../explainers/README.md). **Updated 8 October 2026.** Where a report lags its run, the number here came from the VM and is marked *(VM)*. For the best policy on every spec, see [best policies by spec](../explainers/best_policies_by_spec.md). For the current recipe and the 30-claim plan, see [what moved the neural recipe](../explainers/neural_recipe_lessons_and_30_claim_plan.md). The [docs front page](../README.md) links all of these.

Reports live in two folders: [`18_claim/`](18_claim/), which includes the five earliest six-claim toy-game reports, and [`30_claim/`](30_claim/).

## How to read the numbers

- **Exploitability** is exact (exact best response) unless marked otherwise. It is the first-seat best-response win probability plus the second-seat one, minus one. Lower is better; 0 is an equilibrium.
- **Almost every run is one seed.** Single snapshots scatter by about ±15%. Trust consistent trends across several snapshots, not single points.
- **Important caveat for older neural results.** Until 1 October, every *neural-average* number was computed by the **online average network**. That network turned out to be about **5× more exploitable** than the exact average of the same training trajectory (see Phase 5). So those older numbers mostly measure the averager, not regret learning, and **comparisons between regret recipes made through it are weak**. They are marked "online average" below.
- "Table" or "tabular" means regrets stored exactly per information set (no regret network). "Exact average" means the true own-reach-weighted linear average, accumulated exactly.
- The game is the **18-claim** spec (`r4_s4_h2`, RankHigh/Pair/TwoPair/Trips, suit symmetry) unless stated. The first five experiments use a six-claim toy game.
- **Reference point:** exact full-tree CFR+ reaches 0.00197 at 10,350 iterations (January 2026 benchmark). The [exact reference comparison](../explainers/claim_exact_reference_comparison.md) puts it on the same axes as our best sampled and neural runs.

## What we currently believe

| # | Finding | Confidence | Key evidence |
| --- | --- | --- | --- |
| 1 | **Cumulative regret targets beat normalized `/t` targets** for neural regrets. | High | Cumulative regret scale; table forks |
| 2 | **Average sampled targets before clipping** (aggregate then clip) rather than clipping each sample. The 1.5× positive-entry loss weight makes no difference. | High at 18 claims | Clip-order runs; target factorial; clip-on-read and plain-MSE study |
| 3 | **Use the conditional update; no reach factor.** Reach-weighted (N/K) neural targets failed. In tables reach weighting helped modestly, but it **is not being pursued**: at 30 claims most sets are visited at most once per iteration, so visit counts say almost nothing about reach. Sampled conditional tables beat exact full-tree CFR+ per iteration early (about 2× at 1k) but have a shallower late slope. | High | Tabular bridge; cumulative regret scale; exact reference comparison |
| 4 | **Average with an online network plus O4 refits, and use a large reservoir.** The online network alone was about 5× worse than exact. O4 (warm, 5k steps, batch 16,384, cosine) removes most of that. A fresh refit fails in long runs (2.30× exact at 31.5k iterations): the warm start carries information the reservoir has evicted. With **8M records per player, O4 matches exact averaging** by samples. | High | Average-fit studies; long-run check; Part B O4 follow-up |
| 5 | **Samples, not iterations, set the result, and K should ramp up and never decrease.** With tables, constant K from 256 to 16,384 agree within about 15% at matched roots (about roots^−0.55). Lowering K late hurts within a few hundred iterations. A rising K is best per root. Compare runs with different K schedules **by cumulative roots**, not by iteration. | High | Part B and continuation; O4 follow-up |
| 6 | **The regret network's step size was the main reason it trailed the table.** CFR+ regrets accumulate, so each iteration's update shrinks relative to the stored value (about 0.25% at iteration 13,000). A fixed-rate fit (24 Adam steps at `1e-3`) moves the outputs two to seven times further than that, mostly in wrong directions. **Decaying the regret learning rate from iteration 1,000** (1/t, floored at `1e-4`) puts the network level with the best table run per sample so far (within about 8% at 36M roots; previously about 3× behind by 100M). Earlier evidence that "a lower learning rate is worse" came from a *constant* `3e-4` from the start (Part C); `1e-3` is right early. A sudden late drop (C+lo) helped the iterates but hurt the average. | High so far; arms still running | Regret-fit probe; O_sqrt/O_inverse; C forks |
| 7 | **Bootstrapped regret targets are fine; the network's capacity at visited sets is fine.** Teacher forcing to the true table was worse (N/T). Distillation with policy targets matched every frequently visited set exactly. | High | N/T; distillation |
| 8 | **Discounting and quadratic averaging don't matter here; keep CFR+ with linear averaging.** All variants are within about 9% of linear CFR+ at matched iterations. Vanilla CFR diverges on our conditional-mean increments. | Medium | Tabular discounting, exact-average rerun |
| 9 | **Clip on read is worse than aggregate then clip at 18 claims**, where most rows are repeat visits; so is the hybrid. It may matter at 30+ claims, where single visits dominate. | Medium | Clip-on-read and plain-MSE study |
| 10 | **Exact call averaging removes target noise.** Scoring each call by its exact expectation over the opponent's hands (unbiased) gives about 0.6–0.7× per iteration early. Its benefit fades as visits per set grow, and costs about 1.3× per iteration at 18 claims. It should matter more at 30 claims (2.6–4.5 rows per set). | Medium–high | Neural recipe ablations (arm O) |
| 11 | **Player 2 is the weak seat late, and rebalancing roots helps, but less once the decay is in.** Player 1's traversals produce about 5× the regret records. Giving player 2 more roots at equal traversal work (arm P) gives 0.75–0.85× C late, mostly in player 2's strategy, though player 2 still rose late. On top of the decay (O_inverse_P) the gain is about 0.9×, all in player 1's strategy. The probe shows player 2's network generalising badly to unvisited sets. | Medium | Neural recipe ablations (arm P); regret-fit probe |
| 12 | **Claim-probability input features help little at 18 claims** (about 0.92–0.95× late). They may matter more where generalisation dominates. | Low | Neural recipe ablations (arm F) |
| 13 | **Evaluate with depth-limited expectimax using exact beliefs.** Depth 3 recovers 99–100% of exact at 18 claims, and depth 2 92–100%. At 30 claims, depth 3 ≈ depth 2 under the current leaf rule. The fitted-return responder finds nothing near equilibrium. | High at 18 claims | Approximate BR calibration; precise 30-claim screens |

## Phase 1: diagnosing the update on a six-claim toy game (27–28 September)

**[Sampled regret targets](18_claim/2026-09-27_23-28-05_cfr_plus_sampled_targets_cpu.md)**
- *What:* checked whether the traverser estimates action values correctly, and whether clipping each noisy sample biases regret targets.
- *Found:* pre-clip root values were unbiased. Clipping each sample inflated targets (mean 0.347 against 0.144 exact). In a tabular model, aggregating before clipping halved exploitability (0.016 against 0.032 at 200 iterations).

**[Exact shadow ledger](18_claim/2026-09-27_23-58-30_cfr_plus_shadow_neural_cpu.md)**
- *What:* ran an independent exact ledger alongside a neural run, to separate average-network error from regret error.
- *Found:* the learned average was about 11% worse than the exact average of the policies actually played, by 300 iterations. Root regret targets were biased upwards.

**[Neural clip order](18_claim/2026-09-28_01-04-50_cfr_plus_neural_clip_order_cpu.md)** and **[its longer run](18_claim/2026-09-28_01-17-33_cfr_plus_neural_clip_order_long_cpu.md)**
- *What:* put aggregate-then-clip into the real neural trainer.
- *Found:* about 44–48% less exploitable, persisting to 800 iterations (0.018 against 0.034).

**[Depth target audit](18_claim/2026-09-28_01-47-35_cfr_plus_neural_depth_target_audit_cpu.md)**
- *What:* compared neural targets with exact targets at every depth, not just the root.
- *Found:* aggregation reduced target error at most depths, though not uniformly. Deep information sets had too little data to judge.

## Phase 2: aggregation and traversal count at 18 claims (28 September; online average)

**[18-claim target order](18_claim/2026-09-28_02-34-03_cfr_plus_18_claim_target_order_cpu.md)**
- *What:* aggregate-then-clip against clip-each on the 18-claim game, 75 minutes each, then aggregate alone extended to 105 minutes.
- *Found:* aggregate was better at every snapshot (0.035 against 0.042 at 75 minutes), then flattened near 0.035.

**[Target × traversal factorial](18_claim/2026-09-28_13-29-00_18_claim_target_sampling_factorial.md)**
- *What:* {clip-each, aggregate} × {1,024, 4,096 roots} × 2 seeds, 330 minutes each, normalized units.
- *Found:* aggregate won 86 of 88 matched comparisons, about 20% lower at the end. No stable time-matched winner between root counts. Late progress stalled around 0.02–0.03 (online average).

## Phase 3: reach, units and where the neural loop loses ground (29 September)

**[Tabular bridge](18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md)**
- *What:* six tabular arms with an exact average, varying how reach (`q`) and the conditional advantage (`g`) are estimated. No networks.
- *Found:* at 300 minutes, exact 0.0114, sampled reach 0.0117, **ignoring reach 0.0367 (3.2× worse)**, sampled value 0.0135, sampled both 0.0075, conditional only 0.0108. Sampling is not what creates the neural plateau; reach matters.

**[Low-root tabular bridge](18_claim/2026-09-29_12-57-52_18_claim_low_root_tabular_bridge.md)**
- *What:* the bridge's sample-both and conditional arms at 128, 256 and 512 roots.
- *Found:* fewer roots were clearly worse and barely faster. Iteration time is dominated by full-table sweeps, not sampling.

**[Cumulative regret and sampled reach](18_claim/2026-09-29_11-14-31_18_claim_cumulative_regret_scale.md)**
- *What:* removed `/t` (cumulative units), with and without an N/K reach multiplier.
- *Found:* **N/K failed badly** (0.46–0.56). **Cumulative conditional beat normalized** (0.0086 at 240 minutes against about 0.027). It was extended to 1,200 minutes, about 0.0065 at the end (online average).

**[Visit-count multiplier (N)](18_claim/2026-09-29_19-54-06_18_claim_cumulative_visit_count.md)**
- *What:* cumulative targets multiplied by visit count N instead of N/K.
- *Found:* learned, but worse than conditional (0.0125 at 600 minutes). Reach-style multipliers don't help neural targets.

**[Late-checkpoint update audit](18_claim/2026-09-29_13-47-16_18_claim_late_checkpoint_update_audit.md)**
- *What:* one regret update at two 330-minute checkpoints, comparing the old, exact-target, sampled-target and fitted-network policies.
- *Found:* fitting error exceeded sampling error, but inconsistently between seeds. Not conclusive alone.

**[O/E/S/N audit and tabular regret fork](18_claim/2026-09-29_14-30-00_18_claim_oens_longitudinal_and_regret_table_fork.md)**
- *What:* a seed-31 normalized run with repeated one-step audits; an exact-`g` rescue; then a fork replacing the regret network with a table at 300 minutes.
- *Found:* the normalized run plateaued at 0.02–0.026, and audit distances didn't track the plateau. Exact-`g` was too slow to judge. **The table fork improved 0.0222 → best 0.0024** (final 0.0044 at 70.8k iterations), implicating the neural regret loop.

## Phase 4: fitting, clipping and discounting (30 September)

**[Regret fit-steps sweep](18_claim/2026-09-30_00-55-10_18_claim_regret_fit_steps_sweep.md)**
- *What:* GPU forks from a 645-minute cumulative checkpoint with 24, 96 and 384 regret fit steps, plus a tabular fork from the same checkpoint.
- *Found:* no gain from more steps up to 23.7k–36.5k iterations (online average). The **same-source table reached 0.0035 at 72k**, but its gains came after about 40k iterations, so **the sweep was too short to conclude**. The GPU was about 8× faster than CPU per iteration.

**[Clip on read, hybrid and aggregate-then-clip with plain MSE](18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md)**
- *What:* three regret-target constructions with plain MSE against the 1.5×-weighted aggregate-then-clip reference, 4,096 roots: clip on read (per-visit signed targets, 330 minutes), the hybrid (group mean left signed, clip on read, 600 minutes) and aggregate-then-clip (600 minutes).
- *Found:* **plain-MSE aggregate-then-clip matches the weighted run** within about 10% per iteration, so the positive weight is unnecessary. The hybrid is 1.3–1.7× worse throughout; clip on read is about 1.2× worse and stalls after about 6k iterations. All averaged with the online average network.

**[Tabular discounting](18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md)**
- *What:* tabular regrets with a neural average, 4,096 roots: CFR, CFR+ (linear and quadratic average), DCFR+, DCFR exact and visited-only.
- *First screen:* at about 45-50k iterations, the online averages were E 0.0039, A 0.0043, B 0.0050, C 0.0051, D 0.0056 (VM). Vanilla CFR reached about 0.22. These values did not distinguish the rules because the online neural average was too noisy.
- *Exact-average rerun:* all five new arms completed 540 minutes. E (visited-only DCFR) finished at 0.001303, D at 0.001374, C at 0.001433, B at 0.001471; V worsened to 0.1775. Existing control A finished at 0.001264 and was better by equal time, while D and E were about 4-9% better than A's interpolated curve at matched iterations. These are one-seed leads, not a settled DCFR ranking.

**[Offline average fitting](18_claim/2026-09-30_21-47-00_18_claim_offline_average_fitting.md)**
- *What:* on `exact4096` checkpoints, compared the exact average, the online neural average and refits of the online network.
- *Found:* **the exact average was 4.6–5.7× less exploitable** than the online average from the same trajectory. More steps of the online recipe did not help.

**[Batched bridge controls](18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md)** (reported in the discounting note)
- *What:* the missing cells of an {exact, neural average} × {1,024, 4,096 roots} grid, all with tabular regrets.
- *Found:* **exact average, 4,096 roots: 0.0013 at 17.9k iterations**, better than exact CFR+ per iteration early but with a shallower late slope (see the [exact reference comparison](../explainers/claim_exact_reference_comparison.md)). This run is arm A of the discounting rerun. Exact average at 1,024 roots was about 3× worse. Under the neural average, the root counts were indistinguishable (`neural1024`: 0.0047 at 163k).

## Phase 5: fixing the average and testing the regret network (1 October)

**[Average fit: optimizer and objective](18_claim/2026-10-01_00-58-40_18_claim_average_fit_optimizer_and_objective.md)**
- *What:* refit recipes on three frozen checkpoints: learning-rate schedule, batch size, cross-entropy vs MSE, warm vs fresh.
- *Found:* **O4 (cosine 1e-3 → 1e-5, batch 16,384, 5k steps, warm)** reached 0.0058 / 0.0046 / 0.0032 against exact 0.0052 / 0.0044 / 0.0028, removing about 97–99% of the excess. MSE was not better. Fresh 20k was close.

**[Neural CFR+ with O4 refits (CPU)](18_claim/2026-10-01_07-56-40_18_claim_neural_o4_refit_cpu.md)**
- *What:* full neural runs (cumulative, aggregate, plain MSE) at 1,024 and 4,096 roots, with an O4 refit every 15 minutes.
- *Found (600 minutes):* **4,096 roots: refit 0.0032 at 11.9k iterations** (online 0.0098). **1,024 roots: refit 0.0046 at 22.6k, rising to 0.0060 by 31k.** About 2× tabular plus exact at matched iterations. The report frames the four runs as a regret-storage × roots 2×2.
- *Continuation to 1,140 minutes:* the 4,096-root refit bottomed at **0.0029 (15.2k iterations)** and rose to **0.0047 by 20.9k**, while the table kept improving. An O4 refit of `exact4096`'s final checkpoint (31.5k iterations) is still 1.24× exact, so the rise is in the regret network's iterates, not the averaging. A fresh 40k fit on the same checkpoint was 2.30×.

**[Part A / B / C: average-fit schedules, root schedules, regret-fit noise](18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)**
- **A (finished, written up):** ten refit recipes on the three `exact4096` checkpoints.
  - **Distilling the exact average table reaches 1.01–1.04× exact;** every reservoir fit ends at about 1.1–1.2×. The residual gap is the reservoir's data, not the fit.
  - O4, warm with fresh Adam, fresh 40k and fresh 80k are tied within seed noise. Shorter warm anneals are slightly worse at the earliest checkpoint only. Keep O4.
  - The stale-Adam explanation was rejected: a reset optimizer still degraded at a constant learning rate of 1e-3.
- **B (complete, 2 October):** ten network-free tabular runs, each for 540 measured minutes, with exact averages.
  - At matched total roots, all constant K agree within about 15%. Higher K wins at equal time because averaging has a fixed per-iteration cost.
  - Dropping K from 7,680 to 512 took the average from 0.00168 to 0.00301 in 505 iterations, and it then rejoined the constant-512 curve. The 512→7,680 ramp was best per root.
  - **Continuation to 1,140 minutes:** no floor. Every constant arm still falls at about −0.5 (K=256 reached 0.0036). Constant arms still collapse by total roots. The ramp, continued from 7,680 to 32,768, is best by every measure: **0.00071**, 1.15–1.3× better per root than any constant K.
  - **Follow-up with O4 averaging (complete, 1,200 min):**
    - The ramp wins clearly (1.4–2.2× per root over any constant K).
    - **An 8M reservoir beats 2M in 39 of 41 late snapshots (median 0.79×).** The 8M ramp reached **0.000345**, the best 18-claim result so far.
    - With O4, constant K no longer orders by time, and very small or very large K are worse per root.
    - O4 is about 1.2× exact with 2M, and roughly matches exact with 8M.
- **C (crashed at 150 minutes, about 9k iterations):** the four arms crashed when the disk filled, and have not been resumed.
  - Regret-fit batch 8,192 and per-update annealing were within noise of the baseline (refit 0.0039–0.0048 against 0.0043–0.0044 at 5–7k iterations).
  - A lower learning rate (3e-4) was worse throughout.
  - All eight audits finished. At heavily visited sets the network adds about 30% to each update's error on top of sampling noise. At unvisited sets it moves the policy by a third to a half of a true step; for player 2 these moves are unrelated to the correct update.

**[Long-run averaging check](18_claim/2026-10-02_12-29-46_18_claim_average_fit_long_run_check.md)**
- *What:* O4 (three seeds) and a fresh 40k fit on `exact4096`'s final checkpoint (31.5k iterations).
- *Found:* **O4 is 1.17–1.32× exact (mean 1.24)**, the same as at 1–4k iterations, so the neural late rise is not the averaging. **A fresh fit is 2.30×** (1.09–1.22× in Part A): in long runs the 2M reservoir alone is not enough, and O4 relies on its warm start from the online network. Chaining each refit from the previous one instead was no better: 1.55× at 31.5k iterations.

## Phase 6: why the regret network trails the table (complete, 2–5 October)

**[Bootstrapped versus teacher-forced regret networks (N/T)](18_claim/2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md)**
- *What:* two neural runs with exact averages, identical except for the fit target: the network's own output plus the increment (N, as now), or the true cumulative regret from a shadow table (T). Both keep the shadow table to measure accumulated error over time. Both run concurrently on the GPU to 24,000 iterations, with exact evaluations every fixed number of iterations (at least 5 minutes apart).
- *Decides:* whether bootstrapping (errors that are never corrected) causes the 1.6× gap and the late rise.
- *Found (5 October):* no.
  - Teacher forcing was worse: 1.5× N at 24k iterations, 2.4× early.
  - N with an exact average didn't turn up late: 0.0028 at 24k, its best value. It is slowing, though, and its gap to the table widened to 2.6×.
  - N's network drifts far from its true regrets, yet its average is better than T's.
  - Keep bootstrapping. The late rise in the CPU run is unexplained again.

**[Regret-table distillation](18_claim/2026-10-02_13-54-40_18_claim_regret_table_distillation.md)**
- *What:* fit fresh regret networks offline to `exact4096`'s regret tables at 908, 1,424, 3,988 and 31,538 iterations. Variants: raw regrets or policy targets; visit-weighted or mixed sampling; 512×512 or 1,024×3.
- *Decides:* whether the network can hold the table at all, including late in training, and how large it must be at 30 claims.
- *Found:* capacity is fine. With policy targets (P-visit), every set visited at least 0.1 times per iteration is matched exactly, even late. Raw-regret MSE was a large part of the failure (late: 31× and 16.5× against 4.65×). Rarely visited sets stay poorly fitted under every objective. Concluded; normalised regret targets are the first fix to try if the regret network limits 30 claims.

## Phase 7: towards 30 claims (complete, 3–4 October)

**[Approximate best-response calibration](18_claim/2026-10-03_03-16-56_18_claim_approximate_best_response_calibration.md)**
- *What:* LBR, depth-limited expectimax with exact beliefs and exact enumeration, MCTS, and the existing fitted-return responder. Each is run on 12 saved 18-claim policies with known exact exploitability (0.001–0.03).
- *Decides:* which evaluator to use at 30 claims, by how much of the exact value it finds, how well it ranks policies, and what it costs. Mostly CPU.
- *Found (first pass):* **depth-limited expectimax with exact beliefs is essentially exact at 18 claims.** d=3, ε=10⁻⁴ recovers 0.99–1.00 on all 12 policies, ranks every pair correctly including ties, and costs about 11 CPU-seconds per policy. d=2, ε=10⁻⁴ recovers 0.92–1.00. LBR finds 64–89% and nothing near equilibrium. Next: lazy opponent queries (costs here relied on dense tables), then a trial at 30 claims.

**[30-claim port and benchmark](30_claim/2026-10-03_03-16-57_30_claim_port_and_benchmark.md)**
- *What:* port the settled recipe to a 30-claim spec on the GPU. Measure per-iteration cost, records per iteration and memory across K and network width, and run a 60-minute smoke run.
- *Decides:* the configuration of the first real 30-claim run. Superseded by the plan below, which includes its benchmarks.

**[30-claim first run](30_claim/2026-10-03_05-12-43_30_claim_first_run.md)** (complete, 4 October)
- *What:* the settled recipe on `r5_s4_h3_hp2ptq_ss` for 24 measured hours, on the GPU. Two concurrent arms differ only in regret network width (512×512 against 2048×2048). K ramps from 1,024 up to 16k or 32k, with hourly O4 snapshots. It starts with a benchmark, an 18-claim regression run with exact evaluation, and a smoke run.
- *Evaluated by:* depth-limited expectimax (lazy queries) on every snapshot, deeper on some, plus June's fitted-return responder on the final snapshots and the same expectimax screen on June's policies.
- *Results (complete, 1,440 min; precise depth-2 screen ±0.005):*
  - **Both arms clearly beat June** (0.034 and 0.040 against 0.057–0.069 at 60 min). Part of that may be O4 averaging.
  - **W512 stalls** at about 0.025 after about 12 hours.
  - **W2048 (regret width) keeps improving** to about 0.019 and is significantly better from 1,140 min, with 65% of the roots. Its late gain is all in the second-seat strategy.
  - **The final fitted-return BR found nothing** (estimates below zero), so it is no longer a usable gauge.

**[Precise 30-claim checkpoint BR screen](30_claim/2026-10-03_17-30-00_30_claim_precise_checkpoint_br.md)** (complete for the first run, 4 October)
- *Why:* the initial 2,000-game depth-two estimates had roughly ±0.044 uncertainty and could not distinguish policies.
- *What:* independent CPU shards re-evaluate saved policies with exact responder-hand weighting, terminal opponent-hand averaging, common random inputs, and paired confidence intervals. Routine depth-three/four screens have stopped.

**[30-claim RTX 5090 current run](30_claim/2026-10-06_30_claim_rtx5090_current_run.md)** (running; early comparison)
- *What:* compare the new 5090 O4 snapshots against the completed W512/W2048 run and June's 60-minute policies, by both measured training time and iteration count.
- *Early result:* the first four completed snapshots improve from 0.0277 at 30 minutes to 0.0199 at 120 minutes. The 150-minute evaluation was partial when captured (47/60 shards), so it remains provisional.

## Phase 8: what limits the neural recipe, and fixing it (5 October)

**[Neural recipe ablations: features, player roots, exact call averaging](18_claim/2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md)**
- *What:* four fully neural arms (bootstrapped regret network, K ramped by iteration, 8M reservoirs, O4 averaging), scored by exact exploitability split by seat:
  - **C:** control;
  - **F:** the regret and average networks also receive, for each claim, the probability that it is true given my hand;
  - **P:** player 1 gets 0.6K roots and player 2 gets 3K, equalising regret records at the same total work;
  - **O:** each call is scored by its exact expectation over the opponent's possible hands given its actions, not 0/1 from one sampled hand (about 1.5× per iteration).
- *Decides:* whether features, rebalanced roots and call averaging go into the next 24-hour 30-claim run.
- *Status:* complete. C, F and P ran 20,000 iterations; O stopped at 17,500.
- *Found (O4, ×10⁻³):*
  - **C** best 2.07 (16k), rising to 2.40 at 20k through player 2;
  - **O** best 2.00, flat from 12k: strong early (0.6–0.7× C), fading late;
  - **P** best 1.56 at 18k (about 0.8× C), mostly a player-2 gain, but player 2 still rose late (0.75 → 1.54 from 16k to 20k);
  - **F** best 1.92; about 0.85× C over the last five snapshots.

**[Average-network width and features (C\*)](18_claim/2026-10-05_05-00-00_18_claim_average_network_width_and_features.md)**
- *What:* the ablations' control recipe, run again with five average networks trained side by side on the same data:
  - 256×256, with and without the claim-probability features;
  - 512×512, with and without them;
  - 1,024×1,024.
- *How:* each averager gets its own warm O4 refit. A fresh offline fit would have been simpler, but fresh fits fail on long runs.
- *Decides:* the averager's width and inputs for the next 30-claim run, and the averager's share of any feature gain in the ablations.
- *Status:* **not run.**

**[Regret-fit probe](18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md)** (complete, 5 October)
- *What:* one iteration's regret fit, rerun from arm O's checkpoint with 0–384 steps and learning rates `1e-3` to `3e-5`. CPU only.
- *Signed follow-up:* compares each fit with the update a perfect table would make in expectation, computed exactly. The exact advantages were validated against sampled increments (correlation 0.997 or higher).
- *Found:*
  - the current fit (24 steps at `1e-3`) moves both players **away** from that update, at visited and unvisited sets;
  - at `1e-4` and below, player 1 generalises well, closing a third to a half of the way at unvisited sets;
  - player 2 moves away at unvisited sets in every setting, least at low learning rates with few steps.
- *Implies:* a regret learning rate decaying to about `1e-4` by iteration 15,000, and a player-2 generalisation problem.

**[Is the late player-2 rise saveable? (C continued at a lower regret learning rate)](18_claim/2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md)**
- *Why:* in C and O, the exploitability due to player 2's strategy turned up late, 0.93 → 1.42 × 10⁻³ in C from 16k to 20k iterations. The probe shows player 2's fits moving its unvisited sets the wrong way at `1e-3`.
- *What:* two 4,000-iteration continuations from C's 20k checkpoint, with the regret learning rate at `1e-4` against `1e-3`, with one checkpoint per fork at 22,000.
- *Decides:* whether lowering the step size reverses the rise, which supports the L1 arm and a learning-rate decay in the 30-claim recipe.
- *Status:* complete (24,000 iterations).
- *Found:* the lower rate improved the **current** policy at every snapshot (0.0164 against 0.0245 at 24k), but the **O4 average got worse** (0.00262 against 0.00235), through player 2. Player 1's average improved. A sudden late drop disturbs the average; the schedule runs below decay from the start instead.

**[Fixed regret learning-rate schedules on O's recipe](18_claim/2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md)** (complete, 6 October)
- *What:* O's recipe from scratch, with the regret learning rate at `1e-3` until iteration 1,000, then decaying like t^−½ (**O_sqrt**) or like 1/t floored at `1e-4` (**O_inverse**). To 17,500 iterations, against O.
- *Found:*
  - **O_inverse is 0.45× O late, with no late rise.** Both players improve, player 2 most.
  - **Its best, 0.000881 at 17,000 iterations,** matched `exact4096`'s table per sample; the combined arm has since done slightly better.
  - O_sqrt is 0.58× O.
  - **O_inverse flattens after reaching its `1e-4` floor at iteration 10,000.** By 130M roots it is 1.5× the best table run. A lower floor or the adaptive controller is next.

**[Combining call averaging, inverse decay and rebalanced roots](18_claim/2026-10-05_18-00-00_18_claim_combined_neural_recipe.md)** (paused at 17,697 iterations, 6 October)
- *What:* O_inverse plus P's rebalanced roots (player 1 at 0.6K, player 2 at 3K), traversal batch 2,048, to 20,000 iterations, against O_inverse.
- *Found:*
  - **0.83–0.95× O_inverse at equal traversal work** (claim edges). Rebalancing draws 1.8× the roots but only 1.02× the edges, so roots are not its cost.
  - **Best 0.000826 at 16,500 iterations, the best fully neural policy so far** (re-checked exactly).
  - The gain is all in **player 1's** strategy; player 2's is level despite three times the regret records. P's large gain over C came mostly from damping player 2's late rise, which the decay already removes.
  - It flattens late like O_inverse: rebalancing does not fix the learning-rate floor.

**[Recipe efficiency pilots](18_claim/2026-10-05_22-00-00_18_and_30_claim_recipe_efficiency_pilots.md)** (complete, 6 October)
- *Found:*
  - **packing strategy records** takes 49 bytes per record at 18 claims and 75 at 30, against 187 and 299;
  - splitting the network's first layer saves nothing;
  - **batch 2,048 is about 20% faster at 18 claims**;
  - **at 30 claims, call averaging costs about 20× per iteration** (18 s against 0.9 s at 512 roots). It needs deduplicated history queries before any 30-claim use.

**[Regret learning-rate schedule and adaptive step-size control](18_claim/2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md)** (proposed, for review)
- *Idea:* each iteration, measure the change the targets ask for (n) and the change the fit makes (m). Keep m/n in a band fixed from the probe, about 0.7–0.95, by adjusting the regret learning rate. It needs only the regret buffer, so it works at 30 claims.
- *Test 1:* a fresh run of O's recipe with light checkpoints from iteration 250 to 20,000, probed at each. It gives the best learning rate and the needed change over training, and the controller's band.
- *Test 2:* from scratch, constant `1e-3` against a fitted schedule against the controller, by seat and by slope against samples. It would replace the L½/L1 arms.

**[Regret-network ablations](18_claim/2026-10-05_06-00-00_18_claim_regret_network_ablations.md)**
- *Why:* by cumulative roots, the neural runs fall at about roots^−0.32 against the tables' roots^−0.58.
- *What:* on arm O's recipe, one change per arm, each with a decision point at iteration 10,000:
  - **L½ and L1:** learning rates that decay like t^−½ and like 1/t from iteration 1,000;
  - **W:** a 1,024×1,024 network;
  - **R:** a scale-and-direction head.
- *Also, on CPU:* a table twin of arm C, which measures the network's exact cost.
- *Decides:* the regret network for the next 30-claim run.
- *Status:* partly superseded. The learning-rate arms became the schedule run above. W, R and the CPU table twin have **not been run**.

**[Search at play time, 18 claims](18_claim/2026-10-05_04-00-00_18_claim_search_at_play_time.md)**
- *What:* depth-limited nested re-solving on top of a trained policy, with no new training:
  - three modes: unsafe, safe with σ values, and safe with exact best-response values;
  - five base policies, from 0.031 down to 0.00029;
  - exact exploitability of each search player.
- *Also:* checks whether the depth-2 responder measures search players reliably.
- *Pilot on B2 (0.023), 5 October:*
  - unsafe re-solving failed badly: 0.178, while still beating σ head to head;
  - the best-response-value gadget gave 0.0201 (−12.5%), all in player 1's strategy.
- *Next gate:* the gadget on the other bases; carried-forward values (the only mode feasible at 30 claims); then depth 4 and multi-valued leaves.
- *Status:* pilots done; the next gate is **not yet run**.

**[Search at play time, 30 claims](30_claim/2026-10-05_04-00-01_30_claim_search_at_play_time.md)**
- *What:* the same on W2048-1140 (0.017) and W512-1440, with a learned leaf value network and on-demand re-solving inside the batched depth-2 responder.
- *Measured by:* precise screens paired with the base policies.
- *Status:* **not run**; it waits on the 18-claim gate.

**[30 claims: readiness for the next run](30_claim/2026-10-06_11-00-00_30_claim_readiness_call_averaging_width_exact_br.md)** (proposal, 6 October)
- *Call averaging:* its 20× cost at 30 claims is arithmetic (35 opponent hands per opponent decision on the 2048-wide network). Deduplicating histories saves only 1.5× at 30 claims and does not scale. **The next run goes without it.** An 18-claim **C_inverse_P** arm (the combined recipe without call averaging) measures what that costs.
- *Machine and width:* the 2048-wide forward passes are most of the 30-claim cost, and about 120 CPU cores sit idle. A profile and a width distillation probe on the W2048 checkpoint come first, then a W1024-against-W2048 pilot if the probe passes.
- *Exploitability:* an exact best response at 30 claims (2³⁰ histories × 35 hands) looks feasible if streamed, at roughly an hour on the GPU or a few hours on the CPU, with certified pruning. Validate it at 18 claims first.

## Next steps (5 October, evening)

**The recipe so far** ([details](../explainers/neural_recipe_lessons_and_30_claim_plan.md)):
- bootstrapped cumulative conditional regrets, aggregate then clip;
- **a regret learning rate decaying from iteration 1,000**;
- **exact call averaging**;
- K ramped up, never decreased;
- **rebalanced player roots**;
- online averaging plus O4 with large reservoirs;
- CFR+ with linear averaging.

These have been tested separately, not together.

1. **18 claims:** the combined arm (paused) gained about 10% over O_inverse at equal work. Next, **a lower learning-rate floor or the adaptive controller**, since both flatten once the rate stops falling, and **C_inverse_P** (the combined recipe without call averaging), which decides whether call averaging is needed.
2. **18 claims, adaptive controller:** keep the fit's movement at 0.7–0.95× the change the targets ask for. Needed because a schedule in iterations won't transfer to 30 claims. Log n, m and e per iteration in every run from now on.
3. **Infrastructure (Codex):**
   - packed CPU reservoirs (about 47 bytes per record), enabling 20–40M records per player and 4× smaller checkpoints;
   - larger traversal batches, since traversal is launch-bound.
4. **30-claim pilot, 2–3 hours:**
   - no call averaging (about 20× per iteration at 30 claims; deduplication does not scale). **C_inverse_P** at 18 claims measures what dropping it costs ([readiness plan](30_claim/2026-10-06_11-00-00_30_claim_readiness_call_averaging_width_exact_br.md));
   - a profile and a width distillation probe on the W2048 checkpoint, and the streamed exact best response;
   - n and m at constant `1e-3`, to place the decay;
   - the player-1/player-2 record ratio;
   - memory with packed reservoirs.
5. **The next 24-hour 30-claim run** with the combined recipe, scored by precise depth-2 screens against the first run's W2048, split by seat.
6. **Lower priority:**
   - average-network width (C\*);
   - W and R of the regret-network ablations;
   - the next gate of search at play time;
   - better leaf values for the best responder ([better best responses](../explainers/better_best_responses.md)).
