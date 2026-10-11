# 18 claims: combining call averaging, inverse decay and rebalanced roots

**Status: paused at iteration 17,697 on 6 October 2026, with all 35 snapshots through 17,500 evaluated.** The queue selected traversal batch 2,048 (see the [efficiency pilots](2026-10-05_22-00-00_18_and_30_claim_recipe_efficiency_pilots.md)). The 2.8 GiB rolling checkpoint remains on the VM; the `PAUSE` sentinel remains in the run root. This run tests whether the three useful changes from separate 18-claim experiments work together before considering a 30-claim version.

## Question

Does reallocating traversals toward player 2 still improve the **average policy** when exact call averaging and gradual regret learning-rate decay are already in place? The existing P-versus-C comparison tests rebalancing without either change. The existing O-inverse run tests decay with call averaging but balanced roots. This new arm isolates the remaining combination:

| Arm | Calls | Regret LR | Roots per iteration | Source |
| --- | --- | --- | --- | --- |
| O-inverse control | Exact opponent-hand expectation | Inverse decay | `K, K` | Existing saved run |
| O-inverse-P | Same | Same | `0.6K, 3K` | New run |

The player-1 root multiplier is rounded to a multiple of 64. K grows from 512 to 16,384 over 20,000 iterations. Player 1's traversals generated roughly five times as many regret records per root as player 2's in the earlier run; the multipliers approximately balance **regret-record counts**, not root counts or wall time. Recheck this ratio in the new run.

## Method

- Same 18-claim spec and seed 17 as the controls. Start from scratch; do not fork a trained checkpoint.
- Keep bootstrapped cumulative conditional targets, aggregate-then-clip, plain MSE, 512×512 regret nets, 24 regret steps, and fitting batch 1,024. Choose the traversal batch from a short throughput and memory screen; it only chunks the same fixed number of roots.
- Use exact call averaging and a regret LR of `max(1e-4, 1e-3 × min(1, 1000/t))`; retain Adam state. Strategy LR stays at `1e-3`.
- Keep six online strategy steps, 8M CPU-resident reservoir records **per player**, and warm-started O4 refits. No claim-probability features or controller.
- Train to iteration 20,000. Every 500 iterations, save current and online policies, run O4, and evaluate all three policies with the exact evaluator, separately by seat. Keep one rolling full checkpoint for restart.
- Record per-player root, regret-record and strategy-record counts, elapsed training time, optimizer rates and fit losses. O4 pauses training at snapshots but is excluded from measured training minutes; exact evaluation runs in separate CPU workers. Use the logged timestamps to assess end-to-end cost too.

The existing O-inverse control ends at iteration 17,500. Compare matched iterations **through 17,500**. The remaining 2,500 iterations test late stability but have no simultaneous O-inverse control. Also compare at matched measured training time and cumulative generated records; a root-allocation change can alter both. The primary outcome is the **O4 average's full curve**, especially its player-2 contribution, not the best single snapshot or the current-policy score. The last five matched O4 snapshots provide a less noisy late summary. One seed cannot settle small differences.

## Interpretation

- **Lower O4 exploitability, particularly from player 2, at matched time:** rebalancing adds value to the call-averaged, decayed recipe. This justifies a costed 30-claim pilot, not blindly copying the root multipliers.
- **Better per iteration but not per hour:** the additional player-2 work may be more useful when 30-claim records are sparse, but the 18-claim combination alone does not justify a long run.
- **Better current policy but not O4 average:** do not call the combination successful; the earlier low-LR fork showed exactly this divergence.
- **Player 1 worsens enough to cancel player 2:** root allocation needs retuning or should be dropped.
- **No clear difference:** keep the simpler O-inverse recipe. Examine the seat split and record ratios before making a 30-claim choice.

## Prepared run

`O_inverse_P` is an arm of `scripts/run_cfr_plus_18_neural_recipe_ablations.py`. `scripts/supervise_cfr_plus_18_combined_recipe.py` starts the trainer, three exact-evaluation workers and a read-only dashboard; it links the saved O-inverse control without copying its checkpoint. `scripts/start_cfr_plus_18_combined_recipe.sh` launches the resumable supervisor in tmux. The dashboard uses VM port 8778 (local tunnel port 18778). The `PAUSE` file in the run root stops training at the next iteration boundary.

At **22:41 UTC on 5 October**, `scripts/start_cfr_plus_18_combined_queue.sh` started tmux session `combined_recipe_18_queue`. It waits for P (20,000 iterations) and both LR schedules (17,500 each), and for the O-inverse exact evaluations. It then waits for an idle GPU, runs short guarded 18- and 30-claim batch screens, checks for at least 8 GiB free disk, and starts this run with the fastest successful 18-claim batch whose screened peak reserved VRAM is at most 13 GiB (falling back to 512). The selected batch is recorded in the run manifest and checked on resume. Different batch sizes use the same roots and fit schedule, but can change RNG order, so results are comparable rather than bit-identical. The queue has a 12-hour wait limit and stops if a current supervisor dies; it does not delete existing checkpoints. The queued run directory is `/root/liars_poker/artifacts/cfr_plus_18_combined_recipe/main_20261006`, and the queue log is `/root/liars_poker/artifacts/cfr_plus_18_combined_recipe/queue_20261005.log`.

At scheduling time P was near 17,100 iterations and the LR arms near 10,200; the GPU was fully occupied and 11 GiB disk remained. Rough finish estimates are **02:30–04:00 UTC** for P and **05:30–08:00 UTC** for the LR schedules on 6 October. These are extrapolations, not deadlines; evaluation or a VM restart can delay the handoff. A 30-claim *full* run is not queued: its call-averaging cost and viable W2048 batch are still unmeasured, and combining an untested 30-claim recipe with this long 18-claim run on one 16 GB GPU would confound both. The short 30-claim batch screens will provide that first feasibility check.

## Results (paused, 17,697 iterations, 6 October)

O4 exploitability (exact, ×10⁻³), with [player-2 strategy / player-1 strategy]. Data: [`cfr_plus_18_combined_recipe_20261006`](../../data/cfr_plus_18_combined_recipe_20261006).

| Iteration | O_inverse (control) | O_inverse_P |
| ---: | --- | --- |
| 2,000 | 5.93 [2.49/3.44] | **5.22** [2.39/2.83] |
| 4,000 | 3.41 [1.34/2.07] | **2.66** [1.14/1.52] |
| 6,000 | 2.13 [0.90/1.22] | **1.85** [0.82/1.03] |
| 7,500 | 1.69 [0.73/0.96] | **1.58** [0.75/0.82] |
| 10,000 | 1.29 | **1.20** |
| 12,000 | 1.16 | **1.07** |
| 14,000 | 1.02 | **0.92** |
| 15,000 | 1.08 | **0.85** |
| 16,500 | 0.93 | **0.83** |
| 17,000 | **0.88** | 0.89 |
| 17,500 | 0.94 | **0.83** |

- **Per iteration:** The combined arm's last-five O4 mean was **0.000861**, 7% below the control's 0.000929. Its best was 0.000826 at 16,500, the best fully neural 18-claim snapshot so far. There is no sustained late rise in either arm.
- **By seat:** Over those five snapshots, the improvement is in the first-player strategy (`p_second` lower by 0.000097); the second-player strategy is slightly worse (`p_first` higher by 0.000029). This is not the seat-level gain expected from giving player 2 more roots.
- **Average-policy sensitivity:** The combined arm's online-average last-five mean was 0.00502, worse than the control's 0.00432. The small O4 gain is not robust to the averaging method.
- **By work:** Rebalancing draws about **1.8× more total roots per iteration**, but a player-2 root expands far fewer claim edges than a player-1 root (34 against 60 per root overall). Traversal work is nearly equal: at 17,500 iterations, 16.09B claim edges against 15.75B (1.02×), 1,962M regret records against 1,973M, and 16.48B strategy records against 15.88B. At equal claim edges the combined arm is **0.83–0.95× O_inverse** throughout. Charged by roots instead, it looks worse, but roots are not its cost. See [neural arms at equal traversal work](../../explainers/claim_exact_reference_comparison.md#update-6-october-neural-arms-at-equal-traversal-work).
- **Re-checked exactly:** the 16,500 average policy scores 0.000826 on the CPU evaluator (`p_first` 0.537743, `p_second` 0.463083), matching the run's evaluation. A local copy is at `artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/16500/average_policy`.
- **Record balance:** At pause, 106k and 109k regret rows were generated for players 1 and 2, so the allocation did equalise row counts. This did not translate into clear sample efficiency.
- **Time is confounded:** At iteration 17,500 the combined run recorded 363 measured training minutes versus 751 for the control, but it ran alone at batch 2,048; the control shared the GPU at batch 512. Do not interpret this as a speedup from root rebalancing.

