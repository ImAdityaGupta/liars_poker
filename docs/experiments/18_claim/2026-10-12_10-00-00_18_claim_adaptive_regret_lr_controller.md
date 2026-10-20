# 18 claims, then 30: an adaptive regret learning rate

**Status: Stage 1 complete (12 October 2026).** Stage 0 was skipped at the user's request. The fixed-schedule control C was rerun for 1,000 iterations; adaptive arm A completed 17,500 iterations. Arms F and G were not run. This revives the controller from the [5 October proposal](2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md), updated using the [fixed schedules](2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md), [combined recipe](2026-10-05_18-00-00_18_claim_combined_neural_recipe.md), and 30-claim forks.

## Why this is needed before 69 claims

Every regret fit moves the network from its current outputs `N₀` towards the targets `Y = max(0, R_old) + ĝ`. The change actually needed is small and keeps shrinking: at 18 claims, iteration 14,500, it was 0.38% of the target magnitude. Stored cumulative regret grows while each iteration's increment does not. Adam normalises gradients per parameter, so 24 steps at a fixed rate move the outputs by roughly the same amount however small the needed change is. At a constant `1e-3`, the fit moved outputs 1.3–1.4× further than the targets asked, and the excess was noise.

Hand-made schedules have fixed this twice, but neither transfers:

- **At 18 claims,** `max(1e-4, 1e-3 × min(1, 1000/t))` (O_inverse) was 0.45× the constant-rate control late. But it, and the best neural run O_inverse_P (0.000826), **flattened after about 15,000 iterations**, once the rate sat on its `1e-4` floor while the needed change kept shrinking.
- **At 30 claims,** the same rule in iterations had fallen to about `4–5e-5` by 210 minutes. Holding `1e-4` revived progress, and the later `5e-5` fork showed no clear gain. Every such choice was made by watching depth-two scores.

The right rate depends on root count, game size, regret growth and the player. At 69 claims there will be no exact evaluation and depth-two scores will be slower and noisier, so the rate has to be set from signals inside training.

## The controller

### Sensor (log it in every run from now on)

Per player, after each regret fit, on the **unique information sets visited this iteration** (already grouped for aggregate-then-clip), with each set weighted by its visit count:

| Quantity | Formula | Meaning |
| --- | --- | --- |
| Needed change `n` | Σ\|Y − N₀\| / Σ\|Y\| | How far the targets are from the outputs before the fit |
| Movement `m` | Σ\|N₁ − N₀\| / Σ\|Y\| | How far the fit moved the outputs |
| Error `e` | Σ\|N₁ − Y\| / Σ\|Y\| | How far the outputs remain after the fit |
| Ratio `r` | m / n | Below 1 damps the update; above 1 overshoots |

Sums run over legal entries only. `N₀` needs one forward pass before the fit and `N₁` one after, over the unique visited sets. That is negligible next to traversal.

**No unvisited-set guard.** The 5 October proposal also capped output movement at sets not visited this iteration. Drop it. That movement is how the network generalises, and we want it. The controller looks only at visited sets.

### Rule

Per player, keep a learning rate `lr` and an exponential moving average `r̄` of `r` (weight 0.1 on the new value):

- if `r̄ > 0.95`, or `e > n` on this iteration (the fit made things worse): `lr ← 0.9 · lr`;
- if `r̄ < 0.70`: `lr ← 1.05 · lr`;
- clamp to `[1e-5, 1e-3]`, start at `1e-3`, and apply the new rate from the next iteration's fit.

The band 0.7–0.95 comes from the 18-claim probe at iteration 14,500. The rates that moved the policy *towards* the ideal update had `m/n` of 0.62–0.94; `1e-3` had 1.33–1.42 and moved it away. Steps are small and smoothed deliberately: the [C continuation forks](2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md) showed that a sudden rate cut disturbs the average policy, while a smooth decay from the start does not. The maximum fall is about 10× per 22 iterations, so the rate cannot jump.

### A schedule-free alternative

With plain SGD, a step moves each output in proportion to its residual. As the needed change shrinks, the movement shrinks with it, so `m/n` should stay roughly constant at a **fixed** rate. If that holds, it removes the schedule rather than controlling it. This is a hypothesis: SGD may condition worse than Adam on a 512² network, and the probe in stage 0 tests it before any run.

## Stage 0: probes on saved checkpoints (no training)

Both probes refit one iteration's targets from a saved state with different settings, and write nothing back.

**0a. 18 claims, at the plateau.** Run [`probe_cfr_plus_18_regret_fit_steps.py`](../../../scripts/probe_cfr_plus_18_regret_fit_steps.py) on O_inverse_P's paused rolling checkpoint (iteration 17,697) with 24 steps, batch 1,024 and two fit seeds.

*Where the checkpoint is:* it was never copied off the old RTX 4060 Ti VM. It is the runner's `latest_checkpoint.pt`, about 2.8 GiB, in the run directory, which should be `/root/liars_poker/artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/latest_checkpoint.pt`. That path is inferred from the runner and the copied run layout, not checked on the VM. The local copies (`artifacts/vm_old_20261006/…` and `artifacts/vm_old_remainder/…`) hold only policy snapshots, evaluations, logs and the `PAUSE` file. The old VM is stopped; starting it, or copying from its disk, is the user's call.

*If it is unavailable,* use the regret-network weights in the local 17,500 `current_policy` snapshot under `artifacts/vm_old_remainder/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/policy_snapshots/17500/`. It has no Adam state, so:
- warm the moments with about 200 fit steps on that iteration's targets at the arm's rate, then restore the weights before measuring;
- treat Adam m/n values as approximate. SGD arms are unaffected.

The probe settings are:

- Adam at `1e-4`, `5e-5`, `2e-5` and `1e-5`;
- SGD with momentum 0.9 at four rates spanning two orders of magnitude, chosen by Codex after one quick calibration pass, so that one of them lands near `m/n ≈ 0.85`. This needs an optimizer option in the probe.

Record `n`, `m`, `e`, `r` and the signed shares at visited and unvisited sets per player.

- **Prediction:** at `1e-4` (the floor O_inverse_P sat on), `r > 0.95` and the signed share is falling, which would explain the plateau. A rate in the band should close more of the distance.
- If `1e-4` is already in band and has the best signed share, the plateau is not a step-size problem, and stages 1–2 should be reconsidered before spending GPU time.

**0b. 30 claims, the hand-tuned rates.** Port the probe to 30 claims without the signed share, which needs exact advantages that a 30-claim full tree cannot provide. Use the `cfr30_5090_lr5e5_fork_0960` checkpoint at 1,069 minutes. Refit at Adam `1e-4`, `5e-5` and `2e-5`, and at the SGD rate that 0a picks, and record `n`, `m`, `e` and `r` per player. This checks whether the hand-chosen rates were inside the 18-claim band, which validates the band on a second game for free.

## Stage 1: 18-claim training comparison

### Current execution

The fresh C pilot and A use seed 17 and the same O_inverse_P recipe. C is limited to iteration 1,000; its 500-iteration O4 exact score is **0.0167155**, versus **0.0164295** in the saved run. This is close but not bitwise identical: source code and the RNG path have changed since the saved run. Confirm the 1,000-iteration score before treating the old C curve as a comparator. The fitted-regret sensor adds forward passes on visited unique infosets but does not change C's targets, optimizer, or schedule. A has its own checkpointed per-player controller; exact O4, online-average and current-policy evaluators are separate processes.

The checkpoint-free policies, logs and evaluations are backed up under `artifacts/vm_20261012_final_backup/cfr_plus_18_adaptive_stage1/`.

### Final result

| Exact O4 exploitability | Adaptive A | Earlier fixed-schedule C |
| --- | ---: | ---: |
| Iteration 17,500 | 0.00070785 | 0.00083116 |
| Mean of iterations 15,500–17,500 | 0.00078870 | 0.00086148 |

The final point is about 15% lower, but the last-five mean is only about 8% lower. A's O4 score continued to fall late in the run. Its final per-player regret learning rates were `4.24e-5` and `1.71e-5`, below C's `1e-4` floor. This is encouraging evidence that the controller does not harm learning and may improve it, **not** a settled causal gain: C's full curve is from an earlier code/RNG path, its fresh rerun ended at 1,000 iterations, F was not run, and the predeclared threshold treats a late gain below about 10% as unresolved. Do not treat the controller as validated for 30 or 69 claims yet.

**Recipe:** O_inverse_P from scratch, seed 17:
- call averaging and rebalanced roots (`0.6K` player 1, `3K` player 2), with K ramped 512 → 16,384 over 20,000 iterations;
- 512×512 regret networks, 24 regret steps, batch 1,024, aggregate-then-clip targets, plain MSE;
- 8M CPU reservoirs per player, six online strategy steps, warm-started O4 refits, traversal batch 2,048.

Only the regret optimizer and its rate differ between arms.

| Arm | Regret fit | Notes |
| --- | --- | --- |
| **C** | Adam, `max(1e-4, 1e-3 × min(1, 1000/t))` | The saved O_inverse_P run (through 17,500). Code has changed since 6 October, so first rerun C to iteration 1,000 and confirm it reproduces the saved run's first exact snapshots. If it does not, run a full fresh C. |
| **F** | Adam, `max(2e-5, 1e-3 × min(1, 1000/t))` | The simplest fix: a lower floor. The controller has to beat this to justify itself at 18 claims. |
| **A** | Adam, controller as above, per player | Log `lr`, `n`, `m`, `e`, `r`, `r̄` per player per iteration |
| **G** | SGD with momentum 0.9 at the fixed rate from stage 0a | Run only if 0a shows `m/n` roughly stable and the signed share at least as good as the best Adam rate |

**Length:** 17,500 iterations each, to match C. Every 500 iterations, save current, online and O4 policies and evaluate them exactly, by seat. Measured minutes exclude O4 and evaluation, as before.

**Primary outcome:** the O4 average's full curve, especially after 12,000 iterations where C flattened. Report:

- the mean of the last five O4 snapshots, and the ratio to C over the 2–4k, 4.5–7.5k, 8–10k, 10.5–12.5k, 13–15k and 15.5–17.5k windows, as in the schedule report;
- the slope of O4 exploitability against cumulative roots over 10–40M and 40M–end. C fell from −0.53 to about −0.34 late; the sampled table run kept about −0.58;
- the player-2 contribution, which previously rose late in constant-rate runs;
- for A, the learning-rate trajectory per player, and for every arm, `r` over training.

**Decision:**

| Outcome | Next step |
| --- | --- |
| A beats C and is at least as good as F late | Stage 2 at 30 claims. Repeat A with a second seed. |
| F beats C and ties A | At 18 claims the floor was the whole problem. Still run stage 2, since a floor in iterations will not transfer, but with lower expectations. |
| G matches or beats A | Prefer G: no controller, no band. Stage 2 with G and A. |
| None beats C late | The late plateau is not step size. Look at fitting capacity, target noise and averaging instead. Keep the sensor for monitoring. |

One seed cannot settle small differences. Treat a late gain below about 10% as unresolved.

## Stage 2: 30 claims (only if stage 1 succeeds)

Fork the winner(s) and a control from **the same early checkpoint** of the current 30-claim recipe, restoring trainer, reservoirs, optimizer and RNG. Use the shared five-minute prefix used by the recursive-Q forks, or a fresh 30-minute prefix if the recipe has changed.

| Arm | Regret fit |
| --- | --- |
| Control | The provisional rule `max(1e-4, 1e-3 × min(1, 1000/(t+1)))` |
| A | The controller, with the 18-claim band unless stage 0b contradicts it |
| G | Only if it won stage 1 |

Run 240 measured minutes each, sequentially on the same GPU. Take an O4 snapshot every 30 minutes, scored with paired depth-two shards. If an arm leads at 240 minutes, continue the leader and the control to 540. **Success:** a paired depth-two gain whose interval excludes zero, with no hand intervention, plus a rate trajectory consistent with what the hand-tuned forks found useful: roughly `1e-4` in the middle hours. Because this is the property 69 claims needs, a tie with the control **also** counts in the controller's favour: it matched expert hand-tuning automatically.

## Implementation notes for Codex

- **Learning rate:** `_train_model` (`deep_cfr_plus.py`) sets `group["lr"]` from `regret_fit_learning_rate` each step. Add per-player rates (a two-element value, or a per-player attribute) so the controller can differ by seat. Runners currently compute one rate per iteration (for example `run_cfr_plus_30_5090.py`, around line 217); move the rule into one shared, checkpointed object so a resume restores `lr` and `r̄`.
- **Sensor:** in `_train_regret`, before and after the fit, run the regret network on the iteration's unique visited feature rows. These are already formed by aggregate-then-clip. Compute `n`, `m`, `e` against the aggregated clipped targets, weighting each set by its visit count, legal entries only. Return them in `run_iteration`'s result and write them to `training.jsonl`. This should be on by default in all trainers.
- **SGD option:** `regret_optimizer ∈ {adam, sgd}`, with momentum 0.9 and no weight decay. The probe needs the same option. Keep the strategy optimizer on Adam at `1e-3`.
- **Checkpoint compatibility:** the controller state is small (`lr`, `r̄`, last `n`/`m`/`e` per player). An old checkpoint without it starts the controller from that checkpoint's current rate.
- **Dashboard:** plot `lr` and `r` per player against iteration, with the band shaded, next to exploitability.
