# 18-claim: regret-network ablations

**Status: planned (5 October 2026).** Revised the same day after the [regret-fit probe](2026-10-05_11-20-00_18_claim_regret_fit_probe.md) and its signed follow-up: two learning-rate decay arms replace "more steps", and the table twin moves to CPU. Follows the [neural recipe ablations](2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md), whose arm O is the base recipe here.

## Summary

- **Question.** Why does the regret network make poorer use of extra samples than a table? Which change narrows the gap: a smaller fitting step, more width, or a different target?
- **Design.**
  - **On the GPU:** four arms on arm O's recipe, each changing one thing:
    - **L½:** a learning rate that decays like t^−½;
    - **L1:** a learning rate that decays like 1/t;
    - **W:** a wider network;
    - **R:** a scale-and-direction head.
  - **On the CPU, starting now:** a **table twin of arm C** on C's exact schedule. It measures the network's cost without using a GPU slot.
  - All arms are read **by cumulative sampled roots**, where the gap shows up as a difference in slope.
  - Each GPU arm has a **decision point at iteration 10,000**.
- **What it decides:** the regret network for the next 30-claim run (learning-rate schedule, steps, width, target).

## The evidence

From the neural recipe ablations (interim, 5 October) and earlier table runs, by cumulative sampled roots per player ([comparison figure](../../explainers/claim_exact_reference_comparison.md)):

| Roots per player | 5M | 10M | 20M | 40M | 80M | 100M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Table, ramp8m (O4) | 0.0048 | 0.0031 | 0.0019 | 0.0012 | 0.00084 | 0.00073 |
| Table, `exact4096` (exact average) | 0.0047 | 0.0036 | 0.0026 | 0.0018 | 0.0012 | 0.0011 |
| Neural C (O4) | 0.0070 | 0.0052 | 0.0037 | 0.0030 | 0.0024 | 0.0022 |
| Neural O (O4, call averaging) | 0.0048 | 0.0035 | 0.0027 | 0.0024 | – | – |

- **Averaging is not the gap.** By roots, ramp8m's O4 matches the exact average of the same ramp.
- **The gap is a slope.** From 40M to 100M roots, tables fall at about roots^−0.58 and neural C at about roots^−0.32.
- **Two phases:**
  - early, the gap is target noise, which call averaging (O) removes: it matches the tables up to about 10M roots;
  - late, the gap is the network.
- **The probe points at the fitting step size.**
  - At iteration 13,000, one iteration's update changes the targets by only about 0.25%.
  - The current fit (24 Adam steps at `1e-3`, batch 1,024) moves outputs by 0.5–1.8%: more noise than signal. It also disturbs player 2's unvisited sets by as much as a whole correct update.
  - 24 steps at `3e-4` to `1e-4` halve the policy distance to the target and disturb the rest less.
  - Because increments shrink roughly like 1/t while a fixed-learning-rate fit does not, this would flatten the network's slope just as observed.
- **The signed follow-up** compares each fit with the update a perfect table would make in expectation, computed exactly. At iteration 14,500:
  - **The current fit moves both players' policies away from that ideal,** at visited and unvisited sets alike.
  - **At `1e-4` and below, player 1 generalises well.** It closes a third to a half of the way at unvisited sets, which a table cannot do.
  - **Player 2 moves away at unvisited sets in every setting.** The harm is least at `1e-4` to `3e-5` with few steps, and grows with more steps. `3e-4` is noticeably worse for player 2.

Ruled out earlier:
- **bootstrapping as such** ([N/T](2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md));
- **capacity at visited sets** ([distillation](2026-10-02_13-54-40_18_claim_regret_table_distillation.md)).

## Base recipe and control

The base is **arm O** of the neural recipe ablations, unchanged:
- regret network: bootstrapped 512×512, 24 Adam steps per iteration, batch 1,024, `1e-3`;
- targets: cumulative conditional regret, aggregate then clip, plain masked MSE;
- exact call averaging;
- K ramped by iteration from 512 to 16,384 over 20,000 iterations;
- 8M-record reservoirs per player in CPU memory, online average network, and O4 every 500 iterations;
- seed 17, 20,000 iterations.

**Control:** arm O itself, from the earlier run. A rerun would not be identical because of GPU nondeterminism, so treat differences under about 10% as unresolved. Early in the earlier ablations, F/C wandered between 0.95 and 1.09.

## Arms

| Arm | Where | Change | Question it answers |
| --- | --- | --- | --- |
| **T_C** | CPU, now | **Table regrets on arm C's exact schedule** (K ramped by iteration, no call averaging), with an **exact average** | The network's exact cost on this schedule, against C |
| **L½** | GPU | Regret-fit learning rate **1e-3 × min(1, (1,000 / t)^½)**, 24 steps | Is the fixed step size what flattens the slope? |
| **L1** | GPU | Regret-fit learning rate **1e-3 × min(1, 1,000 / t)**, floored at `3e-5`, 24 steps | Does matching the decay to the shrinking increment (≈1/t) do better? |
| **W** | GPU | **1,024×1,024** regret network | Is it capacity? At 30 claims, 2,048 beat 512 late. |
| **R** | GPU | **Scale-and-direction regret head** (below) | Is the raw-MSE objective the problem? |

**T_C (table twin of C, on CPU).**
- **Why C rather than O:** the existing CPU tabular runner (Part B's) has no call averaging. C is O without call averaging, and C has finished, so the comparison is ready.
- **Why an exact average instead of O4:** on this kind of run, O4 with an 8M reservoir matches the exact average by roots. Tables make exact averaging cheap, whereas O4 on CPU takes about 15 minutes per refit.
- **The one change to the runner:** ramp K **by iteration** (512 → 16,384 over 20,000 iterations), not by time.
- **Expected time:** roughly 10–15 hours on CPU, with no GPU use.

**L½ and L1 (learning rate).**
- Both keep `1e-3` through iteration 1,000, when updates are still relatively large, then decay.

| Iteration | L½ | L1 |
| ---: | ---: | ---: |
| 1,000 | `1e-3` | `1e-3` |
| 5,000 | `4.5e-4` | `2.0e-4` |
| 10,000 | `3.2e-4` | `1.0e-4` |
| 14,500 | `2.6e-4` | `6.9e-5` |
| 20,000 | `2.2e-4` | `5.0e-5` |

- **What the signed probe says:**
  - at iteration 14,500 the best rates were `1e-4` to `3e-5`;
  - `3e-4` was clearly worse for player 2;
  - so **L1 is the probe's favourite**, and L½ is the gentler alternative.
  - Early in training a faster decay might under-fit. The probe only looked at iteration 14,500.
- **Both use 24 steps.** More steps helped player 1 a little but hurt player 2's unvisited sets a lot (−0.26, −0.47, −1.03 at 24, 96, 384 steps with `1e-4`), so the 96-step arm is dropped.
- **Cost:** unchanged.

**W (wider).** A 1,024×1,024 regret network, otherwise unchanged. Forward cost rises, mostly in the call-averaging queries; measure it in the benchmark.

**R (scale and direction).** The network has two outputs per information set I:
- **direction:** logits giving p(I, ·), a distribution over legal actions (masked softmax);
- **scale:** a log-scale s(I).

The cumulative positive regret is R̂⁺(I, a) = exp(s(I)) · p(I, a), and play is regret matching on R̂⁺, which is just p(I, ·).

- **Targets.**
  1. Rebuild the old regret as exp(s) · p.
  2. Apply the usual update: per-set mean advantage, add, clip.
  3. Split R_new into a direction target R_new / Σ R_new and a scale target log(Σ R_new + ε).
  4. If every action clips to zero, mask the direction loss, play uniform, and set the scale target to log ε.
- **Loss:** cross-entropy on direction plus mean squared error on log-scale (weight 1), on the same rows and batch as now.
- **Why it might help.**
  - What play needs is the direction; raw-regret MSE spends its effort on magnitudes, dominated by sets with large regrets.
  - A small increment barely changes the direction, so the fit's job each iteration stays small and well-conditioned. That complements L.
- **Risk.**
  - Softmax never reaches exactly zero, so watch the probability mass left on zero-regret actions.
  - Scale errors act like a small step-size error, which CFR+ tolerates.
- **Check first, on CPU:** fit R offline to `exact4096`'s saved regret tables (the distillation sources in `cfr_plus_18_offline_average_study`). It should match distillation's policy-target result at visited sets before it gets a GPU slot.

## Order, decision point and cost

| Step | What | Where |
| --- | --- | --- |
| Now | **T_C**, and **R's offline check** | CPU |
| After P finishes | **L½, L1, W** | GPU, three at once |
| Next free slot | **R**, if its offline check passes | GPU |

**Decision point at iteration 10,000** (about 45M roots). For each GPU arm, compare with O over the last four snapshots:
- if it is within ±10% of O, and its slope over 10–40M roots isn't steeper, **stop it**;
- otherwise **continue to 20,000**.

This frees slots early for arms that aren't helping.

**Cost.** Up to iteration 10,000, an arm takes roughly 3–4 hours with three sharing the card. A full run takes about 9–10 hours. **Benchmark a larger traversal batch first** (2,048, 4,096 and 8,192 roots against 512) at K≈16k. The traversal is launch-bound, so this could shorten every arm considerably, and it doesn't affect results.

**Disk:** three checkpoints of about 3 GB per GPU wave. T_C's checkpoint is small: a table and an exact average, about 1 GB. Delete the neural recipe ablations' checkpoints only after their final policies are saved separately, and only with approval.

## Measurements

As in the neural recipe ablations: O4, online and current exploitability every 500 iterations, split by seat; and per iteration, per player: regret records, distinct sets, rows per set, regret-fit loss, learning rate, steps and timing. In addition:

- **Exploitability against cumulative roots,** and the **log-log slope** over 10–40M and 40–100M roots. **The slope is the main quantity.**
- **The probe's measures, every 500 iterations, for every neural arm.** On each snapshot iteration's targets, without changing training, record:
  - the relative error at visited sets before and after the fit;
  - the policy distance to the target;
  - drift at unvisited sets, weighted by own reach.

  These show directly whether L½ and L1 make each fit cleaner, all through the run rather than at one point.
- **The signed measure at every snapshot:** the share of the way to the ideal (expected table) update, at visited and unvisited sets, for each player. It needs the exact advantage, which comes from one full-tree pass of about 5 s per player on CPU. This is the most direct record of whether each player's network generalises well or badly as training goes on.
- **Network against a shadow table.** A GPU table accumulates the same updates but is never read during play. Every 500 iterations, record the reach-weighted policy distance between network and table, by visit bin. This shows where the network's remaining error sits.
- **R:** direction and scale losses separately, and the probability mass on zero-regret actions.
- **Target noise:** the within-set spread of the advantage across repeat visits. This was planned before but not recorded (`target_noise: null`).

## How to read the results

Compare at matched roots, especially 40–100M, and on slope. Treat differences under about 10% as unresolved.

| Observation | Meaning | 30-claim consequence |
| --- | --- | --- |
| T_C far below C, with slope near −0.58 | Confirms the network is the whole gap on this schedule | Sets the target for the neural arms |
| L½ or L1 steepens the slope towards the tables | The fixed step size was the problem | Decay the regret learning rate at 30 claims. The current 30-claim recipe uses `1e-3` throughout. |
| L1 beats L½ | The decay should track the shrinking increment | Use a 1/t decay; calibrate its start at 30 claims with the same probe |
| L½ beats L1 | 1/t decays too fast and under-fits later updates | Use t^−½, or 1/t with a higher floor |
| Player 1's slope improves but player 2's doesn't, and player 2's signed share stays negative | Player 2's network generalises badly whatever the step size | More player-2 data (arm P) or better inputs (features); possibly per-player fit settings |
| W steepens it | Capacity | Use a wider regret network |
| R steepens it, with low direction loss | The raw-MSE objective was the problem | Use the scale-and-direction head |
| Shadow-table distance falls at visited sets but not at rare ones | The remaining error is generalisation to rarely visited sets | Inputs (features) and coverage, not fitting |
| Nothing moves the slope | Accumulation in a shared network is itself the limit | Replaying past increments, or periodic re-anchoring |

Combinations (for example the better L arm with W, or with R) come in a later wave, once single effects are known.

## Implementation notes for Codex

- **GPU arms:** extend the neural recipe ablations runner, with each arm a configuration:
  - L½ and L1: a regret learning-rate schedule (`constant`, `inverse_sqrt` or `inverse`, with base, start iteration and floor);
  - W: a hidden-size option;
  - R: a regret-head option (`raw` or `scale_direction`).

  Log the learning rate and steps used in every iteration.
- **The probe's measures at snapshots:** reuse [`probe_cfr_plus_18_regret_fit_steps.py`](../../../scripts/probe_cfr_plus_18_regret_fit_steps.py)'s metrics, including the signed share to the ideal (`exact_advantage`, `dense_raw_regrets`), applied to the iteration's real fit: measure before and after it. Don't run extra fits. Note the traversal's ±1 payoff units, and include hand-type multiplicities in all chance weights.
- **T_C:** the Part B tabular runner ([`run_cfr_plus_18_root_schedules.py`](../../../scripts/run_cfr_plus_18_root_schedules.py)) with a K schedule indexed by iteration, matching `roots()` in the ablations runner. Exact average, exact evaluation every 500 iterations, CPU only.
- **R:**
  - Add a scale output to the regret MLP.
  - `current_policy_dense`, the traversal policy and the call-averaging queries all use the direction head.
  - The bootstrapped old value is exp(s) · p.
  - Run the offline check first.
- **Shadow table for neural arms:** a GPU table updated with the same per-set means, never read during play.
- **Benchmark** the traversal batch sizes, and each arm's seconds per iteration alone at K≈512, 4,096 and 16,384.
