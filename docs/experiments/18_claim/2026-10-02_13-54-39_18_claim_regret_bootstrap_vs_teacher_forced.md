# 18-claim: bootstrapped versus teacher-forced regret networks (N/T)

**Status: complete (results written 5 October 2026).** Both arms reached 24,000 iterations: N in 549 measured minutes and T in 568, sharing the RTX 4060 Ti. Exact exploitability was measured every 250 iterations. [Results](#results-complete-24000-iterations-per-arm).

## Verdict

- **The hypothesis is rejected. Bootstrapping is not what holds the regret network back.** Teacher forcing made things *worse*. T's average was 2.4× N's at 1,000 iterations and still 1.5× at 24,000 (0.0042 against 0.0028).
- **N did not turn up late.** With an exact average, the bootstrapped network kept improving to 24,000 iterations, ending at its best value, 0.0028. It is slowing down, though: its log-log slope went from −0.36 (4k–12k) to −0.19 (18k–24k).
- **The gap to the table widens.** N/`exact4096` went from 1.8× at 4k iterations to 2.6× at 24k, because the table keeps falling at about −0.5.
- **N's network is far from its true regrets and plays better anyway.** At sets visited at least once per iteration, N's network policy differs from its shadow table's by a total variation of 0.1–0.34, and the gap grows over time. T's network reads its table almost exactly at those sets (0.002–0.008). So matching the true cumulative regret is not what makes a good neural CFR+ iterate.
- **What this means:**
  - **keep bootstrapped targets** (the 30-claim runs already use them);
  - the regret network's remaining cost is how it fits, not that it builds on its own output. This fits the [distillation](2026-10-02_13-54-40_18_claim_regret_table_distillation.md) verdict: raw-regret MSE at visited sets, and poor fits at rarely visited sets;
  - **the late rise in the CPU neural run is now unexplained.** It didn't reproduce here (see below).

## Summary

- **Why neural CFR+ trails the table.** At K=4,096, neural regrets are about 1.6× worse than a table once O4's averaging cost is removed. Both neural runs also get **worse** late: K=4,096 after about 15k iterations, K=1,024 after about 23k. Averaging has been ruled out as the cause of the late rise. O4 is still 1.24× the exact average on a 31.5k-iteration table run ([long-run check](2026-10-02_12-29-46_18_claim_average_fit_long_run_check.md)).
- **Hypothesis.** The network builds each target from its own previous output (**bootstrapping**). Each fit's errors are therefore never corrected, and they pile up. The true regrets stay bounded, so the accumulated error grows relative to the signal until the policies it produces get worse.
- **Test.** Two neural runs with identical settings and an exact average:
  - **N (bootstrapped)**, as now;
  - **T (teacher-forced)**, where the network is refitted each iteration to the true cumulative regret kept in a table.

  Both also keep that table as a **shadow**, so the network's accumulated error can be measured directly over time.

  Both arms run concurrently on the GPU to 24,000 iterations, with snapshots every fixed number of iterations (at least 5 minutes apart).
- **What it decides.**
  - If T matches the table and doesn't rise while N does, bootstrapping is the cause, and the 30-claim method needs a regret target that doesn't build on its own output.
  - If T also lags or rises, the network is the problem as a reader of regrets, and the fix lies in fitting (for example, a learning rate that decays over the run).

## Background: what bootstrapping does

### How a table and the network update regrets

At every iteration, both see the same sampled conditional advantage ĝ at the information sets visited that iteration. For player 1 that is about 4,000 of roughly 400,000 reachable sets.

- **Table.** R(I) ← max(0, R(I) + ĝ(I)) at visited sets. Every other row is left exactly as it was.
- **Network (bootstrapped).** The target at visited sets is max(0, R̂(I) + ĝ(I)), where R̂ is **the network's own current output**. The fit is 24 Adam steps on batches of 1,024 rows drawn from this iteration's visits. The previous targets are discarded. The network is the only record of the cumulative regret.

Each fit is imperfect in two ways:

1. **Partial fits at visited sets.** Twenty-four steps at batch 1,024 is about half a pass over player 1's roughly 52,000 visit rows. An information set's share of the gradient is proportional to how often it was visited. Rarely visited sets receive only part of their increment, or none.
2. **Changes at unvisited sets.** The weights are shared, so fitting the visited sets also moves the outputs at the roughly 99% of sets that were not in the loss. The Part C audits measured this: at unvisited sets the network moves the policy by a third to a half of a true step. For player 2, those moves are unrelated to the correct update.

Because the next target starts from the network's output, **neither error is ever corrected.** Nothing in the method remembers the true sum.

### Why this could get worse over time

- **The signal stays bounded.** Regret-matching+ bounds the positive cumulative regret at an information set by about √T. With exact updates it typically settles or oscillates: dominated actions are clipped to zero, and the best action stops gaining once the policy stops playing worse actions. With sampled updates, the overall scale of an information set's regrets can drift. The policy depends only on ratios, so nothing pulls the scale back, and noise can make it grow roughly like √t. Either way, the signal grows no faster than about √t.
- **The accumulated error keeps growing.** Each fit adds an error that stays in the network. Random per-fit errors add up like a random walk, about √t. Systematic ones, such as the same rarely visited sets always under-updated, add up like t.
- **So the ratio of error to signal does not shrink, and may grow.** A table has none of this error. Part B showed that the average responds within a few hundred iterations when iterate quality falls ([step-early](2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md#order-matters-the-average-forgets-old-phases-quickly)). Growing error would therefore make the average turn upward instead of levelling off.
- **It also explains the order of the turns.** Accumulated network error overtakes sampling noise sooner when sampling noise is small. K=4,096 turned at about 15k iterations, K=1,024 at about 23k.

This is a hypothesis. The Part C audits measured single updates at about 2k and 6k iterations, which cannot show accumulation.

## Design

### Arms

All arms use seed 17 and the 18-claim game (`ranks=4, suits=4, hand_size=2`, claims `RankHigh`, `Pair`, `TwoPair`, `Trips`, suit symmetry). They use the recipe of `neural_o4_k4096`:

- K=4,096 roots per player;
- cumulative conditional regrets, aggregate then clip, plain masked MSE (`regret_positive_weight=0`);
- 512×512 regret networks, learning rate `1e-3`, batch 1,024, 24 regret steps per update, 4,000,000-row regret buffer;
- batched `gpu_native` traversal with traversal batch 512.

| Arm | Regret store | Network is fitted to | Who plays | Averaging |
| --- | --- | --- | --- | --- |
| `exact4096` (exists) | table | n/a | table | exact linear average |
| **N: bootstrapped** | network, **plus a shadow table** | max(0, own output + ĝ), as now | network | exact linear average of the network's policy |
| **T: teacher-forced** | network, **plus a shadow table** | **the shadow table's updated value** at each visited set | network | exact linear average of the network's policy |

**The shadow table.** It accumulates the same ĝ as the network sees, using the table update above: per-set mean over the iteration's visits, then clip, exactly as in `TabularRegretFork._train_regret`.
- In both N and T it never affects play. The network plays and generates the data.
- In T it supplies the fit targets.
- In N it is used only for measurement: it is the true CFR+ regret of the sequence of policies N actually played. The gap between N's network and its shadow table is N's **accumulated error**, measured directly.

N and T differ in one thing only: **the target** the network is fitted to. They have the same fit budget, the same per-visit rows, the same partial fits and the same interference at unvisited sets. The difference is whether a later fit can overwrite an earlier error with the true value.

**Averaging.** Both arms use the exact own-reach-weighted linear average of the policy the network actually played, which is the same averaging as `exact4096`. This makes all three arms directly comparable, without O4's roughly 1.2× and its seed noise. No online average network, strategy reservoir or O4 refit is needed.

### Hardware and coordination

**Both arms run on the GPU, at the same time, in separate processes.** This follows Part C, where four CUDA arms shared the RTX 4060 Ti 16 GB in separate tmux sessions ([`launch_cfr_plus_18_regret_noise.sh`](../../../scripts/launch_cfr_plus_18_regret_noise.sh)).

- **On the GPU, per arm:**
  - traversal (the Part C CUDA path);
  - the regret fit;
  - the shadow table (2¹⁸ histories × 10 rank-count hands × 19 actions, about 200 MB);
  - the exact average (below).
- **Memory.** Each arm needs about 2–3 GB: the 4M-row regret buffer, the table, the float64 average sum (about 400 MB), the dense current policy and the CUDA context. Two arms fit comfortably in 16 GB.
- **On the CPU:** only exact exploitability evaluation. Snapshots are written to disk and evaluated by separate CPU worker processes, as in Part B and Part C. Two evaluator workers should keep up; the cadence below gives each arm two evaluations per snapshot.
- **Sharing the card.** Two processes slow each other, and not necessarily equally. That doesn't bias the comparison, because everything is compared **by iteration**, and the stopping rule below is in iterations. The [distillation experiment](2026-10-02_13-54-40_18_claim_regret_table_distillation.md) can share the card too, for the same reason. Expect it to slow N and T while it runs.

**Making the exact average fast on the GPU.** On CPU in `exact4096`, the exact average took about 1.05 s per iteration, more than everything else combined. Most of that is `DenseTabularPolicy.recompute_likelihoods`, a Python loop over all 262,144 histories. Each iteration needs:

1. the network's dense current policy: a forward pass over 2.6M (history, hand) rows on the GPU, a fraction of a second;
2. own reach for both players: replace the loop with a GPU computation that processes histories **one depth (claim count) at a time**, 18 vectorised steps;
3. the float64 accumulation, also on the GPU.

The implementation uses a batched GPU recurrence for own reach. In the smoke test, its reach arrays matched `DenseTabularPolicy.recompute_likelihoods` exactly (maximum absolute error 0). Resumed smoke runs reached iteration 300 for both arms and wrote diagnostics. The initial concurrent 50-iteration benchmark took about one measured minute per arm, roughly 1.2 seconds per iteration; 24,000 iterations is therefore estimated at about eight hours of measured work per arm before snapshot/evaluation overhead.

### Stopping rule and cadence

**For this experiment, stop at a fixed iteration count: 24,000 iterations per arm.** The rise starts at about 15k iterations, so this leaves room past it. With a shared GPU, measured time differs between the arms for reasons unrelated to the method, and everything is compared by iteration.

**Snapshots every 250 iterations**, the same for both arms, based on the concurrent smoke benchmark. At the observed rate this is about five minutes of measured training between snapshots. The runners record actual timing so this can be checked during the run. The rolling checkpoint is atomically replaced at each snapshot; policy snapshots are deleted after their exact evaluation completes.

At every snapshot, each arm:

- writes its **exact average** and its **current policy** (the network's regret-matched policy) for CPU evaluation of exact exploitability;
- computes the **accumulation diagnostics** below on the GPU, where everything they need is already in memory, and appends them to its metrics file.

A rolling checkpoint every 10 snapshots is enough; checkpoints are only for resuming.

### Measurements

**Exact exploitability** of the exact average and of the current policy, at every snapshot.

**Accumulation diagnostics**, at every snapshot, for each player:

| Quantity | Definition | What it shows |
| --- | --- | --- |
| Regret scale | Reach-weighted mean over sets of Σₐ R⁺_table(I, a) | Whether true regrets are flat or grow like √t |
| Accumulated error | Reach-weighted mean over sets of Σₐ \|R̂_net(I, a) − R⁺_table(I, a)\| | How far the network has drifted from the true sum |
| Relative error | Accumulated error ÷ regret scale | **The quantity the hypothesis is about** |
| Policy gap | Reach-weighted total variation between the network's and the table's regret-matched policies | The same error, in policy terms |

Reach means the current policy's reach times chance. Report each quantity by expected-visit bin (<0.1, 0.1–1, 1–10, ≥10 visits per iteration), as in the Part C audits. In T, the policy gap is how well the network reads a table it is trained on. In N, it is that reading error plus everything that has accumulated.

**Timing** per iteration: traversal, fit, shadow-table update, averaging and diagnostics. These tell us what the 30-claim version would cost.

## Results (complete, 24,000 iterations per arm)

![N/T: exploitability by iteration, and each network's policy gap to its shadow table](../../figures/experiment_cfr_plus_18_regret_bootstrap_teacher_forced.png)

- **Left:** exact exploitability of the exact average, with the table (`exact4096`) and the earlier CPU neural run with O4 averaging (`neural_o4_k4096`) for reference.
- **Middle and right:** for each player, the reach-weighted total variation between the network's regret-matched policy and its shadow table's, by how often a set is visited per iteration.

Data: [`cfr_plus_18_regret_bootstrap_teacher_forced_20261002`](../../data/cfr_plus_18_regret_bootstrap_teacher_forced_20261002); figure: [`plot_cfr_plus_18_regret_bootstrap_teacher_forced.py`](../../../scripts/plot_cfr_plus_18_regret_bootstrap_teacher_forced.py).

### Exploitability of the exact average

| Iteration | N (bootstrapped) | T (teacher-forced) | Table (`exact4096`) | CPU neural, O4 average | N ÷ T | N ÷ table |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0105 | 0.0258 | 0.0053 | 0.0113 | 0.41 | 2.0× |
| 4,000 | 0.0051 | 0.0114 | 0.0028 | 0.0051 | 0.45 | 1.8× |
| 8,000 | 0.0038 | 0.0071 | 0.0021 | 0.0040 | 0.53 | 1.8× |
| 12,000 | 0.0035 | 0.0055 | 0.0015 | 0.0032 | 0.63 | 2.2× |
| 15,000 | 0.0033 | 0.0048 | 0.0014 | 0.0029 | 0.69 | 2.5× |
| 20,000 | 0.0028 | 0.0043 | 0.0012 | 0.0048 | 0.65 | 2.3× |
| 24,000 | **0.0028** | **0.0042** | 0.0011 | (ended at 20.9k: 0.0047) | 0.67 | 2.6× |

Reference values are the nearest snapshot, always within 250 iterations, except for the CPU run's last row.

- **N against the earlier CPU neural run.** N tracks the CPU run with O4 almost exactly up to about 15k iterations. Then the CPU run turns up to 0.0047 while N keeps falling.
  - The planned expectation was that N would be about 1.15× *below* the CPU run, since exact averaging removes O4's cost. It isn't. Different traversal randomness (GPU against CPU) is one candidate; one seed per run can't say.
  - Exact averaging rules out the averaging itself as the cause of the late rise, but it does not rule out an interaction between O4 and a neural trajectory: the earlier 1.24× check was on a table run. N has no strategy reservoir, so O4 can't be rerun on N to test this.
- **T falls faster but from far higher.** T's slope was −0.67 over 4k–12k, against N's −0.36. The ratio closes from 2.4× to 1.5× by 15k iterations, then stays there: both arms slow to −0.19 over 18k–24k. Nothing suggests T would overtake N in a feasible run.
- **N against the yardstick.** The design expected N at about 1.6× the table from 4k to 12k iterations. It was 1.8–2.2×.

### Current policies

| Iterations | N current (median) | T current (median) |
| --- | ---: | ---: |
| 0–2,000 | 0.059 | 0.074 |
| 4,000–8,000 | 0.039 | 0.038 |
| 10,000–16,000 | 0.040 | 0.030 |
| 18,000–24,000 | 0.038 | 0.028 |

From about 10k iterations, **T's individual iterates are better than N's, yet T's average stays 1.5× worse.** The linear average weights later iterates more, so this isn't just T's poor start. N's iterates are individually worse but **average out better**.

### Exploitability by seat (v* = 0.5373)

| Arm, iteration | Responder gain against player 2's strategy | against player 1's strategy | Player 2's share |
| --- | ---: | ---: | ---: |
| N, 4k | 0.0022 | 0.0029 | 44% |
| N, 12k | 0.0017 | 0.0018 | 48% |
| N, 24k | 0.0014 | 0.0014 | 51% |
| T, 4k | 0.0038 | 0.0076 | 34% |
| T, 12k | 0.0019 | 0.0036 | 34% |
| T, 24k | 0.0013 | 0.0029 | 31% |

**T's extra exploitability is almost all in player 1's strategy.** By 24k, T's player 2 is as good as N's (0.0013 against 0.0014), while its player 1 is twice as exploitable.

### Network against shadow table

Reach-weighted total variation between each network's policy and its own shadow table's. The full series, including regret scales and relative errors, are in `diagnostics.jsonl`.

| Arm, iteration | P1, <0.1 visits | P1, 1–10 | P1, ≥10 | P2, <0.1 | P2, 1–10 | P2, ≥10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N, 1k | 0.015 | 0.134 | 0.109 | 0.051 | 0.166 | 0.097 |
| N, 24k | 0.001 | 0.213 | 0.174 | 0.032 | 0.337 | 0.085 |
| T, 1k | 0.087 | 0.022 | 0.018 | 0.114 | 0.033 | 0.016 |
| T, 24k | 0.017 | 0.003 | 0.008 | 0.061 | 0.006 | 0.002 |

- **N drifts from its table where data is plentiful**, and the drift grows: player 2, 1–10 visits, went from 0.17 to 0.34. Relative regret error there is 0.6–0.8 and also rising. This is the accumulation the hypothesis predicted. **It just doesn't hurt the way the hypothesis assumed.**
- **T reads its table almost perfectly at visited sets** but less well at rarely visited ones, up to 0.06 for player 2.
- **Regret scale grows in both arms** (for example, T's player 1 at ≥10 visits: 37 → 157). This confirms that true cumulative regrets keep growing, roughly like √t, rather than settling.

### Why might teacher forcing be worse? (hypotheses, not tested)

1. **Open loop against closed loop.**
   - **In N, the network is the regret accumulator.** Whatever it plays, the next increment is measured against that play and added to the network's own output, so its errors get answered by the CFR+ dynamics at the next visit.
   - **In T, the correction goes into the table** and only reaches play through a fit. A *systematic* reading error, the same wrong generalisation every iteration, is never corrected and doesn't average out.
   - This would explain why T's iterates are individually better but average worse.
2. **Harder targets.** T must reproduce the whole cumulative table every iteration: large, growing values (scale up to about 270), with the same 24 steps. N only adds a small correction to its own output. Early on, T's fits at rarely visited sets are poor (TV 0.09–0.11), and that is where T's early iterates are worst.
3. **Why player 1 specifically** is open. Player 1 has 5× the visit rows of player 2, so its targets dominate each fit's loss. One guess is that interference between its many targets hurts more where its strategy matters most.

### What this changes

- **Belief 6 in the [index](../README.md)** (bootstrapped errors accumulate and cause the late rise) is refuted for the gap. The late rise is open again: the candidates are O4 together with a neural trajectory, the CPU traversal path, or seed noise.
- **For improving the regret network**, the levers are the fit itself:
  - normalised or policy-style targets (distillation found raw MSE was the problem at visited sets);
  - inputs that generalise to rare sets ([claim-probability features](2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md));
  - more data for player 2 (the same doc's arm P).
- **Teacher forcing from a table** isn't usable at 30 claims anyway (no table fits). This result means we don't need it.

## How to read the results

| Observation | Interpretation | Next step |
| --- | --- | --- |
| T ≈ `exact4096` and keeps falling; N trails and turns up; N's relative error grows over time and T's does not | **Bootstrapping is the cause.** The network can read regrets well but cannot accumulate them. | Design a target that does not build on the network's own output, such as fitting to a replay of increments or periodically re-anchoring. The [discounting rerun](2026-09-30_00-55-09_18_claim_tabular_discounting.md#interpretation) shows plain CFR fails on our increments, so a replay method needs reach-weighted increments or a DCFR-style rule. |
| T and N are similar, both trailing the table; relative error is flat | The cost is **the network as a reader** (capacity or per-update fit), not accumulation. | Use the [distillation experiment](2026-10-02_13-54-40_18_claim_regret_table_distillation.md) to separate capacity from fitting; try per-update fixes (one row per set, more steps, extra player-2 roots). |
| Both turn up late, and N's relative error grows | Error growth that teacher forcing does not remove: per-fit error itself grows as training goes on. | Decay the regret learning rate over the run, or rescale targets to a constant size. |
| Neither turns up | The earlier rise needed something these arms lack: the O4/online-average path, or seed noise. | Re-check with O4 on N's snapshots before acting. |
| T is between the table and N | Both contribute. | N ÷ T is the share that a non-bootstrapped target could recover. |

**Expected levels at matched iterations.** From the earlier runs, N should be about 1.6× `exact4096` from 4k to 12k iterations (neural with O4 at 1.85×, divided by O4's ~1.15×). That is about the level of a table with K≈1,500 ([yardstick](2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md#a-yardstick-for-the-regret-network)). If N lands well below that, the exact average itself interacts with the neural trajectory, and that should be understood first.

## Implementation notes for Codex

**Reuse existing code; one trainer with an option.**
- `TabularRegretFork` already owns a compact 18-claim regret table, its key function and the clipped per-set mean update.
- `DeepCFRPlusTrainer` owns the regret networks and their fit.
- `ExactAverageTabularDiscountTrainer.accumulate_exact_average` is the observer. It currently compiles the table's policy; N and T must compile the **network's** policy instead (`DeepCFRPlusTrainer.current_policy_dense`, on the GPU).

A single option such as `regret_target_source={"bootstrap", "table"}` covers both arms.

**Where the target's old value comes from.** The traversal reads regrets once (`regret_values_tensor`). It uses them both for the policy and as the "old" value in each stored target, old + ĝ. Here the network sets the policy, so stored targets are network-old + ĝ. Each iteration, before fitting:

1. Recover ĝ per visit row as stored target − network output at that row. The network is frozen during traversal, so this is exact.
2. Update the shadow table: per-set mean of (table-old + ĝ) over the visits, then clip.
3. **N:** fit to the stored targets, as now. **T:** replace each row's target with the updated table value at its set, then fit with the same steps, batch and rows.

**GPU path.**
- Start from the Part C CUDA arms in [`run_cfr_plus_18_neural_o4_cpu.py`](../../../scripts/run_cfr_plus_18_neural_o4_cpu.py), with an option for the exact average and the shadow table.
- `TabularRegretFork` currently insists on CPU. The shadow table needs a CUDA variant of its key function and update, which are plain indexing.

**Implementation.** `scripts/run_cfr_plus_18_regret_bootstrap_teacher_forced.py` subclasses `DeepCFRPlusTrainer`. It stores the shadow table and visit counts on the GPU, keeps an exact own-reach linear average, writes a rolling checkpoint every snapshot, and emits training and binned network/table diagnostics. Current and average policies are saved temporarily for exact CPU evaluation, then removed so disk use stays bounded. The focused dashboard is served on VM port 8770; the existing overview on 8765 discovers both arms from their logs.

**Launch order.**
1. **Benchmark:** completed concurrently on the GPU; the initial 50 iterations established the snapshot cadence.
2. **Smoke test:** completed for both arms through iteration 300, including exact evaluation, diagnostics and resume. The reach parity check passed exactly.
3. **Full launch:** N and T were started in separate tmux sessions on 2 October 2026. Exact evaluators are spawned separately. The focused dashboard is at VM port 8770, and the VM overview on port 8765 discovers both runs. At initial verification, both arms were progressing, each rolling checkpoint was about 613 MiB, GPU use was about 13 GiB of 16 GiB, and the VM had about 13 GiB disk free. Monitor disk and GPU use as snapshots/evaluations begin.

**Checks before launch.**
- The shadow-table update must match `exact4096`. If the policy is read from the shadow table instead of the network, the trainer should reproduce `exact4096`'s first few iterations.
- The GPU reach computation must match `recompute_likelihoods` exactly on a few random policies.
- Checkpoints must include the shadow table and the exact average sum, so runs can resume. Keep one rolling checkpoint per arm; the table and average add about 600 MB each.

**Leave alone.** No online strategy network, reservoir or O4 refits in these arms. Evaluation runs on CPU, outside the training processes.
