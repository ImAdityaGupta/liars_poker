# 18-claim: is the late player-2 rise saveable? (C continued at a lower regret learning rate)

**Status: complete (5 October 2026).** A short continuation of arm C of the [neural recipe ablations](2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md), motivated by the [regret-fit probe](2026-10-05_11-20-00_18_claim_regret_fit_probe.md).

## Summary

- **What we see.** In C, the exploitability due to **player 2's strategy** (the "first-player contribution" on the 8775 dashboard: the best responder moves first) turned up late: from 0.93 × 10⁻³ at 16k iterations to 1.42 × 10⁻³ at 20k. O shows the same from 12k. Player 1's contribution keeps falling in every arm.
- **What the probe suggests.** At iteration 14,500, every regret fit with the current settings (24 Adam steps at `1e-3`) moves player 2's policy **away** from the ideal update at the sets it gets no data for. At `1e-4` the harm is 4–5× smaller.
- **Question.** If we lower the regret learning rate now, does player 2's contribution turn back down? Or has training entered a regime the step size can't fix?
- **Design.** Two continuations of C from its 20,000-iteration checkpoint, 4,000 iterations each, identical except for the regret learning rate:
  - **C+lo** at `1e-4`;
  - **C+hi** at `1e-3`, as now (control).
- **Cost.** About 3 hours on the GPU alongside O and P. **One rolling checkpoint per fork**, rewritten every 500 iterations: about 3 GB each once the first write occurs.

## Design

| | C+lo | C+hi (control) |
| --- | --- | --- |
| Start | C's `latest_checkpoint.pt` at iteration 20,000: networks, Adam states, RNG state, both 8M reservoirs, online average network | same |
| Regret learning rate from iteration 20,001 | **`1e-4`**, set on the **regret optimizers' parameter groups**, keeping their Adam state | `1e-3` |
| Average-network learning rate | `1e-3`, unchanged: the strategy optimizers are not touched | same |
| Everything else | As C: 24 steps, batch 1,024, K=16,384 (the ramp's end value), no call averaging, online average network and O4 every 500 iterations | same |
| Length | 4,000 iterations, to 24,000 | same |

**Why a control.** GPU nondeterminism and the shape of C's curve after 20k are both unknown. C+hi shows what simply continuing does; C+lo shows what changing the step size adds.

**Why only the regret network.** The average network and O4 stay exactly as in C, so any change is in the iterates.

## Measurements

Every 500 iterations, as in the ablations, the exact exploitability **split by seat** (v* = 0.5373) of:
- **the current policy** (the regret network's regret-matched policy). **This is the responsive measure:** it shows the iterates themselves, with no averaging lag;
- **the O4 average**, the number we care about. The average responds with a lag. At 24k, the last 4,000 iterates carry about (24² − 20²) / 24² ≈ 31% of the linear average's weight, so a real change in the iterates appears in O4 diluted by about a factor of 3.
- **the online average.**

If the runner already has the signed-probe hook from the regret-network ablations, also record the signed share to the ideal update at each snapshot. It isn't required.

## How to read the results

Focus on player 2's contribution (the first-player contribution), current policy first, then O4.

| Observation | Meaning | Consequence |
| --- | --- | --- |
| C+lo's player-2 contribution falls below C+hi's and the gap persists across snapshots, first in the current policy, then in O4 | **Likely saveable** by a smaller step in this late regime | Supports the L½/L1 arms. A lower late learning rate becomes a candidate for continuations and for the 30-claim recipe, subject to its own calibration. |
| Both rise | Step size isn't the cause, or not the only one | Look at player 2's data (arm P) and inputs (features); per-player fitting |
| Both fall | Continuing alone reverses the rise: C's late turn was noise or transient | Treat late rises with caution; compare over longer windows |
| C+lo improves player 2 but worsens player 1 | `1e-4` is too small for player 1 here | Per-player learning rates, or a gentler decay (L½) |

**This is a short signal.** Eight snapshots per fork, and both the current policy and the O4 fit fluctuate from snapshot to snapshot. Compare the **full seat-specific curves** of the two forks, and ask whether the gap between them **persists across snapshots**, not whether any single point moved.

**Keep the verdicts modest.**
- If C+lo improves player 2, that supports lowering the regret learning rate **in this late regime**.
- It does not by itself establish that fitting noise caused the rise, or that `1e-4` is the right rate elsewhere: the probe used O at 14,500, while this fork starts from C at 20,000.
- The L½ and L1 arms test the schedule from the start of a run. A 30-claim decision needs its own calibration.

## Implementation notes for Codex

- **Runner:** [`run_cfr_plus_18_neural_recipe_ablations.py`](../../../scripts/run_cfr_plus_18_neural_recipe_ablations.py), with three small options:
  - `--resume-from <checkpoint>`: load a checkpoint into a **new** run directory. Never write to C's directory.
  - `--regret-lr <value>`: set the regret optimizers' learning rate after loading, keeping their Adam state.
- **Checkpoints:** the runner writes one atomic rolling checkpoint per fork at each 500-iteration snapshot. This uses the same steady-state disk as a single midpoint checkpoint, with less lost work after a VM restart. It stages one extra 3 GB file temporarily during each rewrite. The two forks and the original run share the checkpoint and O4 fit locks, so their large writes and GPU refits do not overlap.
- **Run directory:** `artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_20261005-051513_continuations/{C_plus_lo,C_plus_hi}`, each with its own manifest recording the source checkpoint, its iteration, the learning rate and the length.
- **If interrupted,** resume each fork from its latest rolling checkpoint, or from C's 20,000 checkpoint before the first fork snapshot. Run [`start_cfr_plus_18_c_continuations.sh`](../../../scripts/start_cfr_plus_18_c_continuations.sh) from the VM repo with the same run directory.
- **C's source checkpoint** is preserved by a hard link: `r4_s4_h2_hp2pt_ss_20261005-051513_continuations/source_C_20000_checkpoint.pt`. It survives the supervisor's cleanup of wave-1 checkpoints when P starts, at no extra disk cost. Keep it until both forks finish.
- **Learning rates:** each manifest records the fork's regret rate. The runner sets that rate on the loaded regret optimizers and leaves the strategy optimizers at the source checkpoint's `1e-3`. Changing `trainer.learning_rate` alone would not change the loaded Adam optimizers.
- **Dashboard:** VM port 8776; local port 18776 after restarting `scripts/tunnel_vm_dashboards.ps1`.
- **Resources:**
  - GPU: two more processes at about 1–1.5 GB each, alongside O and P.
  - CPU memory: each process loads its own copy of C's reservoirs, about 3 GB.
  - Disk: one 3 GB rolling checkpoint per fork, plus snapshots. The runner's checkpoint guard needs the staged checkpoint's size plus 2 GB free, and arm O's own rolling checkpoint needs the same at every snapshot. Free space was 14 GB at launch; the shared lock prevents overlapping staged writes.
  - Stagger O4 refits with the other arms.
- **Evaluation:** the same CPU exact-evaluation workers; add the current-policy evaluations at every snapshot.

## Results

Both forks completed 24,000 iterations, with all eight current, online-average and O4-average snapshots exactly evaluated. The rates changed training cost little: measured training time was 564.0 minutes for C+lo and 563.6 for C+hi, including the shared first 446.7 minutes before the fork.

| Policy | C at 20k | C+lo at 24k | C+hi at 24k |
| --- | ---: | ---: | ---: |
| Current exploitability | 0.01995 | **0.01636** | 0.02453 |
| Online-average exploitability | 0.00665 | 0.00741 | **0.00547** |
| O4-average exploitability | 0.00240 | 0.00262 | **0.00235** |
| O4 first-player contribution (`p_first − v*`) | 0.00142 | 0.00189 | **0.00145** |

The lower rate improved the **current** policy at every matched snapshot. Its final exploitability was 0.00817 below C+hi's, and its first-player best-response win rate was 0.55018 versus 0.55376. This is consistent with the regret-fit probe's finding that smaller steps disturb the current player-2 policy less.

But the objective is the **average** policy, and that moved the other way. C+lo's O4 estimate was worse at seven of eight snapshots; over the last five snapshots it averaged 0.00267 versus C+hi's 0.00239. At 24k the gap was 0.00028 (about 12%). C+lo's online average also finished worse. The O4 player-2 contribution rose from about 0.00142 at the fork to 0.00189, while C+hi stayed near 0.00145. The lower rate did **not** rescue the late rise in the average policy.

The exact evaluations have no Monte Carlo error, but this is one training seed. The O4 gap is small enough that a repeat could change its magnitude, and the two average networks are trained on different trajectories and reservoirs. A better final current strategy need not imply a better linear average of all the intervening strategies. These results argue against adopting `1e-4` as a late-rate fix for the average-policy objective on this evidence alone. They do not invalidate the one-step probe or rule out a smoother schedule, per-player rates, or a different averaging fit.
