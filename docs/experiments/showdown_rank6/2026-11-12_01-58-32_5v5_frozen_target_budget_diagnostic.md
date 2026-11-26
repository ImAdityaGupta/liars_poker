# 5v5: does more local search materially change the training targets?

## Question and scope

The recent opening diagnostic showed a large benefit from increasing opening
updates, but increasing updates everywhere during deployment did not clearly
help. That does **not** establish whether stronger search would produce better
training targets. This experiment holds the network and input positions fixed
and measures that missing comparison.

Both cold learners have been asked to save and pause at their current round
boundaries. This is a finite diagnostic; neither learner automatically resumes
afterward. No new cold training run is launched.

## Frozen input

- Network: broad-search A, **round 57**, from `pbs_depth_A_20261111`.
- Same 2,664-input CALL-residual model, fixed P1/P2 heads and weights throughout.
- **256 unique held-out PBSs** from its saved replay, selected with seed 8111257.
- 77 self-play positions and 179 internal-query positions. All are excluded
  from fitting by the existing validation split.
- Eighteen groups of latest claim and acting player cover early, middle and
  late positions. Only actor/claim combinations actually present in the saved
  data are used. Early/middle groups happen to be P1 to act; later groups
  include both players. There are no fabricated actor swaps in the measurement.
- This is a deliberately spread diagnostic panel, **not** a sample weighted
  by whole-game visitation frequency. Report strata as well as the total.
- Exclude the unique opening and the final forced-CALL position. Local depth
  stays at A's existing adaptive 2/3/4-ply setting (shortened near the end).

The compact input is 9,595,763 bytes (9.15 MiB); it includes the network and the
selected PBSs, not the full replay/checkpoint. Identical SHA256 on both GPUs:

`95b422ba2f84427d850a003449523f12b3c4bb90eb07bf1486065597435fa9e2`

## Comparison

Every position is independently solved at **512, 1,024, 2,048 and 4,096**
updates. All solves start from the same default initialization. Depth, legal
actions, model, beliefs, alternating updates and modified CFR-AVG are fixed.
Neural residuals refresh every four updates; exact CALL calculations,
counterfactual masses and output projection stay fresh.

Targets are the production training targets: value of the final averaged
local strategy, with freshly evaluated neural values at its average-belief
frontier. They are **not** the value of one sampled private iterate. Root
average action probabilities also describe the marginal action mixture from
linearly sampling a private iterate at this local root.

For each budget record:

1. Frozen network prediction error against the newly computed targets.
2. Target changes between adjacent budgets and relative to 4,096.
3. Root strategy total variation, modal-action changes and CALL frequency.
4. Runtime by claim group, local depth and budget.

Value error uses the existing fit weighting: 90% blocker-corrected posterior
plus 10% counterfactual coverage weight, separately for each seat, then equal
weight across seats and PBSs. Policy changes use the acting player's actual
posterior. Also record the value of the root-policy difference under the same
4,096-update action values; this is only a local descriptive diagnostic.

**4,096 is a higher-compute reference, not an oracle.** These comparisons
cannot establish Nash exploitability, whole-game improvement, or the accuracy
of the underlying neural continuation values. A large target change would
support investing in stronger labels; a small change would shift attention
toward the continuation model, distribution and deeper search.

## Correctness and execution

Driver: `scripts/pbs_target_budget_diagnostic.py`.

- Two focused CPU tests pass: target extraction agrees with the production
  solver, policy-weighted action values match root values, rerunning budgets
  resets state, and the panel is unique, held out and partitioned correctly.
- Each GPU runs a full-size 5v5 eager/CUDA-graph gate for both actors and depths
  2/3/4, including independent reruns and root-value consistency, before the
  measurement. Gate failures stop the job.
- The two machines' production solver source hashes match.
- Work is partitioned by PBS group. Each position receives all four budgets
  on one GPU; no budget is confounded with the machine running it.
- Fresh solves reuse CUDA graph allocations, but not regrets from another
  budget. Production target extraction mutates solver buffers, so independent
  solves avoid accidentally continuing from a modified state.
- Per-group raw outputs and JSON metrics are saved as each group completes.
  Interrupted jobs can resume completed groups.

Both machines use tmux session `pbs_target_budget_20261112`. The common GPU
lock prevents overlap with the learners. Output:

| Machine | Output below `/root/liars_poker/artifacts/pbs_target_budget_20261112` |
|---|---|
| A, 55757575 | `shard0` (126 positions) |
| B, 58333403 | `shard1` (130 positions) |

`status.json`, `events.jsonl`, `partial.json`, `gate.json` and final
`results.json` record progress. The original dashboards stay available at
18805/18810 and show the learners paused; the diagnostic has its own files.

## Results

**Complete. Both learners remain paused: A at round 58, B at round 53.**
All 256 positions were solved at all four budgets. Both full-size GPU gates
passed with exactly matching eager/graph values in the tested cases.

![Frozen-network target and policy sensitivity to local search budget](../../figures/pbs55_target_budget_20261112.png)

### Overall panel

All errors are in signed utility units, not win-rate percentages. A root
strategy's total variation is half the sum of absolute action-probability
differences, averaged over its acting-hand posterior and then over PBSs.

| Updates | Frozen network vs target RMSE | Target RMSE vs 4,096 | Root strategy TV vs 4,096 | Solve GPU seconds, both shards summed |
|---:|---:|---:|---:|---:|
| 512 | 0.12429 | 0.02827 | 4.548% | 37.7 |
| 1,024 | 0.12377 | 0.02093 | 3.184% | 70.3 |
| 2,048 | 0.12386 | 0.01443 | 2.304% | 140.1 |
| 4,096 | 0.12418 | reference | reference | 279.7 |

The network is frozen, so the first column measures its disagreement with
different target budgets; it is not a learning curve. These deliberately
spread positions also differ from the learner's routine validation sample.

### Location matters substantially

The displayed claim numbers below are **one-based**; artifact `last` fields
are zero-based. These are the exact sampled claims, not full claim blocks.

| Panel | PBSs | Sampled latest claims | Target RMSE, 512 vs 4,096 | Root TV, 512 vs 4,096 | Root TV, 2,048 vs 4,096 |
|---|---:|---|---:|---:|---:|
| Early | 34 | 10, 11, 12 | 0.04611 | **23.474%** | **10.363%** |
| Middle | 45 | 30, 39, 48 | 0.04857 | **6.181%** | **4.228%** |
| Late, three-ply region | 85 | 55, 57, 59, 60 | 0.01478 | 0.653% | 0.475% |
| Latest region | 92 | 61, 62, 64, 66, 67 | 0.00910 | 0.353% | 0.075% |

In the early panel, the highest-probability action changes on **24.728%** of
the acting-hand posterior mass between 512 and 4,096. Average CALL probability
rises from **10.350% to 13.993%**. In the middle panel CALL rises from 71.480%
to 73.556%. These conditional panel statistics are not whole-game frequencies.

The early target difference shrinks from 0.04611 (512 vs 4,096) to 0.02530
(1,024 vs 4,096) and 0.01451 (2,048 vs 4,096). Early policy mixtures are still
changing appreciably at 2,048. By contrast the latest panel's mixture is
already quite stable at the existing 512-update budget.

For context, the common-4,096-action-value calculation gives an early-panel
mean change of only **+0.00602 utility** when substituting the 4,096 root
mixture for the 512 mixture. Large probability movement can occur between
similar-value actions. This is neither a whole-game score nor a certificate
that the larger-budget policy is better.

### Source of positions

| Source | PBSs | Network vs 4,096 target RMSE | Target RMSE, 512 vs 4,096 | Root TV, 512 vs 4,096 |
|---|---:|---:|---:|---:|
| Self-play | 77 | 0.08002 | 0.04633 | 12.393% |
| Internal query | 179 | 0.13892 | 0.01483 | 1.174% |

Source and claim region are confounded in this saved sample. The table does
not establish that query data is intrinsically worse. It does show that much
of this panel's prediction error survives a much longer solve at the same
position: total network/target RMSE remains about 0.124, whereas 512-to-4,096
target disagreement is 0.0283. More local updates alone do not explain that
larger discrepancy. Both sets of targets still bootstrap through the same
possibly inaccurate neural frontier.

## Interpretation for the next run

1. **Stronger early and middle targets remain a credible experiment.** The
   action mixtures change enough that the 512/1,024 training recipe cannot be
   treated as equivalent to 2,048/4,096 there. This is distinct from merely
   increasing updates during evaluation of an already-trained network.
2. **A blanket increase in late updates has a weaker case.** The sampled
   latest positions barely change their policies, and their targets converge
   much faster. They provide a natural place to save compute if required.
3. **Keep representation, replay and data quality in the plan.** Longer solves
   do not remove the large frozen network/target discrepancy. This diagnostic
   cannot separate fitting error, moving bootstrap targets and incorrect
   continuation estimates; it does not prove that extra fitting alone fixes it.
4. **Whole-game improvement remains untested here.** A cold stronger-target
   run and its fixed-opponent matches would answer that. No such run has been
   started in this experiment.

## Runtime and retained evidence

- A: 126 positions, **329.6 seconds (5.49 minutes)**, including GPU validation
  and setup. B: 130 positions, **217.7 seconds (3.63 minutes)**.
- Combined cost: **9.12 GPU minutes**. Budget solves themselves total 527.9s;
  the remaining 19.5s are validation, setup and output overhead.
- A began later because its existing learner was allowed to finish and save.
  That checkpoint wait is separate from the diagnostic's computation.
- Both original dashboards remain available and correctly show paused learners.

Local evidence: `artifacts/pbs_target_budget_20261112/` contains the frozen
input, selected-position manifest, both metric reports, combined `summary.json`,
GPU validation receipts and a verified archive of the executed solver source.
Source archive SHA256:
`715ddb784e7b03c511c0633d45abd8c0fe2d46bc448ea991f955cb7c5769d658`.
Per-position full value/action arrays remain on their respective GPUs.
