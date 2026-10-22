# 69 claims: late regret batch and learning-rate forks

## Question

The S8X2 24M-edge policy has stopped improving clearly under the depth-one CALL evaluator. Does reducing the regret optimizer's learning rate, increasing its minibatch, or combining both restore progress? The frozen regret-fit audit found that a larger batch reduced held-out target error, but it did not measure downstream policy quality.

## Common source and controls

All new arms fork from the immutable `S8X2_K24` late-source checkpoint at iteration 46,593, pinned before training resumes. The existing `S8X2_K24` run continues from that same checkpoint and serves as the control. This is **not** the earlier `S8X2_K24_EARLY` lineage or the two-opportunity CALL-averaging branch.

| Arm | Regret batch | Fixed regret LR |
| --- | ---: | ---: |
| `S8X2_K24` (control) | 4,096 | `3e-4` |
| `S8X2_K24_B16` | 16,384 | `3e-4` |
| `S8X2_K24_L1` | 4,096 | `1e-4` |
| `S8X2_K24_B16_L1` | 16,384 | `1e-4` |

Each arm retains 120 regret steps and 30 online strategy steps per iteration, the same unit-weight regret targets, Q network and four-iteration Q fit cadence, full/8/8 selection with two suffixes, 24M target own-claim edges per iteration, and the existing O4 recipe. A 64-iteration block gives an O4 policy and checkpoint approximately every 1.5B intended edges. The arms rotate one block at a time on the same GPU. The evaluator uses the existing depth-one CALL method on indexed games, prioritizing new snapshots and continuing to sample old ones when idle.

At 120 steps, the 4,096-row arm draws 491,520 replay rows per player per update, with replacement; the 16,384-row arm draws 1,966,080. Thus the batch intervention changes both gradient noise and row exposure, while increasing fitting cost. We compare policy quality **both per additional own-claim edge and per wall-clock training time**. A winning large-batch arm would motivate a later matched-row-draw comparison, not prove which of those two mechanisms mattered.

## Interpretation

- If lower LR wins at both batch sizes, the late optimizer step was probably too aggressive.
- If the larger batch wins at both LRs, small noisy minibatches or insufficient row exposure are credible bottlenecks.
- If only the combination wins, LR and batch interact; neither one-factor conclusion is justified.
- If none improves after several snapshots, the plateau likely lies elsewhere or needs a longer horizon. A frozen-fit loss change alone is not enough to overturn that result.

Compare matched snapshots by **additional edges since iteration 46,593**, not raw iteration number alone. Also inspect the two seat scores and confidence intervals; a single low estimate among many snapshots is weak evidence. The first useful look is near 1.5B additional intended edges; continue promising arms beyond approximately 3B if their trajectories separate.

## Results

Training and evaluation launched 19 October 2026 on the existing trainer and evaluator VMs. The four-arm rotation uses `scripts/cfr69_suffix_repeat_24m_arms.json`; the trainer dashboard remains on port 18783.

**Status (22 October):** the matched four-arm comparison ended at iteration 47,232: ten evaluated O4 snapshots per arm, about 15.4B extra intended edges. The control alone also completed and published iteration 47,296 during the graceful pause; that extra policy was **not evaluated** and is excluded from the graphs and comparisons below. Scores were taken from the evaluator at 23:37 UTC on 19 October, with 180k–470k games per seat per compared snapshot. Trainer checkpoints remain on the VM.

![Late batch and LR forks: score by extra edges, by training time, and paired differences from the control](../../figures/cfr69_late_regret_batch_lr_forks.png)

*Left and middle: centred five-snapshot means, with single snapshots and their 95% scoring intervals behind. Right: paired differences from the control over the same snapshots. Plot: `python scripts/plot_cfr69_late_regret_batch_lr_forks.py`; data: `docs/data/cfr69_plateau_forks_20261016.json`.*

**Short version:** only the larger batch at the production LR moved the score, and only a little. B16 is 0.0007 better than the control over all ten snapshots and 0.0011 better over the last five. Lowering the LR did nothing, alone or combined with the larger batch. B16 ends level with D8M's best window near 58B, not below it. Every arm's fit statistics improved much more than its score did.

### Fitting

Means over iterations 46,594–47,232 from `training.jsonl`. `n` is the gap between the old network and this iteration's targets, `m` how far the fit moved the network, and `e` the error left afterwards; all are on the fitted rows.

| Arm | s/iteration | `m/n` (P1 / P2) | `e/n` (P1 / P2) |
| --- | ---: | --- | --- |
| Control (4,096 rows, `3e-4`) | 6.75 | 0.41 / 0.46 | 1.06 / 1.12 |
| B16 (16,384 rows) | 8.16 | 0.32 / 0.32 | 1.00 / 1.03 |
| L1 (`1e-4`) | 6.75 | 0.27 / 0.28 | 1.01 / 1.04 |
| B16_L1 (both) | 8.17 | 0.25 / 0.23 | 0.99 / 1.01 |

Roots (about 4,840 and 19,360 per player), regret rows (292k and 497k) and traversal time (5.7 s) are the same in all four arms. The larger batch adds about 1.4 s per iteration (21%). All three changes move the network less per update and bring `e/n` down to about 1. The fit now leaves its own rows about as far from their targets as it found them, rather than further, but it still closes little of the gap.

### Scores

Paired per-game differences on common seed-417 games; negative means the first policy is better. Intervals cover evaluation noise only, not variation between training runs.

| Comparison | Difference [95% interval] | Paired games |
| --- | ---: | ---: |
| B16 − control, all 10 snapshots (46,656–47,232) | **−0.0007 [−0.0010, −0.0004]** | 330k |
| B16 − control, last 5 (46,976–47,232) | **−0.0011 [−0.0015, −0.0006]** | 330k |
| B16 (first 8, 759–820 min) − control (all 10, 758–823 min), matched training time | **−0.0006 [−0.0009, −0.0003]** | 330k |
| L1 − control, all 10 | +0.0001 [−0.0003, +0.0005] | 229k |
| L1 − control, last 5 | −0.0001 [−0.0006, +0.0004] | 229k |
| B16_L1 − control, all 10 | −0.0001 [−0.0005, +0.0004] | 185k |
| B16_L1 − control, last 5 | −0.0003 [−0.0009, +0.0003] | 185k |
| B16 − L1, all 10 | **−0.0007 [−0.0010, −0.0003]** | 229k |
| Control after the fork (all 10) − control's 4 snapshots up to 46,592 | −0.0006 [−0.0011, −0.0001] | 330k |
| B16, all 10 − D8M best window (42,496–43,008, 56–60B) | −0.0001 [−0.0014, +0.0011] | 230k |
| Control, all 10 − D8M best window | +0.0005 [−0.0008, +0.0017] | 230k |

**By seat**, over all ten snapshots:
- B16's gain is almost all in the first-seat term of the score: −0.0006 [−0.0008, −0.0004], against −0.0001 [−0.0003, +0.0002] for the second seat.
- L1 is −0.0003 [−0.0005, −0.0001] in the first seat and +0.0004 [+0.0001, +0.0007] in the second, which cancel.
- B16_L1 is within ±0.0003 of the control in both seats.

### Reading

Against the readings set out before the results:
- **Lower LR** did not win at either batch size, so an over-aggressive late step is not supported.
- **The larger batch** won at `3e-4` but not at `1e-4`. So it did not "win at both LRs", and only one combination moved, which is not the joint win the third reading describes either. The cleanest description is a small gain from B16 alone. The batch change also quadruples row draws per update (1.97M against 0.49M), so this run cannot say whether less gradient noise or more row exposure is responsible.
- **The size of the gain:** 0.0007–0.0011 is clearly outside evaluation noise for these paired windows from one shared checkpoint. But it is no larger than the 0.001–0.002 by which window means within one arm drift. With one training seed per arm and 15B edges, it is a lead worth confirming, not a demonstrated recipe improvement. It survives B16's 21% extra time over this horizon.
- **Fit statistics and scores disagree.** L1 and B16_L1 improved `m/n` and `e/n` at least as much as B16 did, yet their scores did not move. Cleaner fits to the sampled targets are therefore not enough by themselves to lower the depth-one floor.

None of the four arms gets below D8M's best window, so these runs do not break the floor shared by the earlier W16, F480, L6, S8X2 and K24-early forks.
