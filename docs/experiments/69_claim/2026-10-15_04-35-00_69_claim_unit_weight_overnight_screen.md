# 69-claim unit-weight overnight screen

**Status (22 October):** This screen is complete. A2, A3 and W1-42 each reached 4B nominal edges. The subsequent A2 LR-drop fork reached iteration 30,000 and remained near 0.130; see the [A2 continuation](2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md). Later large-update continuations are reported in the [plateau forks](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md), not in this screen.

**Archive status:** The ten VM rolling checkpoints for this screen were removed on 22 October after completion; these arms are no longer resumable from their final state. All ten arms' training logs and their per-snapshot evaluator summaries are on the laptop in `artifacts/cfr69_mainline_logs_20261022/`. The A2 final and W1-8 reference O4 policies already existed locally; the A3 final, A2 LR-drop final, and W1-42 final are SHA-256-verified in `artifacts/cfr69_early_reference_policies_20261022/`. The VM snapshots and small per-arm files were not deleted.

## Question and design

Which changes improve the unit-weight full/8/8 recipe at equal sampled own-claim edges, and do they remain worthwhile at equal wall time? The saved Stage A `W1-8` trajectory is the reference; it is not rerun. Nine new arms start independently from seed 17. All retain recursive Q256 variance baselines, exact CALL, aggregate-then-clip cumulative conditional regret targets, the same 2048² regret and 1024² strategy networks, and O4 average fitting.

| Rotation order | Arm | Difference from `W1-8` |
| ---: | --- | --- |
| 1 | `A9_E1M_F48` | 1M target edges/iteration, 48 regret steps |
| 2 | `A8_Q2` | Within full/8/8, guarantee top regret and two Q-ranked claims, then draw five uniformly from the remainder |
| 3 | `A7_12_12` | Full/12/12 expansion |
| 4 | `A6_8_4` | Full/8/4 expansion |
| 5 | `A5_L6_F48` | Regret LR 6e-4 and 48 steps |
| 6 | `A4_F96` | 96 regret steps |
| 7 | `A3_F48` | 48 regret steps |
| 8 | `A2_L10` | Regret LR 1e-3 |
| 9 | `A1_L6` | Regret LR 6e-4 |

Otherwise LR is fixed at 3e-4, fitting is 24 regret steps, and the target is 200k sampled own-claim edges/iteration. Regret-record weights are one in every arm; action-value inclusion corrections and strategy-record weights are unchanged. `A8_Q2` falls back to the ordinary one-guarantee/seven-uniform rule until Q is trained. Once Q is ready, its two additional guarantees have inclusion probability one; the five remaining draws have exact uniform marginals. Because Q sees both dealt hands while unit regret-record weights do not correct for this, `A8_Q2` is **empirical rather than an unbiased-regression control**.

Each arm runs for 1B **nominal** edges, then the runner switches to the next arm. After arm 1, it returns to arm 9 for another 1B and repeats indefinitely until paused. At 200k, one block is 5,000 iterations; at 1M, one block is 1,000. The first O4 snapshot is at 0.1B nominal edges, then at 0.5B and every additional 0.5B (including block ends). Actual sampled edges, training minutes, O4 and checkpoint time, regret-fit metrics, Q-fit status, GPU memory, and depth-one CALL-leaf estimates with intervals are logged. Nominal edge counts schedule work; comparisons should use **actual** cumulative sampled edges and wall time.

The trainer writes one rolling zstd checkpoint per arm and small O4 policy snapshots. The publisher transfers policies only; no multi-GB checkpoint is offloaded. Monitor disk headroom because each atomic checkpoint temporarily needs space for the uncompressed serialized state. Pause the rotation by creating `artifacts/cfr69_unit_weight_overnight_20261015/PAUSE` on the trainer VM; the active child exits at the runner's pause check and its checkpoint remains resumable.

## W1-42 follow-up

After both overnight arms reached iteration 20,000 (4B nominal edges each), Stage A `W1-42` resumed from its actual saved iteration-7,500 checkpoint. Run to iteration 20,000 with the same full/4/2 schedule, unit regret-record weights, LR `3e-4`, 24 regret steps, and 200k nominal edges per iteration. Save/evaluate O4 snapshots every 2,500 iterations (0.5B nominal edges). Q fitting follows the runner default of every 100M intended edges. The evaluator switches focus from A2/A3 to W1-42.

## A2/A3 continuation from 1B

The first-cycle results favored A2 (LR 1e-3, 24 regret steps) on training time and A3 (LR 3e-4, 48 steps) on sampled edges. Continue A2 to 4B before A3, leaving both LRs fixed. Each has an O4 snapshot at every further 0.5B **nominal** edges (2,500 iterations); the evaluator prioritizes new snapshots. The previous nine-arm queue is not resumed.

Q fitting changes from every five measured training minutes to an explicit **500-iteration** cadence for these two arms: 500 iterations × 200k intended edges/iteration = 100M intended edges. The first fit after the 5,000-iteration checkpoint is at iteration 5,500, not immediately on resume. The checkpoint stores the next fit iteration and the Q log records the actual cumulative sampled edges and fit time. Thus the continuation is a change in Q-fit frequency as well as more training; its slope cannot isolate LR or fitting steps alone. Legacy non-edge runs retain their time-based Q cadence.

## Results

Depth-one CALL-leaf discovered exploitability (lower is better; about 65,000 games per seat per point):

| Nominal edges | A2: LR 1e-3, 24 steps | A3: LR 3e-4, 48 steps |
| ---: | ---: | ---: |
| 1B | 0.1592 | 0.1516 |
| 2B | 0.1425 | 0.1506 |
| 3B | 0.1313 | 0.1362 |
| 3.5B | 0.1364 | 0.1309 |
| 4B | 0.1360 | 0.1326 |

Both improved substantially after 1B, then became approximately flat near 0.13 by 3–4B. A3 finished slightly lower at equal nominal edges, but the 4B difference (0.0035) is smaller than the width of either policy's 95% scoring interval (approximately ±0.0038). Its best point, 0.1309 at 3.5B, is likewise close to A2's best, 0.1313 at 3B. The continuation does not establish that 48 steps has a lower asymptotic floor, nor that A2's higher LR alone caused its plateau: the two arms also differ in steps, and both switched Q-fit cadence on resume. A2 took 90.7 measured training minutes to 4B versus A3's 128.3, excluding O4 and checkpoint time. Thus A2 was the more efficient of these two on measured training time. These scores are lower bounds from the depth-one CALL-leaf responder, not exact exploitabilities.

W1-42 reached iteration 20,000 (4B nominal edges). The evaluator scored its final O4 policy at **0.14349 [0.14055, 0.14642]** from 87,400 games per seat. It remained above A2's 0.1360 and A3's 0.1326 at 4B. This is one seed and a restricted-responder score, not proof that full/4/2 has a worse asymptotic limit. The queued handoff had initially assumed a 2,500-iteration checkpoint when the actual source was at 7,500, and the Stage A pause marker remained set; that operational gap was resolved before the follow-up and is not a learning result.

## A2 regret-LR drop from 4B

After W1-42 finishes its 20,000-iteration block, fork A2's independent 20,000-iteration checkpoint. Change only its fixed regret LR from `1e-3` to `3e-4`; keep 24 regret steps, full/8/8 expansion, unit regret-record weights, the 200k-edge target, and Q fitting every 500 iterations. Train the fork to iteration 30,000 (6B nominal edges), with resumable checkpoints and O4 policies at 22,500, 25,000, 27,500, and 30,000. The original A2 checkpoint and policies remain untouched. The depth-one evaluator keeps W1-42 in scope while adding the fork.

This tests whether lowering LR after A2's 2.5–4B plateau restarts improvement. Without an unchanged A2 continuation from the same checkpoint, any late gain is suggestive rather than a clean causal estimate of the LR change. Compare against A2's saved 4B score and A3's equal-edge trajectory, with scoring intervals and measured training time.

### Microbatch-controller correction

The first full/12/12 block took about 279 measured training minutes for 1B nominal edges because player one's effective traversal batch stayed at one root. The run began with one player-one root; the runner accidentally overwrote the controller's desired batch of 128 with that one-root effective batch. The controller's multiplicative growth rule cannot increase a batch of one, so it stayed there. This is a throughput artifact, not evidence that full/12/12 intrinsically costs that much. The runner now keeps desired and effective batches separate, and a resume-time guard raises a saved one-root setting to a conservative 32 (subject to OOM recovery). The first block remains comparable on sampled edges, but not on wall time.
