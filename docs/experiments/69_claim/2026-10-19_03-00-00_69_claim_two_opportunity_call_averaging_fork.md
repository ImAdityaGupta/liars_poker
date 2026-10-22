# 69 claims: two-opportunity exact CALL averaging

## Question

Does averaging CALL over the posterior opponent hand at the first two traverser CALL opportunities improve learning enough to justify its traversal cost?

## Arms

Both arms use the same 69-claim recipe: S8X2, 24M target edges per iteration, unit-weight regret records, 120 regret fit steps, two suffixes, the same Q setup, learning rate, and optimizer settings.

| Arm | CALL treatment | Iterations per queue turn |
| --- | --- | ---: |
| `S8X2_K24_EARLY` | Current sampled-hand CALL | 128 |
| `S8X2_K24_CALL2` | Exact posterior hand average at first two traverser CALL opportunities for each seat | 64 |

The CALL2 arm forks from the control's iteration-42,368 resumable checkpoint. The control reached this checkpoint during the first rotation before CALL2 could start. The 64-iteration block is half the control block because the frozen 512-root profile measured about 2.27x traversal time for averaging both opportunities. Queue turns alternate control then CALL2, so each receives roughly similar wall-clock compute. This is an initial allocation; compare observed block durations and adjust if the actual ratio differs materially.

Each arm writes a checkpoint and O4 policy at its block boundary. The 128 versus 64 cadence therefore gives each arm one O4 fit per approximately equal-time turn. The evaluator handles the latest policies from both arms first, then continues adding games to older snapshots. Existing partial evaluations remain reusable.

## What the CALL2 estimator does

At each included traverser CALL, it computes the posterior over all 126 opponent hand types from the blocker-adjusted prior and the current regret policy's likelihood of the observed opponent claims. It averages the terminal CALL payoff over that posterior. Later CALL opportunities use the ordinary sampled dealt hand. Opponent actions remain sampled, with the existing Q baseline and correction unchanged.

The cache stores shallow public-history policy probabilities, capped at 2,048 histories, and batches no more than 65,536 hand-history inputs. It is cleared before each player's traversal, after the other player's regret network may have changed. This mirrors the frozen profile implementation.

## What to compare

Compare O4 depth-one CALL discovered exploitability against cumulative own-claim edges and training time. Also compare traversal seconds per iteration, realized roots per iteration, and the actual wall time of each queue turn. The frozen profile suggests first-two averaging lowered root-return SD from 0.464/0.588 to 0.388/0.520 for P1/P2 at about 2.27x traversal cost; this is a noisy traversal diagnostic, not evidence of improved regret targets or trained policies.

The main question is whether CALL2 improves the average policy per equal wall-clock budget. Treat early policy differences as directional; let both arms accumulate multiple evaluator batches before drawing conclusions. Training continues until manually paused.

## Run status

Launched 19 October 2026 on the existing RTX 5090 trainer. The control was first
advanced to iteration 42,240 and its O4 snapshot completed there; it then reached
42,368 in the first rotation before CALL2 started. CALL2 resumes from this latest
checkpoint. The
trainer dashboard is on port 18783. The evaluator queue on the separate CPU VM
now prioritizes new snapshots from both arms, then continues work on older
snapshots. It was restarted gracefully, preserving completed games. At launch,
the trainer had 17 GB free disk; checkpoint offloading remains disabled.

## Preliminary results (19 October, 15:00 UTC)

Both arms have completed 17 queue turns after the shared iteration-42,368
checkpoint. The evaluator uses depth-one CALL search for every row. Intervals
below are 95% Monte Carlo intervals for each snapshot, not for differences
between snapshots.

| Policy | Iteration | Training since fork | Discovered exploitability |
| --- | ---: | ---: | ---: |
| Shared source | 42,368 | 0 min | 0.08711 [0.08630, 0.08791] |
| Control, latest evaluated | 44,544 | 244 min | 0.08762 [0.08611, 0.08912] |
| CALL2, latest evaluated | 43,456 | 263 min | 0.08737 [0.08527, 0.08948] |

The latest five snapshot estimates average 0.08693 for the control and 0.08705
for CALL2. Neither trajectory shows a sustained improvement from the fork.
CALL2 completes half as many iterations and roughly half as many claim edges
for similar training time, as intended by the queue schedule. Its lower best
single estimate (0.08582 versus 0.08612) is not persuasive: the intervals
overlap and choosing the minimum among many snapshots favors noise.

This test gives no evidence that exact averaging of these two CALL opportunities
improves the late-stage policy enough to pay for its roughly 2.3x traversal
cost. It does not test whether the same estimator helps earlier in training or
at another game size. The policy comparison also cannot diagnose variance in
regret targets away from CALL.

## Final result (22 October; Claude)

![Main line; bottom: the D8M forks, including K24 early and CALL2, by edges and by training time](../../figures/cfr69_plateau_main_line.png)

Both arms stopped on 19 October:
- **CALL2** stopped at iteration 43,478. Its last snapshot is at 43,456: 110B edges, 899 measured minutes.
- **K24 early** stopped at 44,672: 139B edges, 894 minutes.

Every CALL2 snapshot now has at least 407k games per seat. Scores were fetched from the evaluator at 02:13 UTC on 22 October. The figure's bottom panels show CALL2 in orange against K24 early in teal.

**Cost.** These are means over training iterations after the fork, from each arm's `training.jsonl`:

| Arm | Seconds/iteration | Traversal s | Roots P1 / P2 | Requested change n, P1 / P2 | Fit error e/n |
| --- | ---: | ---: | ---: | ---: | ---: |
| K24 early | 6.73 | 5.69 | 4,786 / 19,144 | 0.0104 / 0.0099 | 1.06 / 1.11 |
| CALL2 | 14.49 | 13.41 | 4,768 / 19,074 | 0.0094 / 0.0090 | 1.07 / 1.12 |

- CALL2 cost 2.15 times as much per iteration (2.36 times the traversal), close to the 2.27 times the frozen profile predicted.
- Roots and regret rows are unchanged.
- The regret update each iteration asks for is about 9% smaller. That fits less noisy CALL values. The fit closes no more of the gap than before.

**Scores.** These are paired differences on common seed-417 games: CALL2 minus the other policy, so negative favours CALL2. Windows are per-game means over the listed snapshots.

| Comparison | Difference [95% interval] | Paired games |
| --- | ---: | ---: |
| Same iterations (matched edges): CALL2 − K24 early, 42,496–43,392, 8 snapshots each | **−0.0008 [−0.0012, −0.0005]** | 425k |
| Matched training time: CALL2 all 17 (653–899 min) − K24 early 42,496–44,544 (650–880 min, 17) | −0.0006 [−0.0010, −0.0002] | 407k |
| Same, including K24 early's last snapshot (only 156k games) | −0.0001 [−0.0007, +0.0005] | 156k |
| Last 5 of each: CALL2 43,200–43,456 − K24 early 44,032–44,544 | −0.0001 [−0.0007, +0.0006] | 407k |
| CALL2, all 17 − D8M's best window (42,496–43,008) | **+0.0017 [+0.0008, +0.0025]** | 230k |

**Reading.**
- **Per iteration, CALL2 is slightly better.** Over the same iterations it gains about 0.0008, similar in size to B16's gain over its control in the [late batch and LR forks](2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md).
- **Per minute it gains little or nothing.** The whole-window comparison favours CALL2 by 0.0006. Adding K24 early's last, lightly scored snapshot, or comparing only the last five snapshots, removes the difference.
- **Neither arm gets near the floor's low point.** CALL2 sits 0.0017 above D8M's best window.
- **Caveats.** These are single training seeds, and windows within one arm move by up to 0.002. A gain of under 0.001 is at the edge of what this evaluator can separate from training drift.

Exact CALL averaging at two opportunities is therefore another change that improves the targets a little without lowering the 0.086–0.088 floor. It does not pay for its doubled traversal time at this stage.
