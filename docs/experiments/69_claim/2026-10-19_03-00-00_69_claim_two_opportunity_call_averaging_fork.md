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

## Readout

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
