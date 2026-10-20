# Live traversal microbatch controller: design and checks

## Goal

Reduce GPU traversal time without changing the root allocation, expansion rule, regret fitting, or Q-training data density. The controller changes the number of roots processed in one GPU traversal call; it does not change roots per CFR iteration. It must work during training rather than waiting for the next 500-iteration snapshot.

## Proposed first implementation

- Keep a batch size for each traversing player. At an iteration boundary, cap each size at that player's scheduled root count. Do not change size halfway through an iteration.
- Start each arm conservatively, reconsider every five completed iterations, and limit each increase to 1.5×. For sizes at least 32, choose the largest multiple of 16 that fits; below 32, use integer increments until reaching that range. Cap each player's effective size at its scheduled roots.
- Never use current occupancy alone as the promotion rule: 80% occupancy followed by a 1.5× increase could exceed capacity. From the maximum over the last five iterations, estimate the next peak by linearly scaling the *incremental* memory above baseline and adding a 20% margin. Promote only if the projection is at most 85% of device VRAM. No finite history guarantees safety against a rare deal or a changed policy; the checkpoint restart remains necessary.
- Hold a new size for at least five iterations. Compare median traversal seconds per sampled own-claim edge against the preceding size. If the new size is more than 5% slower, revert and apply a ten-iteration cooldown. Do not promote on a difference smaller than measurement noise. Record roots, sampled edges, frontier rows, Q rows, and peak VRAM alongside timing; also compare total iteration time because fitting may dominate.
- Let the controller increase from the cold-policy starting size as training reduces frontier size; do not freeze it for the whole initial period. Reassess measured rows and memory after every iteration, but change size only at the five-iteration boundary. Freeze changes during an O4 snapshot. Warm-policy measurements do not justify applying a large batch to a new, untrained arm.
- Keep the reference Q-row cap tied to the *actual* root microbatch. The existing per-layer cap changes its effective sampling rate when batch boundaries change. Scale it to retain approximately the same Q rows per root, then verify observed Q rows per sampled edge and validation loss. A speedup with materially different Q collection is not a purely operational improvement.

The existing trainer has one traversal batch size for both players. Per-player sizes would be useful because the current 1:4 root split makes the first player's batch saturate much earlier; implementing them requires changing the iteration loop and checkpoint state. A shared-size version is acceptable as a first step, but it must report the effective `min(batch, roots)` for each player.

## Failure and checkpoint policy

Do not catch an OOM inside the current traversal and continue training: regret buffers, Q rows, and RNG may already have changed. Let the process exit. The supervisor writes the failed batch and a smaller known-safe size to a tiny sidecar **outside** the checkpoint, then reloads the latest valid rolling checkpoint. A retry limit prevents repeated OOM loops. Atomic checkpoint replacement keeps the previous file valid if writing fails.

The controller evaluates every five iterations; it does **not** write a checkpoint every five iterations. The current screen checkpoints at snapshots every 500 iterations and at its configured 60-minute cadence, whichever occurs first. An OOM can therefore discard all work since the last checkpoint. During the first batch-size ramp, an optional shorter time cadence (for example, 15 minutes) reduces that exposure by overwriting the same rolling checkpoint. It increases write time and temporary peak disk use, not the number of retained checkpoints. Once batch size stabilizes, restore the normal cadence.

## Checks before enabling

1. On the second 5090 only, benchmark several intermediate sizes on a *frozen trained* checkpoint with the same root counts. Bracket measurements with a repeat of the starting size and report traversal seconds, sampled edges, Q rows, and peak VRAM.
2. Repeat a small cold-policy stress check separately. Never promote a warm-policy size as the startup default based only on trained checkpoints.
3. Test controller decisions and sidecar recovery locally, including changing root counts, a slowdown, an OOM, a stale checkpoint, and repeated failures.
4. Pilot one arm with training and compare its Q-row rate, regret records, and elapsed time against its existing trajectory before applying the controller to the other arms.

The controller is implemented as an opt-in `--adaptive-traversal-batch` runner mode. After the current `NFit96_L3` block, `NLR6_L6` is the first screen arm configured to use it, starting at batch 32. Other arms remain unchanged. Training logs sample GPU utilization and memory every five iterations; the dashboard plots per-player batches and GPU utilization/VRAM against iteration. These are operational tests, not a policy-quality comparison.

## Second-5090 checks

The second screen was paused after `NFit48_L3` completed iteration 500 and its O4 snapshot. The first screen was untouched. A frozen copy of that checkpoint was traversed at its last allocation of 164/656 roots; no optimizer steps or production checkpoint were changed. The table gives the first sweep, followed by a reordered repeat for the larger sizes.

| Roots per call | First traversal, s | Repeat, s | First sampled edges | Q rows | First peak allocated VRAM, GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1.498 | — | 196,722 | 5,589 | 10.18 |
| 192 | 0.994 | — | 200,596 | 6,284 | 10.26 |
| 256 | 0.862 | 0.838 | 204,392 | 5,800 | 10.26 |
| 384 | 0.671 | 0.640 | 200,156 | 5,699 | 10.31 |
| 512 | 0.670 | 0.693 / 0.654 | 198,980 | 5,638 | 10.45 |
| 640 | 0.714 | 0.676 | 199,190 | 5,569 | 10.59 |

At this *trained* checkpoint, 384 and 512 are effectively tied; 640 does not improve traversal despite fitting comfortably in VRAM. The first player's 164 roots already fit in one call at 192. For the second player's 656 roots, 384 and 512 both take two calls. Thus a controller should stop when throughput stops improving, not keep increasing merely because memory is available. Q counts vary by about 13% across this sweep despite the cap adjustment, so a training pilot still needs to check Q collection. Different batch boundaries consume random numbers differently; sampled edges are close, not identical. The benchmark script's printed `selected: 128` is only its fallback because that selector requires both cold and warm workloads in one report; it is **not** the measured optimum.

A separate random-policy stress traversal used the same expansion recipe and 64/256 roots. Batch 16, 32, 48, and 64 all completed; peak allocated VRAM was 10.46, 11.01, 11.58, and 12.15 GiB respectively. The cold tree generated roughly 0.96–1.01 million sampled edges, about five times the trained tree at the later root allocation. This rules out using trained-policy rows alone as a startup safety bound. It does not establish that cold batch 384 or 512 is safe. The cold probe deliberately kept its default Q cap and is a memory stress check, not a Q-density comparison.

Reports: `artifacts/cfr69_live_batch_probe_20261014/results.json`, `artifacts/cfr69_live_batch_probe_repeat_20261014/results.json`, and `artifacts/cfr69_cold_batch_probe_20261014/results.json` on the laptop. No production controller or batch override was changed.

## Opt-in scratch pilot

The second screen was paused at a resumable checkpoint. A separate 69-claim scratch run started from iteration zero with 100 nominal roots, batch 8, and a 100k sampled-edge target. Its per-player controller checked every five iterations and reached batches 12/27 by iteration 25. It resumed from its own compressed checkpoint, later reaching 18/40 by iteration 35. Actual traversal batches were capped by the scheduled per-player root counts. The trial also reverted player 1 from 18 to 12 when measured traversal seconds per sampled edge worsened. No OOM occurred in this pilot.

The scratch pilot exposed a Q-row normalization error: when player 1 has fewer roots than the nominal original batch, the *effective* old batch is its entire root count. The initial normalization would have sharply reduced its Q rows. The code now computes the baseline Q budget using `min(original_batch, player_roots)` and preserves its per-root budget when the new batch changes. A regression test covers the 164/656-root, nominal-512 example.

A simulated OOM sidecar imposed ceilings of 12/16 on a scratch resume. The first attempt revealed that a slowdown revert could restore a pre-recovery batch above the ceiling. The controller now clears an outstanding trial when a new ceiling is applied and caps reverts too. A second scratch resume ended at batches 12/16, respecting both ceilings. This tests recovery-state application, **not** a real CUDA OOM or the supervisor's automatic detection. The first trainer remains untouched. The second screen's current `NFit96_L3` control stays unchanged; the next arm, `NLR6_L6`, is configured to start at 32 and opt into adaptive batching.

## Live second-screen pilot

`NFit96_L3` completed its 500-iteration snapshot unchanged. `NLR6_L6` had already accumulated 83 iterations at batch 512 when the controller was enabled; it resumed from that rolling checkpoint at batch 32, so this is a short warm-start transition, not a pure scratch comparison. At iteration 90 the controller had raised both player batches to 48; by iteration 118 they were 144. These are actual per-player batches, still capped by each player's roots. Sampled `nvidia-smi` telemetry reached 100% GPU utilization and about 37% of VRAM in the logged samples.

The port-18783 dashboard now shows per-player controller batches and GPU utilization/VRAM over iteration. GPU telemetry is sampled once every five iterations to keep monitoring overhead low; historical rows without telemetry remain blank. Other arms and the first screen were not changed.
