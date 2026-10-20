# Frontier-row batching on the second 5090

## Question

A root can generate a vastly different number of neural-network rows depending on the policy and expansion schedule. Can we increase traversal throughput by choosing batches from observed frontier size rather than keeping a fixed number of roots per GPU call?

This tests the implementation cost of the same 69-claim traversal. It does not test policy quality or a new expansion estimator.

## Method

The second RTX 5090 trainer was paused. Frozen N16, N24 and NP50 checkpoints supplied regret and Q weights; no optimizer steps or production checkpoints were changed. Each case traversed the checkpoint's latest root allocation, recording sampled claim edges, Q rows, peak allocated VRAM, peak active frontier rows, and wall time. The fixed-width sweeps included cold, randomly initialized policies. N24 and NP50 were then repeated with their **own** trained weights rather than N16 proxy weights.

The adaptive pilot started at the production microbatch and, after each call, chose the next batch from `0.8 × target_rows × previous_batch / observed_peak_rows`, bounded to at most double and at most 256 roots. Its two players adapted independently. Comparisons used the same frozen weights and RNG seed, but changing batch boundaries changes random-number consumption and therefore the exact tree. Q record caps were scaled with batch size to keep collection approximately comparable; the observed Q row counts are reported below. Warmup and a closing fixed repeat bracketed the timed cases.

## Results

| Frozen arm | Fixed batch | Fixed traversal | Row-adaptive traversal | Sampled edges, fixed → adaptive | Q rows, fixed → adaptive | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N24 at 500 iterations | 32 | 1.59–1.63 s | 1.02 s | 206k → 216k | 32.8k → 34.6k | 10.27 GiB |
| NP50 at about 95 iterations | 64 | 1.05–1.05 s | 0.90 s | 188k → 181k | 34.7k → 34.5k | 10.35 GiB |

This is about **1.6×** and **1.2×** traversal throughput at these checkpoints. Directly using a fixed 256-root batch on frozen N24 and NP50 weights was faster still: roughly **0.57 s** and **0.49 s** in a separate sweep, compared with **1.56 s** and **1.03 s** at their production batch sizes. Both used roughly **10.5 GiB** allocated VRAM. Those separate sweeps had modestly different edge and Q-row counts and are not paired training results.

The row trace explains the opportunity. N24's trained p1 frontier peaked near **24k rows** at batch 32 and around **38k rows** at batch 256. With a random policy, the same expansion schedule produced roughly **295k rows** at batch 32 and **598k rows** at batch 64; batch 64 or larger failed in the separate cold stress sweep. The cold and trained policies therefore have very different memory risk per root.

## Interpretation

- Fixed roots are a poor proxy for GPU work. The large cold/trained difference makes stage-dependent batching valuable.
- The simple feedback controller is too cautious for these short updates: there are only about 50+200 N24 roots and 54+216 NP50 roots per iteration, so it has few calls in which to increase batch size. A checkpoint-level warm-policy calibration could jump straight to a larger batch.
- **Observed frontier rows are not a hard memory bound.** Reverse backup retains earlier layers and training records; a future unusually large tree can exceed the previous row/VRAM observation before the controller gets to react. A robust production change needs a way to split an oversized frontier within a call, or a deliberately conservative batch ceiling and recovery procedure.
- Changing microbatch size also changes Q row collection through its per-layer cap. The adaptive comparisons above kept Q counts close; unrestricted 256-root sweeps collected more Q rows. Future training comparisons must log this rather than call the change purely operational.

The existing recursive streaming path was also timed on N24 with a 256-root batch and 65,536/131,072-row limits. It took **0.50/0.48 s**, versus **0.61 s** for the unsplit 256-root path. However, it collected **zero Q training rows**, while the unsplit path collected about **35k**. This is not an equivalent training iteration: the streaming implementation predates the recursive-Q record collector. Its apparent speed cannot justify turning it on for the current recipe. The warm-policy batches also caused zero row splits, so this test did not measure the cost of the safety mechanism under a large frontier.

The next implementation step, if we pursue guaranteed-safe larger batches, is to make the streaming path collect the same Q training targets or build a depth-bucketed frontier work queue with bounded live rows. Child rows must retain their root/parent indices and reverse-backup dependencies; simply chunking model inference does not bound the retained tree. Q sampling and path inclusion weights must be validated alongside values and regret records.

No production batch map was changed during this pilot. The first trainer was not paused. The second screen resumed from NP50 iteration 95 and was verified training at iteration 100 after the probes.
