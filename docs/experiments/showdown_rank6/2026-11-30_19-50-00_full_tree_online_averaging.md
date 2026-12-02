# Full-tree online averaging without losing the trained regrets

## Objective

Preserve the fixed uniform-six-plus-ten-million-edge run, then retain a directly playable, reach-weighted average at every depth. Start its linear weights at **1** after the migration. Regrets, regret quantization counters, tree topology and leaf games must remain unchanged.

## Safe starting point

- Production instance: 63261329, RTX 5090.
- Graceful pause completed at update **2,262**, 30 November 19:49:38 UTC.
- Full compressed state image: 131,620,317,673 bytes; save took 69.23 seconds.
- The previous complete image at update 2,252 also remains available.
- The worker exited cleanly; GPU idle. Approximately 147 GiB free.
- Current updates were taking about 23.1–23.4 seconds.

The source image is read-only during development. Initial experiments inspect selected frames in separate test processes and write only small measurement outputs.

## Implementation gates

1. Measure real own-reach sparsity and average storage cost using the saved production state; do not assume dense averages fit.
2. Add passive average accumulation that leaves regret arithmetic unchanged, including latent CALL/continuation choices and exactly zero counterfactual-reach cases.
3. Keep the new averaging clock separate from all regret counters. Use the same window at all depths.
4. Make checkpoint publication atomic across regrets, averages, their window metadata, and directly accessible policy data.
5. Compare with a dense small-game reference, test fresh-process recovery, and query a deep policy row without trace replay.
6. Measure full-sized overhead and capacity, then resume production only after these checks pass.

## Work log

### 19:50 UTC — checkpoint protected; capacity probe

Dense float32 storage of all real and latent action sums is too large for this VM. The first probe measures lossless compression of actual new averaging contributions at update 2,262. This tests whether the late-run own-reach sparsity makes a compact, exact recorder practical. It does not alter or advance the production solver.

### Sparse float32 implementation and initial gates

The new recorder stores an exact zero bitmap plus the nonzero float32 values, then applies lossless LZ4 compression. It expands only one bounded chunk on the GPU. It retains all real-action and latent CALL/A/B/X/Y sums; it does not quantize averages or discard small probabilities.

Representative first-observation sizes (all four arrays combined):

| Parent partition | Previous generic ANS storage | Sparse float32 storage |
|---|---:|---:|
| 0 | 590.6 MiB | 334.3 MiB |
| 45 | 450.4 MiB | 150.3 MiB |
| 83 | 470.5 MiB | 181.9 MiB |

These are individual partitions at one update, **not** a forecast of the final accumulated average's size. Support can broaden as training continues.

Passed `scripts.check_pbs_online_average`:

- Exact codec round-trip, including very small/large float32 values, partial blocks, zero frames and overwrite/reallocation.
- Eight restarted linear-average observations versus dense reference: maximum absolute difference 2.98e-8.
- Full small streamed solver, including selected child trees: **zero regret-trajectory difference** with the recorder enabled.
- Checkpoint, fresh solver restore, then another update: **zero difference** in all decoded regrets and accumulated averages. New averaging start/count restored correctly.

The next gate restores the production checkpoint read-only and measures a complete baseline update followed by two fully averaged updates. Its outputs are separate from production; production remains paused at 2,262.

### Whole-tree results and second storage implementation

The first LZ4 implementation was unsuitable for deployment: warmed updates took **108.9 s**, despite the average occupying only **22.0 GiB**. Profiling isolated the main problem to thousands of compression-library calls, rather than CFR arithmetic.

Replaced entropy compression with a two-level GPU bitmap: each group of 256 floats stores zero/full/mixed 32-bit masks, followed by exact nonzero float32 values. There is no lossy rounding, probability pruning or change to regret updates. This reduced warmed recording of representative large partitions by roughly 10–14×.

Full-tree benchmark, 64M-element reusable chunks:

| Measurement | Seconds/update | Average size |
|---|---:|---:|
| Matched warmed control | 23.029 | — |
| Fully stored average, warmed update 3 | 28.292 | 23.57 GiB |
| Fully stored average, warmed update 4 | 28.306 | 23.73 GiB |

The first two averaged updates also compile recording/decode kernels and allocate host slabs; they are not representative of steady throughput. The next optimization overlaps average writes using two bounded GPU buffers.

The direct checkpoint reader passed 2,024 action-row comparisons and 80 handoff-bound comparisons against an independent full-tree frozen-policy backup. Maximum bound difference: **1.79e-7**. No CFR replay was performed. The bitmap format additionally supports selective CPU-only decoding, so an action query need not expand a whole partition or initialize CUDA.

### Recovery and portable-policy gates

An intentional SIGKILL test saved update 2, advanced to unsaved update 5, killed the process, restored update 2 in a fresh process and reproduced update 3. All decoded regrets **and average sums** matched exactly. A separate test exported only the playable averages and frozen continuation environment, omitting training regrets; its action rows matched the checkpoint exactly.

The direct-reader check also passed with `CUDA_VISIBLE_DEVICES=''`. It read actions through eight plies and both handoff summaries, with `cuda_initialized=false`. These small-fixture timings validate the access path, not full-production query latency.

Two asynchronous average-copy buffers improved the full-sized warmed benchmark to **28.06–28.23 s/update** versus a matched **23.03 s** control. After six observations the exact float32 sums occupied **24.10 GiB**, with a 25 GiB pinned pool. The next bounded benchmark fuses accumulation and bitmap counting; production remains protected at update 2,262 while this runs.

Capacity limits: average support can broaden with further updates. The average pool has a 60 GiB ceiling and compacts on allocation pressure. Full checkpoint publication includes the average payload in its free-space check. This is not a claim that every possible future average fits this machine indefinitely; storage and throughput are exposed on the dashboard.

### Final implementation and production migration

Fusing accumulation with bitmap counting reduced warmed full-tree updates to **27.251 / 27.261 seconds**, versus **23.029 seconds** for the matched control. This is an 18.4% increase against that control (about four seconds above the previously reported 23.4 s). It is substantially faster than the first implementation, but does not meet the ideal of zero additional time. No lossy approximation or probability threshold was introduced to achieve it.

The final fused code passed the dense/reference checks again, followed by another intentional process-kill test: all recovered average and regret values matched exactly. Dashboard browser checks passed, including zoom controls and all six opening categories.

At 20:45 UTC, launched the controlled production migration in a new frozen runtime, `production_uniform6_online_average_20261130`. The old runtime remains intact. It restores the protected update-2,262 checkpoint, performs two updates with average weights 1 and 2, then saves and pauses for inspection. Full training resumes only after that checkpoint passes CPU-only policy access and independent first-two-move averaging checks. The first new production update completed at 20:47:40, with 23.11 GiB of full-tree average data.

The first migration reached 2,264 but stopped at the pre-save space guard: immediately after rotating the older image, the filesystem still reported only 144 GiB free against a 148 GiB requirement. A subsequent check showed 268 GiB free. The protected update-2,262 image was never removed. Added a bounded 30-second accounting wait after our own checkpoint rotation, without lowering the capacity requirement; tests cover delayed reclamation and a genuine shortage. Retrying from 2,262 recomputes only the two new migration updates. The corrected runtime is `production_uniform6_online_average_20261130_v2`; the original runtime and first migration runtime are retained for provenance.

### Full-sized checkpoint verified

At **20:56:18 UTC**, the new complete update-2,264 checkpoint committed successfully:

- Generation: `update_00002264_1796072034257831165`.
- Compressed payload: **156,735,813,527 bytes** (145.97 GiB); save took **144.31 s** on this attempt.
- Average data: **23.40 GiB**; linear window begins after 2,262 and contains weights **1, 2**.
- Independently recomputed the opening and first-response sums from those two trace records: **zero difference**.
- Regret counter remains **2,264**; source regret progress was retained.
- CPU-only load, eight action-query depths (including selected extensions), and both tested handoff summaries: **1.61 s total**, no CUDA, no CFR replay. First uncached deeper action reads took approximately 15–39 ms in this sample; these timings are not a complete match benchmark.
- The update-2,262 checkpoint remains the previous complete generation. About **121 GiB** is free; once both rolling generations contain averages, expect roughly another 23 GiB to be occupied, before subsequent support growth.

The verifier initially assumed all upper-engine P1 rows were journalled; production also has forced terminal-CALL rows. Corrected the verification slice to the journalled opening rows and retained the separate full-reader checks. This was a test-layout issue, not a change to training arithmetic.

Production resume was launched from this verified image with PID25793. The new averaging window must continue at weight 3, not restart on recovery. Full checkpoint recovery verifies every stored payload; direct policy access instead reads only the relevant average chunks.

Small evidence files, including final timings, exact recovery results and the frozen patch manifest, are mirrored and SHA256-verified under `artifacts/pbs_uniform_six_20261129/online_average_evidence_20261130/` on the laptop.

### Production continuing — 21:02 UTC

Fresh-process restoration of the complete production image succeeded. Update **2,265** used average weight **3**; update **2,266** completed with **four** averaged updates and `average_start=2262`. The warmed production update measured **27.93 s**. Training is left running toward **8,192** under PID25793, with the same fixed tree and continuation model.

The dashboard is live at **http://localhost:18114/**. It shows the average window and separate average-memory series. The first-response CPU audit now understands the reset; through update 2,266 its reconstructed opening average matches telemetry within **1.07e-7 percentage points**. Average storage is **23.79 GiB** and free disk approximately **120.6 GiB**.

To play a saved checkpoint, use `scripts.pbs_checkpoint_policy.players(run_folder_or_checkpoint)`. It reads saved averaged actions through the opening and uses the unchanged G50 resolver beyond the committed frontier. `CheckpointOpening.load(...)` supports CPU-only opening inspection. For a policy that must survive rolling-checkpoint rotation, `freeze(source, destination)` copies only the average data and environment; it does not replay training or copy regret buffers. No full standalone policy copy was made during this migration.
