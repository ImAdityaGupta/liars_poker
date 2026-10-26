# Q continuation throughput: complete phase accounting and allocation fix

**24 October 2026, Europe/London.** RTX 5090, Vast instance `55757575`. Q02 was paused at roughly 34,600 durable roots. The experiment measures the complete 52,394-root workload using stratified samples of public histories, 14,160 compatible hand pairs per history, 16 rollouts per pair, eight workers, and the frozen Q01 P2 policy. Every pilot has its own output directory; the production table is preserved.

## Result

On **512 representative roots**, the previous production configuration took **152.20 seconds** and the optimized configuration took **42.15 seconds**, a **3.61x end-to-end speedup**. All **7,249,920 saved float16 values matched exactly**. The previous configuration already included GPU feature construction and the native depth-one scorer; this is an additional gain.

The largest hidden cost was allocating and filling the random-draw array. NumPy's huge-page requests were costly on this host. Turning those requests off for the worker processes and reusing a draw buffer removed that cost without changing the RNG seed or output sequence. A second change groups duplicate responder requests in native code, preserving the original first-occurrence order and therefore the neural inference batch order.

![Q continuation timing and worker memory](../../figures/cfr69_q_end_to_end_20261024.png)

## Full timing breakdown

The following are **cumulative worker seconds** for the same 512 roots. They are not GPU-only timings and should not be added to the wall time: eight workers overlap.

| Component | Previous configuration | Optimized configuration |
| --- | ---: | ---: |
| Generate random draws, including allocation | 561.77 s | 24.10 s |
| Complete rollout traversal | 245.69 s | 207.14 s |
| Validate, average and write values | 0.45 s | 0.43 s |
| Clear per-root policy/reach/choice caches | 0.96 s | 0.52 s |
| Flush the value file | 0.10 s | 0.11 s |
| Empty the CUDA allocator cache at checkpoints | 0.92 s | 0.90 s |
| Write progress | 0.14 s | 0.16 s |
| Worker initialization across all worker starts | 47.01 s | 11.54 s |
| **End-to-end wall time** | **152.20 s** | **42.15 s** |

The rollout row includes responder probability fetches, action scoring, request grouping, direct B actions, and sampled trajectory updates. Its nested timings were:

| Within rollout time; do not add again | Previous | Optimized |
| --- | ---: | ---: |
| B probability fetch, inference, transfer and insertion | 55.06 s | 91.22 s |
| Depth-one action scoring | 48.73 s | 51.90 s |
| Group duplicate responder requests | 83.77 s | 3.67 s |

The fetch timer increases under the optimized path because workers reach the shared GPU sooner and contend for it more continuously. It includes waiting and transfers, not just kernel execution. Despite that increase, total rollout time and end-to-end time fall. The dominant remaining measured work is now inside the rollout. The earlier suspicion that disk flushing or CUDA cache clearing explained the missing time was not supported by these measurements.

The earlier rollout timer started **after** generating the draw array. It therefore omitted the largest cost on many roots. Early-root responder profiles and laptop RNG microbenchmarks did not expose this host-specific allocation problem. The complete phase counters now make that missing work explicit.

## What changed

1. **Disable NumPy huge-page advice for this process tree:** set `NUMPY_MADVISE_HUGEPAGE=0` before Python starts. This is not a host-wide memory setting. The host uses transparent huge pages in `madvise` mode and also permits direct compaction for advised allocations. It had large accumulated compaction-failure counters. The measured allocation sensitivity is consistent with expensive huge-page allocation on fragmented host memory; the exact time in individual kernel compaction functions was not traced.
2. **Reuse one CPU draw buffer per worker.** Every root still creates its PCG generator from the same `(seed, public_index)` seed and fills the same `(226560, 69)` float32 array in the same order. Only allocation changes.
3. **Stable native grouping.** The C++ helper creates unique `(public history, P1 hand)` requests and their inverse mapping in first-occurrence order. This replaces Python loops over every trajectory and an unnecessary persistent choice dictionary. In this column builder each root is independent, and each rollout depth adds claims, so a previous depth's complete history cannot recur. Unlike sorting with `np.unique`, stable grouping preserves subsequent network batches and avoids introducing new near-tie flips through reordered inference.
4. **Share legal-action lists by latest claim.** There are only 70 possibilities including the empty history. The previous cache retained up to 100,000 copies keyed by full history.
5. **Amortize worker initialization.** The baseline recycled workers every 40 roots. The longer check successfully processed 256 roots per worker; production now uses that tested interval. Probability, reach, and rollout-choice caches still clear per root, and checkpoints still occur every five roots.

No hand support was pruned, no menu strategy was weakened, and the 16-rollout estimator and exact-CALL treatment were retained.

## Isolated checks

| Configuration, same 128 sampled roots | Wall time | Draw worker seconds | Group worker seconds |
| --- | ---: | ---: | ---: |
| Previous production code, no worker recycling needed | 47.14 s | 119.53 s | 21.65 s |
| Reuse draw buffer | 31.91 s | 27.19 s | 21.86 s |
| Disable NumPy huge-page advice, still allocate each root | 32.04 s | 7.91 s | 21.40 s |
| Disable advice, reuse buffer, native grouping | 27.22 s | 6.09 s | 1.01 s |

Each candidate matched all **1,812,480** reference values. The native grouping helper also passed direct checks against Python dictionary grouping, including empty input, heavy duplication, mostly unique keys, and claims above bit 63. The 128-root timings contain substantial process startup and imbalance; the 512-root comparison is the more useful throughput measurement.

## Scope of the timing estimate

Indices are sampled once per equal-sized stratum over all 52,394 public roots, using a fixed seed. This avoids extrapolating solely from a few costly early roots or a convenient consecutive block. Scaling the observed 512-root wall times linearly gives about **4.3 hours versus 1.2 hours** for a full new column with this same Q01 responder. These are estimates: root cost varies, process startup is amortized differently on a full run, and later meta-iteration responders can generate different trajectories. They are not a claim that the full optimized column has already completed.

## Longer check and resumed production

A separate **2,048-root stratified panel took 177.25 seconds**, or **11.55 roots/second**. Its full-column projection is **1.26 hours**, consistent with the smaller panel. Eight workers each completed **256 roots without restarting**. Peak host RSS was **3.93 GB per worker**; the cgroup OOM-kill counter remained at six, its pre-test value. The RSS traces in the figure show initial allocator growth followed by mostly flat usage. At one check during traversal, the GPU was at **95% utilization** and approximately **21.8 GiB** in use.

The long run's worker time was 93.40 seconds generating draws and 1,114.34 seconds in rollout. Within rollout, probability fetch/inference/transfers took 561.33 seconds, action scoring 273.00 seconds, and grouping 15.29 seconds. Further speed work should therefore focus on the actual continuation calculation and its GPU workload; the allocation bottleneck and most request-grouping overhead are now removed.

The launcher `scripts/start_cfr69_p2_nested_meta.sh` now exports `NUMPY_MADVISE_HUGEPAGE=0` and starts the responder column with `--draw-buffer reuse --group-kernel native --max-new-items-per-worker 256`. It retains eight workers, 16 replicates, the native scorer, GPU feature construction, per-root cache reset, and five-root checkpoints. Q02 resumed from its existing worker checkpoints. The first live check showed **34,755/52,394** roots and dashboard port **18790** returned HTTP 200. Future columns in the same meta loop inherit these settings.

A later production check showed **38,737/52,394 roots at 150.11 seconds since resume**, successful 256-root worker recycling, and no additional OOM events. Between the two observed progress checks it completed 3,982 roots in 140.10 seconds (**28.4 roots/s**). That faster rate covers a cheaper later section of the table and must not replace the full-distribution estimate above. Worker metadata confirmed the huge-page setting, reused draw buffer, native grouping, and 256-root interval were all active. The dashboard still returned HTTP 200.

## Artifacts and code

- VM pilot root: `artifacts/cfr69_q_end_to_end_20261024/`.
- Driver: `scripts/benchmark_cfr69_q_housekeeping.py`.
- Paired-value and native-grouping checks: `scripts/check_cfr69_q_end_to_end.py`.
- Production builder: `scripts/build_cfr69_p2_p1_d1_column.py`.
- Native functions: `scripts/native/cfr69_d1_score.cpp`.
- Previous findings: [23 October optimization review](2026-10-23_21-45-00_69_claim_q_continuation_optimization_review.md).
- Laptop timing summaries, configs, per-root traces, and paired checks: `artifacts/cfr69_q_end_to_end_20261024/` (copied from the VM, excluding large value arrays).
- Figure generator: `scripts/analyze_cfr69_q_end_to_end.py`.

The new worker counters account for random draws, rollout, reduction/write, cache clearing, value-file flush, CUDA cache clearing, and progress output separately. Optional per-root JSONL logs retain timing by public history and checkpoint RSS for the long-worker check.

## Review of the M-series path

The M builder has the same allocation exposure. In `scripts/build_cfr69_nested_full_d1_column.py`, the CPU branch allocates a fresh `(226560, 69)` float32 draw array per public history, before starting its rollout timer. The M02, M03 and continuous M launchers explicitly select `--draw-device cpu`; the continuous launcher does not disable NumPy huge-page advice. This establishes that the vulnerable code path remained in M, but does not establish how much historical time was lost to huge-page allocation.

The [original M report](2026-10-21_22-06-00_69_claim_nested_first_meta_iteration.md#runtime-estimate-and-further-speed-checks-22-october) already investigated random generation. It measured about 0.60 seconds per CPU array under contention versus about 0.0005 seconds on GPU. A live GPU-draw trial covered roughly 500 histories, then production returned to CPU draws during VRAM troubleshooting. Checkpoint CUDA-cache release subsequently controlled reservations. That GPU trial did not establish a clear whole-builder speedup. The reported CPU timing breakdown was approximately 4% initial responder choice, 68% rollout and 28% everything else. Removing all of that last category would give at most about 1.39x for that measured interval; it is not a bound on improvements inside rollout or on other run periods.

Other Q optimizations also have potential M applications:

| Area | M path reviewed | Implication |
| --- | --- | --- |
| Draw allocation | Fresh CPU array per root; no explicit huge-page opt-out | Reuse the buffer and disable advice before a future M run; preserve CPU seeds and draw order. |
| Duplicate responder requests | Shared rollout engine still uses Python dictionary grouping and scattering | Native stable grouping is applicable in principle; validate caching and saved values before porting. |
| Network input construction | `OverlayResponder` inherits CPU feature construction and host-to-GPU copies from `BatchedLimitedBestResponse` | Q's GPU feature construction is a candidate port, with parity checks for M's saved policy overrides. |
| D1 scoring | Inherited NumPy scoring rather than the Q-specific native scorer | Another candidate port; preserve float64 scoring and near-tie handling. |
| Existing batching | Eight workers; batched inference; first deterministic P2 choice precomputed across 126 hands and reused over deals/replicates | These optimizations were already present. |

M also has a legitimate workload advantage: the first continuation actor is the deterministic P2 responder, whose CALL choice can end trajectories immediately. Q first traverses B's stochastic P2 decision and integrates CALL mass while continuing the raise branch. Equal public roots therefore need not have equal rollout work.

This was a local source and historical-report audit, not a new M throughput benchmark. It does not transfer Q's measured 3.61x speedup to M. No VM jobs or production code were changed during this review, and these performance findings do not invalidate saved M policies or evaluations.
