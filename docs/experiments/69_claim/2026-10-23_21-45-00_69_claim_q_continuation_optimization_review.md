# Q continuation optimization review

**Follow-up, 24 October:** [Complete phase accounting and allocation fix](2026-10-24_00-22-22_69_claim_q_end_to_end_optimization.md) found that random-draw allocation, outside the earlier rollout timer, dominated many roots. The new configuration is 3.61x faster on a representative 512-root paired test with identical saved values, and a 2,048-root run sustained 11.55 roots/s. That report supersedes the production settings and remaining-bottleneck conclusions below.

**23 October 2026, Europe/London.** The Q02 continuation builder on Vast instance `55757575` was paused at **12,950/52,394** durable public roots. The VM and dashboard remained running. All pilots below used the same Q01 P2 snapshot, B continuation, hand-pair table, and per-root random seeds. No pilot overwrote the main Q02 column.

## Full-column bottleneck and baseline

The current column has 52,394 ordered three-claim roots and 14,160 compatible hand pairs per root. At 16 rollouts per pair, each new responder column requests about **11.87 billion trajectory rows**. A representative one-worker, one-rollout baseline took **32.24 s** at public index 198, **4.28 s** at index 20,000, and **0.033 s** at index 50,000. Timing one early root does not predict whole-column throughput.

On three sampled roots, the responder-choice path took 40.64 s of 41.25 s of rollout time. Within the choice path, packing histories took 0.005 s, Python grouping took 0.049 s, scattering results took 0.014 s, and actual responder computation took **40.57 s**. This substantially narrows the value of optimizing the per-row Python loop in this workload.

## Isolated one-rollout variants

All three-root variants used indices 198, 20,000, and 50,000 with identical draws. The first group used the existing VM thread environment; the second group pinned OpenBLAS, OMP, and MKL threads to one. Times below are seconds per root.

| Variant | 198 | 20,000 | 50,000 | Saved-value comparison |
| --- | ---: | ---: | ---: | --- |
| Existing vectorized fetch | 32.24 | 4.28 | 0.033 | Reference |
| GPU-side history/hand feature construction and legal mask | 13.87 | 3.44 | 0.029 | All 42,480 values identical |
| Cache touch, owned rows, and per-root reset | 44.78 | 4.01 | 0.028 | Two changed entries at the known hand-27 near-tie |
| Deduplicate first P2 network forward | 34.65 | 3.92 | 0.027 | All 42,480 values identical |
| CPU `np.unique` responder keys | 36.97 | 3.98 | 0.050 | Two changed entries at the same near-tie |
| All four changes together | 10.50 | 4.03 | 0.050 | Two changed entries at the same near-tie |

| Pinned variant | 198 | 20,000 | 50,000 | Saved-value comparison |
| --- | ---: | ---: | ---: | --- |
| Existing vectorized fetch | 37.34 | 3.92 | 0.030 | Reference |
| Touch cached histories | 33.09 | 4.66 | 0.030 | Two changed entries at the known near-tie |
| Copy every cached probability row | 30.14 | 28.07 | 0.029 | All values identical; middle root much slower |
| Clear probability and reach caches per root | 32.46 | 4.24 | 0.027 | All values identical |
| All three cache changes | 41.62 | 10.32 | 0.046 | Two changed entries at the known near-tie |
| Float64 matrix-product choice kernel | 29.03 | 2.24 | 0.028 | All values identical |
| GPU-side feature construction | 14.42 | 3.68 | 0.033 | All values identical |

The two changed entries in cache-touch and responder-key variants are P1 hand 27 against P2 hands 24 and 42 at root `(0,4,5)`. This is the same previously diagnosed responder near-tie; changes to fetch order can flip its selected action. GPU-side feature construction, the float64 matrix kernel, and per-root cache reset did not change any saved value in these pilots.

## Production-shaped eight-worker check

Indices 198–205, 16 rollouts per hand pair, eight workers, identical seeds: the previous vectorized path took **65.03 s**. GPU-side feature construction took **50.03 s** with the existing thread environment and **45.02 s** with threads pinned. Adding the float64 matrix kernel and per-root cache reset took **40.02 s** with threads pinned. All **113,280 saved float16 values matched exactly** across the previous and final paths. This is a **1.62×** measured wall-time improvement on these costly early roots.

The selected path's root-198 rollout used 27.16 of 28.49 seconds in later responder computation. Packing, grouping, and scattering accounted for about 0.64 seconds together. The first P2 network-forward deduplication did not help the one-rollout early-root pilot; a broader P2 probability-sharing design remains untested.

## GPU responder scope

A separate grouped GPU scoring probe keeps responder probabilities on the CPU first and transfers a batch of eight actual public histories to the GPU. This tests scoring only, not the full proposed GPU-resident fetch/reach pipeline. Float64 choices matched for one, four, and 24 hands per history; for 126 hands, one choice differed, plausibly another near-tie. GPU timings varied substantially between repeats because of allocation and shared-device conditions. The current prototype therefore does not establish a whole-root speedup. It does show that a full GPU rewrite must batch many histories and avoid per-history transfers; otherwise sparse hand groups can be slower than the CPU matrix kernel.

An instrumented production-shaped run at early root 198 found **52,528** distinct later `(history, P1 hand)` decisions, involving about **56.2 million** B-network rows. The first later P1 decision had 58 public histories with median 12 requested hands (90th percentile 125). Subsequent P1 turns had 6,763 histories with median 2 hands, then 17,125 histories with median 1 hand, followed by mostly single-hand groups. Requesting all 126 P1 hands at every history would waste most of the work.

The same root took 24.47 s as a single worker: 7.23 s in network inference, 13.13 s in float64 choice scoring, and the remainder in reach, grouping, rollout, and setup. A true GPU-resident scorer could remove substantial CPU scoring work, but scoring alone has a theoretical speedup ceiling of about **2.2× on this root** even if it became free. A full rewrite would have to keep fetched policy rows and reaches on the GPU within bounded batches; moving the present CPU cache to the GPU wholesale would likely reduce worker concurrency. This is a design inference from the measured split, not a benchmark result.

An opt-in float32 scorer with float64 fallback when the top two scores were within `1e-4` matched all 14,160 saved values at root 198. It required float64 fallback for 9,484 of 50,222 requested hands. It took 24.78 s versus 24.47 s for pure float64, so it is not a useful production speedup in this pilot.

## Chunked P2 forwards and additional workers

Direct P2 forwards were split into at most 32,768 trajectory rows without changing the CALL estimator. This made 16 concurrent workers fit in GPU memory on the 64-root current-frontier pilot. The saved table differed in **one of 906,240 entries**, by `3.81e-6`; that is consistent with numerical batch-shape rounding and much smaller than the P2 row-reuse difference. However, wall time was **50.03 s with eight workers**, and **about 45.03 s with 10, 12, and 16 workers**. None beat the simpler selected eight-worker path at 45.03 s. The additional workers appear to contend for the same GPU work. Keep the uncapped path and eight workers in production.

## Worker scaling and duplicated P2 inference

On 64 costly roots (indices 198–261), 16 rollouts, and the selected path, eight workers took **70.03 s**. Ten and twelve workers ran out of CUDA memory. With just the first P2 forward deduplicated, eight workers took **60.03 s**, ten took **65.04 s**, and twelve still ran out of CUDA memory. The eight-worker speedup is useful, but the ten-worker result rules out a simple worker-count increase as the main fix.

The memory failure happened in a later direct P2 rollout forward, not in the depth-one responder fetch. That forward can hold hundreds of thousands of duplicated trajectory rows at once. A second opt-in pilot reused frozen B probability rows across *all* P2 rollout turns. Its result is below. This also bounds the value of a full GPU-resident responder rewrite: the current rollout path must be made memory efficient first, or more responder GPU work will reduce available concurrency.

## Current-frontier paired check

At Q02's saved frontier, indices 12,950–13,013, every variant used 64 roots, 16 rollouts, eight workers, the same per-root seeds, and the same base policy. The table contains **906,240** saved values. Times are whole-pilot wall seconds.

| Variant | Wall seconds | Values changed versus previous path | Maximum absolute value change |
| --- | ---: | ---: | ---: |
| Previous vectorized path | 75.04 | — | — |
| GPU features + float64 matrix scoring + per-root cache reset | **45.03** | **0** | 0 |
| Same, with first P2 forward shared | 50.03 | 964 | 0.11584 |
| Same, with P2 rows reused at every feasible turn | 80.08 | 964 | 0.11584 |

The first-P2 shortcut changed some continuation values substantially despite matching in the earlier small pilot. Reusing rows at later turns did not add further differences, but cost **223.6 cumulative worker seconds** for the extra grouping and copying. Neither P2 reuse variant is suitable for production in its present form. The selected path is **1.67× faster** at the actual Q02 frontier and used less peak worker RSS in this sample (2.91 GB versus 3.52 GB). The 64-root rate is not a whole-column ETA because root cost changes greatly with claim position.

## Decisions and remaining checks

- GPU-side feature construction and the float64 matrix kernel passed the paired-value check and improve production-shaped throughput. Per-root cache reset preserved values and may address the memory growth that forced worker recycling, but its memory benefit needs a longer worker run.
- Cache touching is a real LRU correctness/performance issue, but its observed timing is mixed and it flips the known numerical tie. Copying every row is too slow; an owned slab or group arena would be a better memory design if per-root reset alone is insufficient.
- CPU `np.unique` responder keys and first-step-only P2 deduplication did not improve the measured early-root workload. The responder calculation dominates those roots.
- Keep eight workers under the present rollout memory pattern. Full P2 row sharing and chunked P2 inference were slower or no faster, while changing saved values. Resume only with the exactly matched selected path.

Q02 was resumed from its **12,950-root** durable checkpoint with eight workers, `gpu_features`, float64 `matmul`, and per-root cache reset. The launcher pins OpenBLAS/OMP/MKL threads to one. The Q dashboard on VM port **18790** remained up and returned HTTP 200. At a later check the progress file reported **13,530/52,394 roots**, normal scheduled worker recycling, about 22 GiB GPU memory in use, and no increase in the cgroup OOM-kill count. The resumed production column's 64-root band at indices 12,950–13,013 matched the isolated selected-path table in **all 906,240 saved values**. The column is still in progress, so its eventual whole-column speedup and long-run memory stability remain to be observed.

The relevant code is `scripts/build_cfr69_p2_p1_d1_column.py`, `scripts/benchmark_cfr69_first_response_leaves.py`, and `scripts/benchmark_cfr69_opening_rollouts.py`. Isolated artifacts are on the VM under `artifacts/cfr69_q_opt_baseline_20261023/`, `artifacts/cfr69_q_opt_variants_20261023/`, `artifacts/cfr69_q_opt_components_20261023/`, and `artifacts/cfr69_q_selected_prod_20261023/`.

## Further exact-path investigation, 23 October

The Q01 saved first-reply table gives **nonzero probability to all 126 P2 hands at every one of the 52,394 public roots**. Only 4.8% of roots put over 99% of their P2 mass on the top 16 hands. Dropping hands would therefore be an approximation, not an exact pruning optimization. Q01's 2,000-update checkpoint also has nonzero menu regret at 46,371 roots (88.5%) and 4,509,791 of 6,601,644 root-hand rows (68.3%). A lazy continuation table keyed only by active menu regret would still evaluate most roots. These counts came from `scripts/profile_cfr69_q_p2_range_support.py` and `scripts/profile_cfr69_q01_menu_coverage.py`.

I then tested an opt-in C++ scorer, `scripts/native/cfr69_d1_score.cpp`. It reads the existing contiguous float32 B-policy probability rows directly, and accumulates float64 action scores without making the NumPy `stack` and matrix intermediates. The Python path recomputes a hand with the original float64 matrix scorer when its two top action scores are within `1e-10`. This changes only the deterministic depth-one responder scoring implementation; the Q01 policy, B continuation, random rollout streams, menu, and 16-replicate estimator remain the same.

| Paired roots | Old wall time | Native wall time | Speedup | Changed saved float16 values |
| --- | ---: | ---: | ---: | ---: |
| One costly early root, index 198 | 40.01 s | 30.01 s | 1.33x | 0 / 14,160 |
| 64 roots, indices 12,950-13,013 | 45.03 s | 45.03 s | 1.00x | 0 / 906,240 |
| 128 roots at Q02's saved frontier, indices 30,770-30,897 | 65.09 s | 50.04 s | 1.30x | 0 / 1,812,480 |

The scorer itself fell from 16.40 to 4.86 seconds on root 198, and from 34.90 to 6.69 aggregate worker seconds on the current 128-root band. The 64-root wall result shows that scorer savings do not always translate to elapsed time when startup, GPU inference, and concurrent workers dominate. A 1.30x current-band speedup is a measured local result, not a projected whole-column speedup. All paired values matched exactly after float16 storage, including the current band where the original matrix scorer was rerun in isolation with the same seeds.

The native benchmark artifacts are isolated under `artifacts/cfr69_q_native_real_20261023/` on the 5090 VM. Q02 was resumed from 30,770/52,394 durable roots using the native scorer; a subsequent progress check showed **30,830/52,394**, eight workers running, and dashboard port **18790** responding with HTTP 200. The launcher compiles the small native library if it is missing or its source changes. No existing Q02 values were regenerated or replaced.
