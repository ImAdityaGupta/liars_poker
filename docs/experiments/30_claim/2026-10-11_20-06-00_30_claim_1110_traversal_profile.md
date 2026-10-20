# 30-claim traversal profile at the 1,110-minute policy

## Purpose and method

This profile asks where GPU traversal time goes for the saved 1,110-minute regret networks. The full trainer checkpoint was not saved, so `scripts/profile_cfr_plus_30_traversal.py` loaded the current-policy networks into the original trainer recipe. The 8M CPU strategy reservoirs were marked full with `seen=80B`; their records were never read or fitted. The O4 average network is not part of traversal.

Each measurement is one 1,024-root batch for one player, with CUDA synchronized around it. The baseline used FP32 and no record saving. Component timings use separate passes and are not additive. These are batch timings, not full-iteration measurements.

| Traverser | No records | Both record types | Network forward | Reverse backup | Strategy rows | Peak reserved VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Player 1 | 105 ms | 165 ms | 90 ms | 3.1 ms | 508k | 11.5 GiB |
| Player 2 | 31 ms | 40 ms | 19 ms | 2.7 ms | 96k | 11.5 GiB |

The first player does substantially more traversal work per root. Inference is the largest single cost; saving strategy records is the main extra cost. Regret-record insertion adds little.

## Follow-up: inference

The same networks were profiled with FP32, `torch.compile(dynamic=True)`, and BF16 autocast. FP32 and compiled runs used five and three repeats respectively; BF16 used three. Values below are median traversal times without saving records.

| Mode | Player 1 | Player 2 | Forward time, P1 / P2 |
| --- | ---: | ---: | ---: |
| FP32 | 104.6 ms | 29.9 ms | 91.6 / 19.4 ms |
| `torch.compile` | 104.9 ms | 30.9 ms | 90.3 / 19.1 ms |
| BF16 autocast | 45.1 ms | 23.6 ms | 30.3 / 7.2 ms |

Compilation did not help. BF16 substantially reduced inference and traversal time. On real traversal inputs, the BF16 regret-matching policy differed little from FP32: mean TV was 0.00077 for player 1 and 0.00034 for player 2; p95 TV was 0.00273 / 0.00140. Greedy-action disagreement was 0.125% / 0.024%. This is promising, not yet a training recommendation. The trainer's `amp_dtype` also changes fitting forwards, so the benchmark does not isolate the effect of enabling BF16 in a full run. Test inference-only BF16 separately and compare learning and exact average-policy exploitability before adopting it.

## Follow-up: strategy-record insertion

Correction to the initial profile diagnosis: production uses `DeviceReservoirBuffer` on CPU, not the legacy NumPy `ReservoirBuffer`. Its insertion uses vectorized Torch operations, and the measured `add_many` time includes CPU transfer. The target is therefore not a Python per-record loop.

A skip-ahead Algorithm-R prototype sampled the next retained rows by inverting the probability of skipping each successive stream row, then copied only those rows into the CPU reservoir. At the synthetic late-run state used here (capacity 8M, 80B records already seen), a 508,204-row batch retains about 51 rows on average. The candidate was tested inside actual traversal, changing only strategy-buffer insertion:

| Traverser | Current `add_many` | Skip-ahead `add_many` | Strategy-only traversal: current → skip-ahead |
| --- | ---: | ---: | ---: |
| Player 1 | 37.9 ms | 0.9 ms | 145.7 → 106.3 ms |
| Player 2 | 4.7 ms | 0.4 ms | 35.6 → 31.4 ms |

A 10,000-trial small-reservoir inclusion check was consistent with uniform sampling (chi-square 7.97 with 19 degrees of freedom), but the original `lgamma` inversion was **not safe for production**. At 80B seen / 8M capacity, its computed one-row log-survival was 0 instead of about -0.000100005. It has now been replaced by geometric-proposal thinning: propose events at the current maximum inclusion probability, then accept using the exact inclusion-probability ratio. Local tests cover small-reservoir inclusion, large-count event frequency, first-event survival, and RNG-state restoration.

With the repaired sampler, a matched three-repeat 1,024-root GPU profile measured player-1 strategy insertion at 40.65 ms for the current sampler versus 7.57 ms for skip-ahead; strategy-only traversal was 147.1 versus 113.8 ms. For player 2, insertion was 4.99 versus 2.73 ms and strategy-only traversal 37.3 versus 34.7 ms.

The sampler is now a production `DeviceReservoirBuffer` mode with its own RNG state serialized in each buffer checkpoint. New CPU-backed device reservoirs choose skip-ahead by default; GPU-backed reservoirs keep the current sampler. New neural CFR+ runs therefore use skip-ahead automatically when strategy replay is on CPU. An explicit `strategy_reservoir_sampler="current"` preserves the old mode. Local tests cover row/target/mask/weight alignment, small-reservoir inclusion, large-count event and slot distributions, buffer resume, and trainer checkpoint loading; all pass. Legacy checkpoints load with their original sampler rather than silently changing on resume. This validates sampling and resume mechanics, although it does not prove equal learning curves over a long run.

### Complete-iteration benchmark

On a separate RTX 5090, both modes ran the same 30-claim W2048 trainer recipe with 1,024 roots per player, 24 regret fit steps, and six strategy fit steps. After one warmup iteration, each CPU strategy buffer was filled with valid copied rows and marked as having seen 80B rows. Ten complete iterations followed. This reproduces late-run insertion probability and 8M-row capacity, but **not** a naturally evolved reservoir or the 1,110-minute network weights.

| Reservoir | Mean iteration | Median of final five | Final traversal | Final regret fit |
| --- | ---: | ---: | ---: | ---: |
| Current | 0.395 s | 0.337 s | 0.224 s | 0.104 s |
| Skip-ahead | 0.318 s | 0.280 s | 0.167 s | 0.105 s |

The mean full-iteration gain was **19.5%**; the final-five median gain was **17.1%**. Fitting time did not change. A 200k-capacity benchmark at the same seen/capacity ratio gave a similar result. The gain should emerge mainly once the strategy buffer is full and `seen/capacity` is large; it is not an early-training speedup. Raw JSON is saved locally under `artifacts/sampler_validation_20261011/`.

## Paired inference-only BF16 pilot

The trainer now has `inference_amp_dtype` separate from fitting `amp_dtype`; the pilot kept fitting FP32. Two 18-claim arms used the same seed, architecture, 1,024 roots per player, and 200 CFR+ iterations, differing only in traversal inference precision. Exact average-policy exploitability was 0.05327 for FP32 and 0.05123 for BF16 inference. Measured training time was 54.2 versus 56.8 seconds. Thus this one short seed shows no quality failure, but also no speedup on the smaller 18-claim network. It does not establish a 30-claim training-quality result; the 30-claim forward-only profile above remains the evidence for potential throughput benefit.

Pilot policies, exact results, and matched sampler profiles are in `artifacts/bf16_inference_pilot_200/` on the laptop.

## Files and limits

Raw profiles and JSON summaries are in `artifacts/cfr30_profile_1110_20261011/` and its `optimizations/` subfolder. A 1,024-root batch does not establish whole-iteration speedup; root counts differ by player, and fitting is outside these measurements.
