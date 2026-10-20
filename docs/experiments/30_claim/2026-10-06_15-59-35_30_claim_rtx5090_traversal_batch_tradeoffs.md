# 30-claim traversal batch size on the RTX 5090

## Question and method

Would a larger **traversal batch** make the 30-claim neural CFR+ run faster? This is the number of roots processed together on the GPU. It is **not** the number of roots per player per iteration (`K`), nor the regret/strategy fitting minibatch size. Holding `K` and fitting fixed, a larger batch should amortize GPU work, but its peak memory rises with the number and depth of simultaneously live game states. A faster single batch might therefore give little full-iteration benefit, or run out of memory on a longer traversal.

I loaded the saved W2048 30-claim checkpoint from `cfr_plus_30_claim_first_run/main_20261003/w2048` on an otherwise idle RTX 5090 (32 GiB). I first profiled one traversal batch per player with `scripts/profile_cfr_plus_30_traversal.py`. Then I loaded a fresh copy of that checkpoint for each size, changed only `traversal_batch_size`, and ran two **unsaved** training iterations at `K = 16,384` roots per player. Timings below are from the second iteration, after startup. No checkpoint or policy was overwritten. Finally, I ran ten more unsaved iterations at batch 1,024. The old machine's RTX 4060 Ti has 16 GiB, so these settings are **not** transferable to it.

## Results

Single-batch timings include record insertion. Each row sums the two player traversal times and divides by one root for each player. These are stochastic samples, not stable benchmarks; the memory peak is CUDA **reserved** memory, not a guaranteed upper bound.

| Traversal batch | ms per pair of roots | Peak reserved VRAM |
| ---: | ---: | ---: |
| 256 | 0.319 | 7.1 GiB |
| 512 | 0.213 | 8.8 GiB |
| 1,024 | 0.160 | 14.1 GiB |
| 1,280 | 0.156 | 12.1 GiB |
| 1,536 | 0.146 | 24.7 GiB |
| 2,048 | 0.139 | 24.5 GiB |

Full iterations are the better comparison because they include traversal scheduling, replay insertion, and network fitting:

| Traversal batch | Traversal | Regret + strategy fit | Total iteration | Peak reserved VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 2.865 s | 0.131 s | 2.996 s | 16.1 GiB |
| 1,024 | 2.393 s | 0.132 s | 2.525 s | 21.3 GiB |
| 2,048 | 2.162 s | 0.128 s | 2.290 s | 27.9 GiB |

At this checkpoint, batch 1,024 reduced iteration time by **16%** versus 512. Doubling again to 2,048 saved another **9%**, but during that completed run the CUDA allocator warned that a 3.84 GB allocation could not fit in roughly 3.06 GB free. It recovered and the iteration finished; this is a near-OOM signal, **not** a failed training iteration. The ten-iteration batch-1,024 check averaged **2.512 s** per iteration after startup, with a maximum of **17.75 GiB reserved** in that check. The differing 1,024 memory peaks show why a single sampled path does not establish worst-case headroom.

## Decision and limits

- **Use batch 1,024 for an initial W2048 run on the 5090.** It gives a substantial speedup over 512 and completed ten full-size iterations without an allocator warning. Leave other training settings unchanged for this throughput change.
- **Do not use batch 2,048 unattended yet.** The extra 9% measured speed is small relative to its observed memory pressure; longer or different game paths could fail. Batch 1,280 or 1,536 might be a compromise, but neither has a full-iteration stability test.
- **Wider regret networks need their own batch screen.** The W4096 follow-up below tests this rather than extrapolating from W2048.
- **Do not expect batch size alone to fix learning quality.** It leaves the intended root budget and fitting steps unchanged; it mainly changes throughput. GPU chunking can change the random trajectory, so two runs will not be bit-for-bit identical.

The full-iteration table uses one warm iteration per size, so its percentages are screening estimates, not confidence intervals. The ten-iteration check supports stability only for the tested checkpoint and policy trajectory. The old and new VMs can remain running independently; this test saved nothing and did not modify either run.

## W4096 follow-up

**Purpose.** Find the fastest feasible traversal batch for a 4096×4096 regret network at the same late-run root budget. If larger batches save little iteration time but cause allocator pressure, use the smaller stable batch; if they give a substantial gain with headroom, use the larger one.

There is no trained W4096 checkpoint. `scripts/pilot_cfr_plus_30_wide_batch.py` loads the same trained W2048 checkpoint, embeds each regret network into a 4096×4096 dense network by zero-padding its hidden layers, replaces the regret optimizers, and leaves the average networks and replay capacities in place. The initial regret outputs differ by at most `0.00034` in a 128-row GPU check, due to floating-point arithmetic. Thus these are **compute and memory** measurements on a trained policy's game paths, **not** evidence about how a genuinely trained W4096 policy would learn. Every batch starts again from the saved checkpoint; nothing is written back.

The table averages iterations 2–4 at `K = 16,384` roots per player. Peak reserved VRAM is the largest observed within each four-iteration run. A warning means PyTorch reported a failed allocation attempt but recovered; the iteration completed. CUDA may release cached blocks after such a warning, so the reported reserved peak is not a safety certificate.

| W4096 traversal batch | Mean iteration | Mean traversal | Observed peak reserved | Allocator warning? |
| ---: | ---: | ---: | ---: | :---: |
| 256 | 8.485 s | 8.336 s | 14.7 GiB | No |
| 512 | 7.576 s | 7.427 s | 18.1 GiB | No |
| 768 | 7.313 s | 7.163 s | 19.5 GiB | No |
| 896 | 7.361 s | 7.212 s | 28.7 GiB | **Yes** |
| 1,024 | 7.240 s | 7.090 s | 28.5 GiB | **Yes** |

A separate **12-iteration batch-768 check** averaged **7.341 s** over iterations 2–12, completed without an allocator warning, and reached at most **25.1 GiB reserved**. Batch 768 is about **14% faster than 256** and **3.5% faster than 512** here. Batch 1,024 is only about **1% faster than 768** in the short screen, while both 896 and 1,024 emitted failed-allocation warnings. I would use **768 for a first W4096 run on this 32-GiB 5090**, with GPU memory monitored early; 512 is the lower-risk fallback if other processes share the card or longer paths cause pressure. I would not use 896 or 1,024 for an unattended run based on these observations.

Width itself costs far more than batch tuning can recover: the W4096 batch-768 iteration took about **7.3 s**, versus about **2.5 s** for W2048 batch 1,024 on the same checkpoint and GPU. The wider network needs to improve policy quality by enough to justify roughly **3× fewer iterations per hour**. This experiment does not test that quality tradeoff.
