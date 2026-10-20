# Single-GPU 30-claim root throughput

## Question

Does a more expensive GPU process enough additional traversal roots to justify it for the current 30-claim trainer? This measures throughput, not policy quality.

## Method

Each rental ran the same source archive and 30-claim GPU-native trainer: seed 17, 49,152 roots per iteration (9,856 for player 1 and 39,296 for player 2), 24 regret and 6 strategy fit steps, and 8M-row buffers. After three warm-up iterations, batch sizes were swept forward and backward. The table's 4,096-root column uses the geometric mean of its two traversal times. Higher exploratory batches were sampled once, at the end. The timed benchmark lasted 56–118 seconds per GPU; no policy evaluation was performed.

| GPU | Rental $/h | Roots/s at batch 4,096 | Highest observed roots/s (batch) | Peak reserved at largest batch |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 5000 | 0.656 | 7,413 | 7,437 (8,192) | 34.6 GiB |
| RTX 5090 | 0.536 | 10,464 | 11,171 (6,144) | 25.6 GiB |
| RTX PRO 6000 Blackwell Server | 1.348 | 7,373 | 9,777 (16,384) | 48.5 GiB |
| H100 SXM | 1.761 | 10,545 | 11,851 (16,384) | 44.0 GiB |
| H200 NVL | 4.277 | 12,338 | 13,393 (16,384) | 44.0 GiB |

## Interpretation

The H200 was fastest, but its highest observed rate was only about 20% above the 5090's while its rental rate was about eight times higher. At the common 4,096 batch, H100 and 5090 were close; the PRO 6000 did not beat the 5090 even with a 16,384 batch. For the current 30-claim code and root-throughput objective, the 5090 is the best measured value. More VRAM may still be necessary for larger games or networks.

These are short early-training screens, not stable late-training benchmarks. The policy and number of generated records changed between iterations, host CPUs and CUDA builds differed, and the largest batches had only one measurement. Cached CUDA allocations also make post-peak memory figures unsuitable for attributing memory to smaller batches. A frozen-policy, matched-root benchmark is needed before treating the differences as GPU-only effects. Rates are the rental prices observed for these offers with 100 GB disk and can change.

Raw measurements: `artifacts/hardware_benchmark_30_claim_20261012/{pro5000,rtx5090,pro6000,h100,h200}_batch_sweep.jsonl`.
