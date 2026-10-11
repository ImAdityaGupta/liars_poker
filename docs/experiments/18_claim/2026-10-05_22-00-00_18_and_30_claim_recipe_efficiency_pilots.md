# 18- and 30-claim recipe efficiency pilots

**Status: CPU pilots and the CUDA batch screen complete (screen run by the combined-run queue, 6 October 2026).** The note below about deferring the screen describes 5 October. On 5 October 2026 the VM's RTX 4060 Ti was already at 99–100% utilisation with three active 18-claim trainers. GPU benchmarking then would change their timings and training throughput. The CUDA pilot therefore refuses to run when another compute PID is present; it was checked and refused all three trainer PIDs.

## Questions and interpretation

1. **Packed CPU strategy records:** can we reduce reservoir/checkpoint size without changing the stored information, and how much sampling overhead does unpacking add? If unpacking is expensive, this is a capacity trade-off, not an iteration-speed improvement.
2. **Hand-dependent first-layer reuse:** can exact opponent-hand queries avoid repeated work? If this only saves the first layer while wider hidden layers dominate, it is not worth changing traversal code.
3. **Traversal batch size:** does a larger GPU batch reduce the traversal-dominated iteration time without exhausting memory? This requires an idle GPU; CPU timing cannot answer it.

The CPU script is `scripts/pilot_cfr_plus_recipe_efficiency.py`. It uses two VM threads, 50,000 synthetic reservoir records, 16,384-record samples, and five repetitions. The packed prototype stores hand counts as bytes, history as packed bits, targets in `float16`, and linear-averaging weights in `float32`. It reconstructs the legal mask from history. It is a **storage and sampling prototype**, not an Algorithm-R reservoir integrated with the trainer. It checks exact reconstruction of features, masks and weights and reports target quantisation error.

The call-query pilot compares a regular two-hidden-layer network forward with splitting its first linear layer into hand and history contributions. The rest of the network is identical. Timings are CPU-only and do not establish GPU speedup.

## CPU results on the VM

| Spec | Current / packed bytes per record | Packed reservoir, both players at 8M each | Baseline / packed sample time, batch 16,384 | Maximum target error |
| --- | ---: | ---: | ---: | ---: |
| 18 claims | 187 / **49** | **0.73 GiB** | 0.21 / **3.42 ms** | 0.000244 |
| 30 claims | 299 / **75** | **1.12 GiB** | 0.26 / **4.51 ms** | 0.000244 |

Features, legal masks and weights reconstructed exactly. Dense `float16` targets need at least 38 bytes at 18 claims and 62 at 30 claims, so the earlier 47-byte estimate cannot apply to 30 claims. At 40M records **per player**, this packed layout alone would occupy 5.59 GiB at 30 claims, before checkpoint staging, O4 copies and model state.

The unpacked 16,384-record sample is about **16–17× slower on CPU** than sampling the current float tensors. Across an O4 refit of 5,000 steps per player, this could add tens of seconds. We have not measured end-to-end GPU transfer or fit time, so this is not a final O4 slowdown estimate. Packing may still be worthwhile for a much larger 30-claim reservoir or tighter disk/GPU memory, but should not be inserted into the next 18-claim combined run merely for speed.

| Spec and regret width | Public histories × opponent hands | Regular / split-first-layer forward | Maximum output error |
| --- | ---: | ---: | ---: |
| 18 claims, W512 | 256 × 10 | 8.27 / 7.49 ms | 3.7e-8 |
| 30 claims, W2048 | 32 × 35 | 50.84 / 51.39 ms | 7.5e-8 |

The first-layer split makes no useful difference at 30 claims on CPU. It is not a measured GPU traversal speedup; do not change call-averaging inference on this evidence. A different optimisation, such as deduplicating repeated public histories, would require its own profile.

## GPU batch screen: plan (5 October)

`scripts/pilot_cfr_plus_traversal_batch_cuda.py` is staged on the VM. It constructs small, otherwise recipe-matched trainers with CPU strategy replay, compares traversal batches, synchronises CUDA timings, records peak memory, and aborts if any other GPU compute process is active. It has **not** run a benchmark yet. `scripts/queue_cfr_plus_18_combined_recipe.sh` is waiting for the current trainers, then will run the 18-claim call-averaging screen and 30-claim screens with and without call averaging before starting the combined 18-claim run. The 30-claim first run needed batch 256 with W2048 and GPU reservoirs; CPU replay may change that limit, but it must be measured. Use equal-root and equal-wall-time comparisons before selecting a production batch.

For an idle VM, the first screens are `--spec 18 --call-averaging --roots 1024 --batches 512 1024 2048` and `--spec 30 --call-averaging --roots 512 --batches 256 512 1024`, each with `--iterations 4`. These are deliberately short; repeat at a larger root count if the ordering changes during warm-up. Also test 30 claims without call averaging to quantify its separate cost. Do not run them concurrently with the current trainers.

**Decision for now:** preserve batch 512 and the existing CPU float reservoir in the 18-claim combined learning run. For 30 claims, benchmark call averaging and batch size before an overnight run; treat packing and larger reservoirs as a separate correctness-and-throughput change, not an automatic speedup.

## GPU batch screen results (6 October 2026)

Run by the combined-run queue on the idle GPU, with CPU strategy replay and four iterations per setting. Data: [`recipe_efficiency_pilot_20261005`](../../data/recipe_efficiency_pilot_20261005).

| Spec | Call averaging | Roots per player | Batch | Seconds per iteration | Traversal seconds | Peak reserved GPU memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 18 | yes | 2,048 | 512 | 0.53 | 0.43 | 0.62 GiB |
| 18 | yes | 2,048 | 1,024 | 0.46 | 0.35 | 0.74 GiB |
| 18 | yes | 2,048 | **2,048** | **0.43** | **0.32** | 1.06 GiB |
| 30 | yes | 512 | 256 | **18.1** | 17.9 | 2.93 GiB |
| 30 | yes | 512 | 512 / 1,024 | 18.3 | 18.1 | 4.41 GiB |
| 30 | no | 512 | 256 | **0.92** | 0.74 | 2.27 GiB |
| 30 | no | 512 | 512 / 1,024 | 0.93 | 0.75 | 4.30 GiB |

- **18 claims:** batch 2,048 is about 20% faster per iteration than 512, with little memory. The combined run uses it.
- **30 claims, call averaging: about 20× the cost of an iteration without it** (18.1 s against 0.92 s at 512 roots per player). As implemented it is not affordable for a 30-claim run. The cost is almost all in traversal: the all-hands opponent queries (35 hands per opponent decision) and the per-chunk likelihood loop.
  - **Before any 30-claim use:** profile, and query each **unique public history** once, scattering the results back to rows, instead of once per row.
  - Without that, the 30-claim recipe should drop call averaging, or apply it only at the deeper, narrower layers.
- **30 claims, batch size:** at 512 roots, batches of 512 and above are the same single batch, so this screen can't separate them. Repeat at 4,096+ roots. Peak memory with CPU replay is about 4.4 GiB at batch 512, well within the card.
