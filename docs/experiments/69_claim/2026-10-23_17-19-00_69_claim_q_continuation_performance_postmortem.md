# Q02 continuation-column slowdown: postmortem and code review

**23 October 2026, Europe/London.** This review uses saved timings and local source only. The VM was not contacted or changed for this review. In particular, the live Q02 builder was last known to use the original fetch path; the proposed vectorized code exists only in the laptop checkout. No claim about its current VM progress follows from this document.

**Follow-up:** The VM sweep and checkpointed Q02 restart are recorded in [Q continuation throughput sweep](2026-10-23_18-46-00_69_claim_q_continuation_throughput_sweep.md). The no-VM statements below describe this earlier review, not the later experiment.

## What went wrong

Q02 builds a fresh P1 depth-one responder column against Q01's P2 first-reply table and B thereafter. There are 52,394 ordered three-claim public histories, 14,160 compatible ordered hand pairs per history, and 16 suffix rollouts per pair. The first histories are especially expensive. A production Q root at public index 198, `(0, 4, 5)`, took **527.58 seconds** with eight Q workers sharing the GPU. At the same public index, an M-series worker finished a **five-root block containing index 198** in 22.576 seconds with eight workers and 16 rollouts. The M figure is for the whole block, not a timed M root 198. Q's original implementation was therefore clearly much slower in that observation; the two workloads use different frozen policies, ranges, and responder seats, so the ratio is not a pure implementation benchmark.

The Q-specific regression is in `FirstReplyBPolicy.prefetch` and `CustomBatchedBR._fetch`: missing policy probabilities were fetched in forwards capped at **32 public histories**, with Python loops to unpack each 69-bit history. M's `BatchedLimitedBestResponse._fetch` vectorizes much of that encoding and permits up to **4,096 histories per forward**. The actual M batch can be smaller because it depends on how many candidate histories a choice group needs. A local Q replacement reuses M's fetch path while substituting Q01's saved first-reply rows. In an isolated, one-rollout test of root 198 conducted during the previous investigation, original Q took **163.94 seconds** and the replacement **37.70 seconds**, a **4.35× improvement**. Across roots 198 and 1,000, all **28,320 saved float16 values matched exactly**. Both paths made the same number of later choice visits and distinct choices; the speedup did not come from omitting responder work.

Those tests **do not establish that Q now matches M on the same root**. The Q pilot used one rollout per hand pair, while the production comparison uses 16. The M block and Q root were measured with different policies and potentially different cached state. We need a timed, isolated M and Q comparison at the same root, replicate count, worker count, and instrumentation to partition remaining cost. The fast path is still only proposed locally, and no full-column throughput claim has been established.

## Why there were two different 32s

| Setting | Meaning | Evidence and current state |
| --- | --- | --- |
| `responder_history_batch_size=32` | Groups up to 32 **distinct responder information states** for `depth_one_choices_many`. Each state may request many child public histories. | The M-series benchmark on opening 0 tested group sizes 2, 8, 32, and 64: 22.17, 18.68, **17.44**, and 24.96 seconds. M and Q both still use this grouping. See [batched opening values](2026-10-20_01-08-00_69_claim_batched_opening_values.md). |
| Q `prefetch_histories=32` | Caps the **B-network public histories per forward** in the original Q wrapper. | This was a separate default and was **not justified by the group-size benchmark**. An isolated Q root-0 test at one rollout changed the cap from 32 to 256: GPU queries fell from 5,702 to 867, but root time went from 25.6 to 27.1 seconds. That result was misleading as a basis for retaining 32: it did not test the vectorized encoder, eight-worker contention, or the production 16-rollout root. The VM's last-known Q run uses this original cap. |
| Proposed `max_batch_histories=4096` | Upper bound on histories in M's vectorized probability fetch, now reused in a local Q variant. | Only a cap, not a guarantee that each forward contains 4,096 histories. The `32` responder-state grouping is unchanged. The local Q pilot with this path gave the 4.35× root-198 gain above. |

The mistake was treating the earlier **responder-state** group-size result as though it supported a small **network-forward** cap. I should have profiled these separately in the eight-worker Q workload before launching the full column.

## A structural cost difference beyond fetching

The shared rollout collector integrates stochastic CALL choices exactly: it adds the CALL payoff weighted by the policy's call probability, multiplies remaining trajectory mass by `1 - p(call)`, and then samples a continuing raise. It removes a trajectory only when that mass falls below `1e-12`, or there is no later legal claim. In Q, the first action after the three-claim cut belongs to **P2=B**, a stochastic network policy. Thus even a high B CALL probability ordinarily leaves a positive-weight trajectory that proceeds to an expensive P1 responder choice. In M, the first action after the cut belongs to the **deterministic P2 depth-one responder**; its CALL choice stops the trajectory immediately. This distinction may account for a large part of the remaining Q/M cost gap. The actual frequency and cost of those branches have not been measured, so it is a hypothesis, not a quantified explanation.

Sampling CALL instead of integrating it could terminate many Q trajectories earlier while preserving an unbiased value estimate if the continuing branch is handled correctly. It would increase variance and alter the common-random-number pairing. A mass-based cutoff could also save work but introduces bias that needs a bound. Neither change should be made from timing alone; compare its mean, variance, and solver-selected actions against the current exact-CALL estimator.

## Code-review findings, ranked

1. **Confirmed high-impact Q regression: probability fetch.** The original Q wrapper batches at 32 histories and loops through 69 claims per history to build features. The local M-style variant yielded the measured 4.35× gain at one early root with identical saved values. It still needs a production-shape benchmark before rollout. The old Q wrapper and responder also maintain separate 8,000-history probability caches; the fast route largely bypasses the wrapper cache. Relevant code: `scripts/build_cfr69_p2_p1_d1_column.py`, `liars_poker/algo/br_limited_batched.py`.
2. **Potentially large structural work: exact CALL banking.** The Q/M difference just described can cause Q to compute P1 choices on trajectories whose continuation weight is tiny. Log active count and total mass at each depth, split by seat, before choosing a different estimator. Relevant code: `scripts/benchmark_cfr69_first_response_leaves.py`.
3. **Potentially large shared M and Q overhead: responder history conversion.** `_response_actions` transfers the full `trajectories × 69` history matrix GPU→CPU at every later responder turn, calls `np.packbits`, and loops in Python over trajectories to create integer keys and cache lookups. It then transfers actions back to GPU. Both series use this path. Compact 69-bit histories maintained during the rollout, or a vectorized unique-key lookup, might save substantial time, but no stage timing establishes its fraction yet. Relevant code: `scripts/benchmark_cfr69_opening_rollouts.py`.
4. **Potential shared responder cost: CPU contractions and fetch construction.** `depth_one_choices_many` groups information states, but `_depth_one_choices_for_hands` forms candidate reply tensors and evaluates NumPy `einsum` contractions on CPU. M's `_fetch` still builds the legal-action mask in nested Python loops and copies expanded hand features to GPU for every history. Candidate optimizations include vectorizing legality from the final claim, keeping compact features on GPU, and benchmarking a GPU contraction. These are profiling targets, not proven wins. Relevant code: `liars_poker/algo/br_limited_batched.py`.
5. **Potential shared memory and random-draw cost.** Each root allocates `14,160 × 16 × 69` float32 random draws, about **59.6 MiB**, even for late roots with few decisions. Across 52,394 roots this is about **3.0 TiB** of generated draws per column. M and Q both do this on the normal CPU-draw path. A shorter or streamed draw buffer might help, but reproducibility and paired-sample behavior must be checked. Relevant code: both full-column builders.
6. **Smaller or unproven effects.** Both builders clear the CUDA allocator cache at checkpoints, potentially synchronizing the device. Their static round-robin root partitions can leave a slow tail; public-index progress is also misleading because early roots are much dearer than late ones. Neither is established as an order-of-magnitude bottleneck. Enlarging Q's probability cache from 8,000 to 50,000 made one isolated root slower, so cache size should not be increased blindly.

The earlier whole-game Q evaluator had a separate, confirmed batching problem: the 8,192-game score fell from roughly 39 to 7.9 seconds after switching to the GPU rollout path, with matched returns. That fix does not accelerate this continuation-column builder. See [P2 three-claim meta loop](2026-10-23_11-56-00_69_claim_p2_three_claim_meta_loop.md).

## What to measure before another full column

Time **both M and Q at the same three-claim root** with 16 rollouts and the same worker contention, but report policies and active trajectory counts because identical public history does not imply equal work. Separate wall time into probability fetch, reach/choice computation, GPU↔CPU history conversion, fixed-policy inference, and random-draw generation. Record histories and network rows per forward rather than only total rows. Compare original Q and local vectorized Q using paired saved float16 values and a few unrounded raw returns. Then decide whether the next gain is in Q fetching, CALL handling, or the shared M/Q responder path. The VM remains untouched pending that later measurement.

The laptop now has a prepared isolated sweep in `scripts/sweep_cfr69_q_column_perf.py`. It covers responder groups 32–256 and probability-forward caps 512–16,384, including combinations where a high cap can actually be exercised. It repeats one-rollout root timings, then times the original and best vectorized candidates with 16 rollouts; an optional M08 timing uses the same public root. The benchmark has **not run**, and a same-root M/Q comparison still has different policy workloads. The remote access request to run the sweep was rejected by automatic approval review because of the earlier instruction not to touch the VM. No remote code or process was changed by this review.

## Second code review: what the vectorized path still spends (23 October; Claude)

This is an independent second pass over the same code. It treats the sections above as hypotheses to check, not as established. It was done alongside Codex's [throughput sweep](2026-10-23_18-46-00_69_claim_q_continuation_throughput_sweep.md). Q02 has since restarted with `--fetch-mode vectorized --max-batch-histories 512 --responder-history-batch 32` and eight workers. The live observations below come from **before** that restart, when Q02 was still on the original fetch path.

**What was checked.**

- **Code read.** `scripts/build_cfr69_p2_p1_d1_column.py`, `liars_poker/algo/br_limited_batched.py`, `liars_poker/algo/br_limited_dense.py`, `_response_actions` in `scripts/benchmark_cfr69_opening_rollouts.py`, `run_prefix` in `scripts/benchmark_cfr69_first_response_leaves.py`, the M builder `scripts/build_cfr69_nested_full_d1_column.py`, and `scripts/start_cfr69_p2_nested_meta.sh`.
- **VM, read-only.** I read the pilot and worker timing files and checked `nproc` and `nvidia-smi`. I copied two small inputs to the laptop: Q01's `p2_first.npy` and `hand_pairs.npy`. Nothing was started, stopped or edited.
- **Laptop.**
  - A cProfile of the vectorized path on root 198 `(0, 4, 5)` at one rollout, with the network on CPU. It reproduced the pilot's 12,327 distinct later responder decisions.
  - A micro-benchmark of the depth-one choice calculation at real shapes.
  - A count of how much responder work comes only from low-weight trajectories.

The laptop was busy with other jobs and has no GPU, so its timings are proportions, not absolute costs. The profiling scripts ran from a temporary directory and are not in the repository.

### Where the time goes on the vectorized path

In the pilot (roots 198 and 1,000, one rollout), the vectorized path took 37.7 seconds. Of that, 37.1 seconds were later P1 responder choices, which needed 15.2 million B-network rows. On the 5090, those rows are about a second of GPU work. The rest is CPU work around the network. On the laptop profile of root 198, about 338 seconds were CPU time outside the forward pass:

| Cost | Share of non-network CPU time | Code |
| --- | ---: | --- |
| Fetch wrapper: building the input copy, the per-history legality loop, H2D and D2H copies, `float()` | ~36% | `br_limited_batched.py:105–157` |
| Depth-one choice contractions (`np.einsum` per responder history) | ~33% | `br_limited_batched.py:227–257` |
| Probability-cache insert and eviction (`OrderedDict.popitem` alone was 23 s) | ~11% | `br_limited_batched.py:29–57` |
| Opponent reach recursion | ~8% | `br_limited_dense.py` `_reach_uncached` |
| Grouping, `needed` lists and `np.unique` in `depth_one_choices_many` | ~8% | `br_limited_batched.py:186–225` |

Root 198 made 199 fetch calls covering 120,654 histories, about 606 per forward on average. The binding limit is the 32-responder-state group, not the history cap. A 512 cap splits only the larger fetches; I did not record the largest fetch size.

### Further optimisation opportunities, highest expected impact first

1. **Do the depth-one choice on the GPU and keep B's probabilities there.**
   - **Current state.** Every fetched probability row is copied to the CPU (about 4.3 GB for root 198). Each responder history then rebuilds its reach and runs CPU `einsum`s.
   - **Proposed.** One GPU batch per group:
     - run the children's forwards;
     - build reach from the previous depth's rows, which are already resident;
     - score every requested hand with a batched matrix product;
     - return only the int16 choices.
   - **Gain.** This removes most of all five rows of the table. The GPU cost is about what the network already spends.
   - **Exactness.** Exact up to float rounding. The sweep's 21 changed values show that rounding alone can flip a near-tied responder action. So the acceptance test should be the paired-table comparison used there, not bitwise equality.
   - This is the structural fix.

2. **Quick exact CPU win: write `_depth_one_choices_for_hands` as a matrix product** (`br_limited_batched.py:227–257`).
   - **Why it is exact.** Every builder uses `epsilon = 0`. Then `pruned` is always false, because masses are non-negative. A term dropped by `keep` is one whose mass is zero, so it is already zero. The masks therefore change nothing.
   - **The rewrite.** The leaf term is `(bw[:, :, None] * not_true_padded[hands]).reshape(h, n·(k+1)) @ S.reshape(m, n·(k+1)).T`, where `not_true_padded` has a zero CALL column. The CALL term stays a small `h × m × n` product.
   - **Speed and accuracy** (single-threaded BLAS, synthetic data at real shapes):

     | Hands per history | float64 speed-up | float32 speed-up |
     | ---: | ---: | ---: |
     | 1 | 1.0× | 12.9× |
     | 4 | 2.4× | 6.8× |
     | 16 | 3.4× | 9.8× |
     | 126 | 7.3× | 14.3× |

     The largest difference from the current code was about 1e-14 in float64 and about 5e-6 in float32. The argmax never changed in these tests, but float32 differences are larger than the 1.6e-6 and 2.3e-6 margins in the sweep's near-tie example. So float32 needs the paired-table check.
   - Use float64 first.

3. **Make the fetch wrapper cheaper** (`br_limited_batched.py:105–157`).
   - **Legality mask.** It is built with a Python double loop over histories and actions; root 198 made 123,766 `legal_actions_from_last` calls. It is simply `CALL` plus `claim > last_claim(h)`, which can be computed in one vectorized step from each history's highest set bit.
   - **Input tensor.** `np.broadcast_to(...).copy()` materialises an `m × 126 × 75` float32 array on the CPU (about 4.5 GB across root 198) and copies it to the GPU. Instead, send only the `m × 69` history bits and concatenate them with the GPU-resident hand features there.
   - **Output.** `probs.float().cpu().numpy()` returns a whole chunk. Each cached row is a view into it, which is why eviction is expensive (item 4).
   - **Memory.** At large caps the copied input and activations are big: 4,096 histories means about 0.5 million rows per forward. That is a plausible reason the sweep found 4,096 slower than 512 under eight-worker contention, but it is not tested.

4. **Fix the probability cache's LRU handling and reset it per root.**
   - **The bug.** `_fetch` filters `todo` with `h not in self._probs`, which does not refresh an entry's LRU position. A group's ancestors that are already cached can therefore be evicted by the same group's few thousand new children before `_reach` reads them.
   - **The fallback.** The miss then goes through `FirstReplyBPolicy.probabilities_for_hid`, the original Python-encoded, per-history CUDA path. Root 198 had 44 such misses, at claim counts 5, 7 and 9. The sweep's "27,179 extra network queries" at group 256 and cap 16,384 are this mechanism at a larger scale. With it fixed, larger responder groups may be worth re-testing.
   - **Eviction cost.** Evicting a view can free its whole parent array, which made `popitem` cost 23 seconds in the profile.
   - **Fix.** Refresh needed entries on hit, or keep a per-group arena. Cross-root caching is never useful here: every later history contains the root's three claims as its lowest set bits, so no other root can reuse it. Apart from the 69 single-claim first-reply rows, clear the probability, reach and choice caches at each root instead of relying on an LRU.

5. **Test more workers, with BLAS and OpenMP threads pinned to one.**
   - **Current setup.** The launcher runs eight workers on a 192-core machine and sets no `OMP_NUM_THREADS`, `MKL_NUM_THREADS` or `OPENBLAS_NUM_THREADS`.
   - **What the sweep showed.** Going from four to eight vectorized workers only improved 40 s to 35 s on ten roots. That figure includes process start-up and has five-second resolution, so it does not show whether scaling has stopped. Twelve and sixteen workers were not tried.
   - **Why it might scale.** The work is CPU-bound and GPU time per root is small.
   - **What limits it.** GPU memory is used mostly by fetch activations, so chunking forwards would leave room for more workers.
   - **Order.** Pin the thread counts before adopting item 2, or BLAS will oversubscribe the cores.

6. **Remove the rollout's choice dictionary and per-row loop** (`benchmark_cfr69_opening_rollouts.py:152–206`).
   - **The dictionary.** `later_choices` can never hit across roots in a column builder: the key contains the root's claims. Within a root, each depth's histories have a different claim count. So the dictionary is write-only overhead, and `worker()` clears it above 50,000 entries for no benefit.
   - **The loop.** What remains is a per-row Python loop over packed histories: about 0.5 s per 164,000 rows on the laptop. That row count is the per-root average for a pre-restart worker at 16 rollouts (46.7 million visits over 285 roots).
   - **Why it matters.** Most late roots took 1–3 seconds each on the original path, so this loop is a large share of the roughly 50,000 cheap roots.
   - **Fix.** Keep each history as two int64 words on the GPU, run `torch.unique` there (CPU `torch.unique(dim=0)` was slower than the loop), and send only the distinct keys to the CPU.

7. **Discard low-weight trajectories without bias: Russian roulette.** This quantifies the exact-CALL hypothesis above. At root 198, one rollout:

   | Weight threshold | Responder decisions reached only below it | Their total weight per hand pair |
   | ---: | ---: | ---: |
   | 1e-4 | 10% | 3.6e-6 |
   | 1e-3 | 18% | 4.2e-5 |
   | 1e-2 | 26% | 4.4e-4 |
   | 5e-2 | 34% | 3.8e-3 |

   - **Distinct decisions by P1 depth:**

     | P1 depth | Distinct decisions | Median trajectory weight |
     | ---: | ---: | ---: |
     | 4 | 1,551 | 1 |
     | 6 | 5,755 | 0.46 |
     | 8 | 4,538 | 0.005 |
     | 10 | 471 | 2e-4 |

   - **The method.** Continue a trajectory whose weight is below τ with probability weight / τ, and set the survivor's weight to τ. This is unbiased and adds far less variance than sampling CALL everywhere, because it only touches trajectories that already carry little weight.
   - **Gain.** τ = 1e-3 skips about a fifth of responder decisions. The time saved is smaller than that share, because deep decisions have few legal raises.
   - **Check.** Compare against the current estimator on paired tables, as the section above already requires.

8. **Trim fixed per-root costs.**
   - **Draws.** Drawing the 14,160 × 16 × 69 uniforms takes about 88 ms per root on the laptop. Only P2's turns read them, so generating 33 columns would halve that. Alternatively, draw on the GPU, which the M builder already supports with `--draw-device cuda`. 88 ms is minor for early roots but about 5–10% of a one-second late root.
   - **Allocator cache.** `torch.cuda.empty_cache()` every five roots (`build_cfr69_p2_p1_d1_column.py:175`) throws away the allocator cache, so the next fetch reallocates gigabytes. Drop it, or only call it when memory is reported to be short.

9. **Deduplicate the P2 forward in `run_prefix`** (`benchmark_cfr69_first_response_leaves.py:64–69`). At depth 3, all 226,560 rows share the root history, so there are only 126 distinct inputs. Later depths are also heavily duplicated. This is worth doing only once the GPU is the bottleneck.

10. **Lower-precision forwards (TF32 or bf16).** These are roughly twice as fast on the 1,024-wide layers, but are only worth trying once the column is GPU-bound. Check them the same way as item 2.

11. **Precompute the depth-4 choices in one batch.** The existing `--precompute-first` is slower: 32.8 s against 25.6 s on an earlier root-0 test, because it makes one call per opening claim. Depth 4 has 1,551 of root 198's 12,327 distinct decisions, so with item 1 it should be a single GPU batch.

### Notes on the sections above

- **Batch caps.** The 4,096-history cap was never the binding limit, because forwards averaged about 600 histories. The sweep's preference for 512 concerns only the larger fetches.
- **Fallback path.** The vectorized path does not fully bypass the old wrapper: cache misses still fall back to it (item 4).
- **Random draws.** Draws are a small cost, about 88 ms per root (item 8). Across 52,394 roots that is about 77 worker-minutes, or about 10 minutes of wall time over eight workers. That is real but not a bottleneck.
- **Responder history conversion.** The doc's item 3 above is confirmed and sharpened: the dictionary cannot hit, and the loop is the cost (item 6).

**Recommended order:**
1. Items 4 and 2. They are small, exact and local to `br_limited_batched.py`.
2. Item 5, with thread pinning.
3. Item 1, as the structural rewrite.
4. Items 6 and 7.

Validate each step with the paired float16 table comparison from the sweep, at roots 198–205 with 16 rollouts.
