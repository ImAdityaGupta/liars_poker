# Four-action P2: continuation timing, storage, and implementation plan

**24 October 2026, Europe/London.** Measurements on the existing RTX 5090 VM. The three-claim Q loop was paused for this investigation; no four-action training run or additional VM was launched.

## Findings

**The new continuation column looks feasible on one 5090: approximately 2.7 hours at 16 rollouts per nonterminal entry.** This is a projection from 4,096 stratified public histories, not a completed 864,501-history column. The completed three-claim D1(Q09) column took 1.18 hours. Despite having 16.5 times as many public histories, the four-claim pilot projects to only about 2.3 times that duration.

The reason is structural: after four claims, the next player is the deterministic P1 responder. We can compute its decision once per P1 hand, immediately fill all CALL entries, and simulate only the raises. **94.24% of compatible hand-pair entries in the representative panel need no rollout at all.** This is not a claim that 94% of actual games end there: the panel samples table histories uniformly, not according to play frequency.

The other substantial issue is **CFR memory and traversal work**. A complete float16 column is 22.80 GiB. The existing Q solver cannot simply load all these columns onto its GPU. We measured full-size CPU table access and a compact storage scheme, but have not implemented or timed the full four-action CFR loop. Consequently 2.7 hours is a continuation estimate, not an end-to-end meta-iteration promise.

![Four-action continuation timings](../../figures/cfr69_p2_four_action_cost_20261024.png)

## Precisely which game are we proposing?

The explicit game is:

1. P1 opens with claim `c`.
2. P2 calls or raises to `r` — **P2's first learned decision**.
3. P1 calls or raises to `a`.
4. P2 calls or raises to `b` — **P2's second learned decision**.
5. At the cut `(c,r,a,b)`, P1 chooses a frozen continuation option, conditional on its own hand. P2 uses B from its third decision onward.

All CALLs before the cut are evaluated exactly. Both of P2's explicit decisions are optimized together. The continuation menu contains P1 B, P1 J, immediate CALL, and accumulated frozen P1 responders. Each new meta iteration adds one responder and its four-claim values; existing columns remain valid because P2's continuation beyond the cut stays B.

The frozen responder is constructed against the **complete current P2 policy**, including both learned decisions. Its later hand beliefs depend on both earlier P2 actions. The production adapter will therefore need to provide both P2 tables to probability fetching and hence reach calculations. Merely inserting the second table into game playback would be incorrect.

### What the pilot actually used

The main pilot uses **Q09's first reply and B for P2's second and later replies**. This is a valid initial two-decision defender, but is not a newly trained four-action policy. P1 is its full receding depth-one responder: it recomputes D1 choices at every later P1 turn. It does not switch to B after one response.

Two sensitivity panels used pure B throughout, and Q09's first reply with uniform legal play at P2's second reply. The latter is a timing control, not a proposed policy. Changed second-decision tables can change ranges, CALL frequency, and cost, so later iterations must report their actual throughput.

## Size and sampling

| Quantity | Size |
| --- | ---: |
| Four-claim public histories, `C(69,4)` | 864,501 |
| Rank-count hands per player | 126 |
| Compatible ordered hand pairs per history | 14,160 |
| Entries in one full column | 12,241,334,160 |
| One dense float16 column | 22.80 GiB |
| B and J dense baseline columns together | 45.60 GiB |
| Largest representative timing panel | 4,096 histories, all compatible pairs |
| Default Monte Carlo budget | 16 independent replicates per continuing pair |

Each panel draws one public index per equal-sized stratum across the entire lexicographic history list. Sampling only the first few histories would badly exaggerate total cost: in the early-history correctness panel, roughly 98.5% of pairs continued rather than calling.

Workers share a dynamic task queue. A worker takes another batch when it finishes; public histories are not permanently partitioned into eight unequal workloads. For production, expensive early histories should use smaller queue tasks, with larger tasks for cheap histories. This changes scheduling, not values.

## Measured continuation times

The primary long-panel configurations use identical sampled histories, FP32 inference, and 16 replicates unless specified. Times include process startup, computation, and writing the pilot values. Full-column projections scale the measured wall time by `864501 / panel_size`.

| Configuration | Panel histories | Measured wall time | Full-column projection |
| --- | ---: | ---: | ---: |
| 4 workers, 32 roots per task | 4,096 | 57.98 s | 3.40 h |
| **8 workers, 32 roots per task** | **4,096** | **45.73 s** | **2.68 h** |
| 16 workers, 32 roots per task | 4,096 | 46.79 s | 2.74 h |
| 24 workers | — | GPU out of memory | Rejected |
| 8 workers, 128 roots per task | 4,096 | 46.98 s | 2.75 h |
| 8 workers, 8 replicates | 4,096 | 43.28 s | 2.54 h |
| 8 workers, 4 replicates | 4,096 | 39.07 s | 2.29 h |
| TF32 inference | 4,096 | 37.90 s | 2.22 h |
| Shared replica draws across hidden hand pairs | 4,096 | 44.63 s | 2.62 h |
| Extra special case for last-claim CALL | 4,096 | 53.18 s | 3.12 h |
| Pure B defender, otherwise standard | 4,096 | 46.20 s | 2.71 h |
| Uniform second-decision sensitivity control | 4,096 | 35.00 s | 2.05 h |

At eight workers, sampled mean GPU utilization was **84.6%**, with about **13.8 GiB peak GPU memory** in this panel. Four workers averaged 66.8%; sixteen averaged 85.1% and used roughly 25.7 GiB. Additional workers were adding contention and memory, not useful throughput. CPU process RSS is separate: some trials peaked near 10 GB per worker. The container has about 135 GiB RAM available.

A follow-up increased network-fetch batches from 512 histories to 1,024 and 2,048. The projections were **2.74 h and 2.64 h**, respectively. The 2,048 test completed, but logged a CUDA allocator out-of-memory recovery near the device limit. That negligible speed difference does not justify the memory pressure: retain 512. Increasing the batch limits substantially was tested, rather than assuming the old default was optimal.

### Initial optimization comparison

On the smaller 512-history panel, straightforward full-pair traversal took 14.39 s; pruning first-action CALLs took 10.32 s; additionally reusing B probabilities already fetched by D1 took 9.49 s. Batching first-action planning over 32 roots gave 9.14 s. These short trials contain substantial startup costs; use the larger panel for the headline estimate.

The implementation also retains the previous Q improvements: disabled NumPy huge-page advice, reused random buffers, GPU feature construction, stable native request grouping, and native D1 action scoring. It deduplicates requests by public history and acting hand rather than running a fresh D1 search for every hidden hand pair and replicate.

### Where the time goes

For the 4,096-history, eight-worker reference configuration:

| Component | Cumulative worker seconds | Share of these timed phases |
| --- | ---: | ---: |
| Initial D1 decisions, once per hand/root | 14.92 | 4.6% |
| Random draws | 11.25 | 3.5% |
| Subsequent rollout traversal | 292.03 | 90.8% |
| Average, validate, write values | 0.61 | 0.2% |
| Flush and clear caches | 2.79 | 0.9% |

These are overlapping worker seconds, not additive wall-clock stages. Inside responder work, probability fetching/inference/transfers took 135.36 worker seconds and action scoring 53.43. Those counters overlap the phases above and must not be added again. About **456 million network rows** were evaluated across the panel.

This explains why four replicates are only 15% faster: many unique responder queries still need computing. Fewer trajectories do not remove the same fraction of D1 planning work. Keep 16 replicates initially.

## One-time baseline columns

Unlike a deterministic responder, B and J can mix at the first continuation decision. We integrate their CALL probability exactly and sample the conditional raise continuation. Deduplicating policy inference across repeated `(history, acting hand)` requests and generating random draws on the GPU helped considerably.

- B against B: **2,048 histories in 34.18 s**, projecting to **4.01 h**.
- J against B, independent draws: **2,048 histories in 37.02 s**, projecting to **4.34 h**.
- With shared draws per replicate and infoset, B against B projects to **3.50 h**, and J against B to **3.39 h**.
- The immediate-CALL menu option is an analytic truth lookup; no rollout table is needed.

Shared draws leave each individual entry's Monte Carlo estimate unbiased, but correlate errors across entries. This can affect a solver selecting actions based on the table. It is an optional sampling design, not an exact equivalence claim. The default recommendation is independent draws.

B/J construction is a **one-time setup cost**, not a cost repeated whenever a responder is added. Existing three-claim tables cannot simply be relabelled as four-claim values: an expectation over P2's action does not identify each conditional continuation value.

## Storage: avoid paying for the dense representation

### Lossless on disk

Compressing pilot values in blocks of 64 histories with Zstandard level 3, and checking byte-for-byte decompression, gave:

| Column | Projected compressed disk size |
| --- | ---: |
| B/B, independent draws | 3.95 GiB |
| J/B, independent draws | 5.74 GiB |
| B/B, shared draws | 3.28 GiB |
| J/B, shared draws | 4.61 GiB |
| D1(Q09), independent draws | 0.98 GiB |

These are projections of compressed **float16 values**, with no extra quantization. They do not eliminate the original sampling error or float16 rounding. Compression throughput ranged from roughly 215 to 900 MB/s of uncompressed input on these tests; decompression ranged from 610 to 2,080 MB/s. Compression should be a minor addition relative to hours of rollouts.

### Compact responder columns in memory

At each public history, store a 126-bit mask of P1 hands that CALL. Reconstruct those entries from the claim truth table. Store continuation values only for the remaining raising-hand rows, plus offsets. Keeping a simple full 126-opponent-hand row for each raiser projects to **1.74 GiB per responder column**, before optional compression. The raising-hand fraction is 6.75%; the compatible-pair fraction is 5.76% because some hand pairs are impossible.

This representation is exact relative to the dense stored estimator: it removes entries whose value we already know. It does not discard unlikely hands. On-disk Zstandard blocks and the in-memory raising-row layout serve different purposes; a compressed file alone does not provide efficient arbitrary GPU lookup.

### CFR arrays

- One float32 array over every four-claim P1 infoset costs **0.406 GiB per menu option**. Regrets, average, and update buffer would cost 1.22 GiB per option together.
- For training the P2 policy, P1's averaged menu strategy is not needed by the regret recurrence or P2 averaging. Omitting that diagnostic accumulator saves 0.406 GiB per option. Keep P2's averaged strategy.
- Packing only legal P2 second-decision actions takes about **0.43 GiB per float32 array**, rather than a dense 70-action allocation of about 1.72 GiB.
- B/J baselines can reside in host RAM. Responder columns can use compact hand rows, with bounded GPU residency as the menu grows. We must not let the menu silently exceed GPU or host memory.

Disk also needs provisioning before a long run. After the approved cleanup and these pilots, approximately 12–13 GiB remained. Independent B/J compressed baselines alone project to 9.69 GiB; each packed float32 second-decision policy snapshot adds about 0.43 GiB, before solver checkpoints and new responder columns. A new run needs additional storage or a separately agreed retention plan. Nothing else has been deleted to make room.

## CFR timing: what is measured, and what is not

Q09's existing three-claim solve took **1,114 s (18.6 minutes)** for 2,000 updates, with 32,768 deals per microbatch and schedule `2x1000,3x1000`: 163.84 million sampled deals per player traversal. Four-action CFR does more work at the same budget, because P2 now expands a second decision.

We measured random access to a **full-size, allocated and touched 45.6 GiB pinned host array** holding two float16 baseline columns. The benchmark includes GPU-to-CPU indices, native parallel random gather, and CPU-to-GPU values. Fresh random indices are generated between repeats to avoid measuring a cache-hot tiny working set.

| CPU gather threads | 500,000-row access time | Rate |
| --- | ---: | ---: |
| 1 | 104.7 ms | 4.8 million rows/s |
| 8 | 13.65 ms | 36.6 million rows/s |
| 20 | 5.22 ms | 95.8 million rows/s |
| 32 | 4.45 ms | 112.4 million rows/s |

A branch-count calculation with Q09 first replies, B second replies, and the saved optimized early Q08 attacker gave roughly **91 cut queries per P1-traverser deal and 822 per P2-traverser deal**. These are reference-policy counts, not averages observed during a new CFR training run. Removing second-decision CALLs would raise the first number to about 919; strategies change the traversal workload substantially.

At the existing 163.84-million-deal budget, the reference counts imply about **150 billion cut queries**. The measured two-column access rate alone would account for approximately **22–26 minutes**. This excludes regret matching, sampling, additional menu columns, index construction, GPU updates, averaging, and checkpoint export. It therefore cannot stand in for a full solve benchmark.

**Planning budget:** allow approximately **2.5–3.5 h for the new responder column**, then a provisional **1–2 h for four-action CFR and evaluation**, giving roughly **4–6 h per mature iteration on one 5090**. The latter allowance is engineering headroom, not a measured stage result. Before launching a long loop, implement the packed solver and time full updates at the intended deal count. The first iteration additionally needs the B/J baseline build, roughly another 8 h with independent draws if no suitable four-claim columns already exist.

## Correctness checks and rejected shortcuts

- Matched-uniform replay compared optimized four-claim continuation evaluation with the straightforward full-pair rollout. Maximum pre-float16 payoff differences were about `1.8e-6` on the representative check and `1.14e-4` on costly early histories. These are tolerances for batched neural arithmetic, not a claim of bitwise equality.
- CALL truth and player payoff signs are explicit; values are P1 utilities in `[-1,1]`. Each active pair retains its own hand identities and rollout mean.
- All compatible pairs are evaluated. Hand probabilities are used by CFR's deal sampler, not by averaging unrelated entries inside a leaf row.
- The pilot rollout loop includes the final mandatory CALL even after all 69 claims have been made.
- A forced all-raises path explicitly checks that last CALL and its payoff sign, with both independent and shared draws; a direct four-claim history ending at claim 68 checks the opposite caller parity. Both checks passed on the GPU.
- TF32 saved about 17%, but changed approximately **0.65% of initial hand decisions** relative to the FP32 comparison. Near-tie action changes can alter later trajectories. Do not treat it as a free exact optimization. The table RMS difference was 0.0114, which also includes Monte Carlo trajectory differences and batching changes.
- The final-claim special case reduced network rows but increased measured wall time. Reject it for the default path.
- Twenty-four workers exhausted GPU memory. Sixteen workers and larger task batches were not faster. A GPU is not better utilized merely because more processes or larger batches have been launched.

The pilot is not a replacement for testing the future two-table responder adapter against an independent policy interface. In particular, the optimized early-play diagnostic must use the new second-decision table too.

## Best next optimizations and multiple GPUs

1. **Productionize the measured path:** eight dynamic workers, 32-root planning batches, CALL pruning, cached B probabilities, native grouping/scoring, independent draws, FP32. Preserve per-root completion/checksum metadata and resumability.
2. **Use compressed disk blocks and compact responder rows.** This solves the avoidable storage and GPU capacity problem without changing the game or estimator.
3. **Build the actual four-action CFR solver around batched leaf access**, packed legal actions, aggregate-then-clip updates, and P2 strategy averaging. Time it before deciding the schedule. Increasing deals should be a deliberate compute budget, not an inherited default that overwhelms the new tree.
4. **If more speed is needed, distribute histories across two GPUs.** Each public history is an independent continuation task. No gradient synchronization or NVLink is needed; each worker needs the frozen policy and sends back completed value blocks. Use small dynamic chunks to avoid an expensive final shard holding everyone up.

For a second comparable 5090, a reasonable unmeasured target is **1.4–1.7 h for the responder column** rather than 2.7 h. Two GPUs can also build B and J concurrently. This is not a promise of halving total meta-iteration time: CFR, evaluation, startup, and transfers remain. Provision enough RAM and local disk; a cheap GPU with constrained CPU/RAM could reproduce the previous bottlenecks.

There is no evidence here for an additional order-of-magnitude gain from changing the worker count. The dominant remaining work is genuine later D1 evaluation. Larger gains would require deeper changes such as a persistent batched inference service or a fully GPU-resident responder; those are more involved than the proven improvements above. Renting a second worker is simpler once the solver and storage path are ready. No new VM has been rented.

## Run state and approved cleanup

- Q09's 2,000-update policy is saved. Its three-claim D1 continuation column is complete: 52,394 histories, 4,257.60 s build time.
- The Q loop was interrupted before the Q10 solve. Q09's optimized early diagnostic may need to resume. The existing launcher checks these dependencies and can resume with `bash scripts/start_cfr69_p2_nested_meta.sh 10`.
- Production remains paused during this review. The VM is still running.
- Removed only the approved old guarded-LP continuation cache: **2,700 `column_*.npy` files, 8.746 GiB**, under `artifacts/cfr69_guarded_lp_from_p22_20261021/roots/`. Retained 2,475 saved policy files and the remaining diagnostics. The old stopped LP process group was retired before deletion.
- Deletion manifest: `artifacts/cfr69_guarded_lp_from_p22_20261021/removed_continuation_cache.json` on the VM. No other experiment artifacts were deleted.

## Reproduction and artifacts

- VM pilot root: `/root/liars_poker/artifacts/cfr69_q_four_claim_pilot_20261024/`.
- Local metadata copy: `artifacts/cfr69_q_four_claim_pilot_20261024/`, including `overview.json`, per-trial timings, worker reports, root traces, and access results. Large sampled value arrays remain on the VM.
- Continuation pilot: `scripts/benchmark_cfr69_p2_four_claim.py`.
- Host access and frontier counts: `scripts/benchmark_cfr69_p2_four_access.py`, `scripts/native/cfr69_four_gather.cpp`.
- Sweeps: `scripts/sweep_cfr69_p2_four_claim*.sh`, `scripts/sweep_cfr69_p2_four_shared.sh`, `scripts/sweep_cfr69_p2_four_fetch.sh`, `scripts/run_cfr69_p2_four_access.sh`.
- Compression/numerics summary: `scripts/analyze_cfr69_p2_four_pilot.py`.
- Final mandatory CALL check: `scripts/check_cfr69_four_terminal.py`.
- Figure: `scripts/plot_cfr69_p2_four_pilot.py`.

Example representative pilot, run on the VM:

```bash
NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /venv/main/bin/python scripts/benchmark_cfr69_p2_four_claim.py \
 --output artifacts/my_new_four_claim_pilot \
 --count 4096 --workers 8 --root-batch 32 --fetch-batch 512 \
 --mode cached --reps 16
```
