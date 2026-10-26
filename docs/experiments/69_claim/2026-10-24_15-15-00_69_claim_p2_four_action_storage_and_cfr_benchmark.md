# Four-action P2: compact storage and complete CFR+ updates

**24 October 2026, Europe/London.** Follow-up to the [continuation cost pilot](2026-10-24_13-35-00_69_claim_p2_four_action_cost_pilot.md). All game computation and performance tests used the existing RTX 5090. Q remains paused. No new VM or training meta loop was started; the initial policy menu is still to be discussed.

## Result

The storage/access path and four-action CFR+ implementation now work together at the full **864,501-public-history** size. The final benchmark used **eleven menu options**, 32,768 deals per microbatch, and real two- and three-microbatch updates.

| Update size | Median measured time, excluding first warm-up update |
| --- | ---: |
| Two microbatches, 65,536 deals per player traversal | 0.674 s |
| Three microbatches, 98,304 deals per player traversal | 0.868 s |
| **1,000 of each: projected 2,000-update schedule** | **25.7 minutes** |

This retains the existing Q schedule's **163.84 million deals per player traversal**. There is no reduction in the deal budget to obtain this estimate. The first update includes several seconds of compiled-kernel setup and is excluded from the steady-state median. Six updates were measured in each final trial.

**Important scope:** these are complete CFR+ operations with full-size physical storage, but the full leaf dataset has not been generated. The benchmark repeats saved pilot value blocks across the public-history table. Its output policies are artificial and must not be evaluated as candidates. Actual training values and evolving strategies will change branch counts and runtime. These measurements establish implementation feasibility and throughput, not policy strength or a guaranteed 2,000-update duration.

![Complete four-action CFR timing](../../figures/cfr69_p2_four_solver_20261024.png)

## Implemented storage path

### Disk format

`ColumnWriter` writes independently compressed, checksummed blocks atomically:

- **Dense B/J columns:** float16 values for every compatible hand pair in each block's public histories.
- **Responder columns:** two 64-bit masks per public history identify the raising P1 hands; offsets locate their stored 126-opponent-hand value rows. CALL values are checked against exact payoffs before being omitted.
- Headers bind the game dimensions, public-history ordering, hand-pair ordering hash, P1 utility convention, source policy hashes, and rollout settings.
- Each block has a SHA-256 checksum; Zstandard frames also have checksums. Completion metadata checks coverage and overlap.
- Full-column loading rejects partial columns by default. Missing entries during lookup raise an error; they do not fall back to B or zero.

The rollout builder now supports **`--compact-output`**. Workers write these blocks directly, avoiding an intermediate 22.8 GiB dense column. A resumed build verifies and skips completed blocks. The output directory contains the completed column under `column/`.

### Host RAM and GPU access

The two baseline columns occupy **45.60 GiB** of ordinary host RAM. Eight compact responder payloads in the timing fixture occupy another **13.80 GiB**. The benchmark allocates and fills these arrays; it does not use a tiny table disguised by repeating indices.

The host table itself is not pinned: native CPU code reads it into small pinned output buffers. GPU query indices are copied into pinned staging buffers, a parallel C++ gather reconstructs any exact CALL values and reads the requested stored values, and the results return to the GPU. No disk read or decompression occurs inside a CFR update.

For P1's traversal, every menu option is needed to update menu regrets. For P2's traversal, P1's menu action has already been sampled, so the lookup reads **only the chosen option**. Both paths are implemented and checked against dense reference values.

The lookup buffers are reused on one CUDA stream. The blocking transfer of the next query indices orders the previous use of the output buffer before it is overwritten. Invalid pair indices and invalid menu selections are rejected, including the case where a negative pair index would otherwise alias the preceding public history.

## Implemented four-action CFR game

The explicit tree is P1 `c`, P2 `r`, P1 `a`, P2 `b`, followed by P1's private-hand continuation menu. CALLs at each explicit node are terminal and exact. P2 follows B after the cut.

- P1 traversal expands its opening, response, and menu choices, while sampling both P2 decisions.
- P2 traversal expands both of its decisions while sampling P1's opening, response, and menu option.
- Chance deals use the existing exact hand-pair distribution.
- Menu rows are indexed by **P1's hand**; P2 decision rows are indexed by **P2's hand**.
- Regret increments aggregate across the entire update before CFR+'s nonnegative projection.
- Both P2 decisions have accumulated average strategies. Unvisited rows use the provided fallback policy.
- P2 second-decision arrays store only CALL plus legal raises, about **0.43 GiB per float32 array** rather than a 70-action dense allocation.
- P1's averaged menu policy is omitted because it is not needed for regret updates or exporting P2's policy. P1 menu regrets remain fully present.

An exporter writes `p2_first.npy` and `p2_second_packed.npy`, with a schema describing public and action ordering. In these timing experiments the directory and completion metadata mark the result as **benchmark only**. This is not a newly trained Q policy.

## Optimizations measured

### 1. Remove unnecessary host-memory pinning

The first full-size initialization took **87 seconds**. The baseline source array was pinned despite only being read by CPU code. Keeping it in ordinary RAM, with only transfer buffers pinned, reduced table setup to approximately **9–12 seconds** in subsequent trials. Loading actual compressed full columns will additionally require reading and decompressing their files; that full-dataset load has not been timed.

### 2. Increase internal batches substantially

The outer statistical budget is 32,768 deals. Internal batch sizes control how many already-generated decision nodes and leaf queries are processed together; increasing them does not add samples or change the game.

With the initial implementation, 32,768 parent nodes per internal batch projected to about 158 minutes for the eleven-option schedule. Increasing parent batches to 524,288 and leaf batches to 2,000,000 reduced that projection to about 58 minutes. Batches of 8,192 were much slower. We also tested 131,072 and **1,048,576** parent nodes: the final choice is 524,288, since doubling it again did not improve the median.

### 3. Cache P2's stationary policy within each update

P2's policy does not change during P1's traversal or between its microbatches. Previously every visit rebuilt a probability row and scattered a full vector into the average-strategy accumulator. The P1 pass can visit tens of millions of these nodes per microbatch.

Now the solver:

1. Computes packed P2 probabilities and cumulative distributions once per update.
2. Samples each visit with an independent uniform draw and a compiled, seven-step binary search into the packed CDF.
3. Accumulates visits per P2 infoset.
4. Adds `iteration × visits × policy` to its average once per infoset.

This preserves the probability distribution and average-strategy weighting. It is not sharing one random action across all hidden hands. Different sampling kernels consume random numbers differently, so optimized and reference training trajectories are not expected to match bit-for-bit.

The cache is refreshed after P2's regrets change. P1's newly updated regrets are used during the subsequent P2 traversal; no stale P1 policy is substituted.

### 4. Parallelize host gathers, but measure the upper end

For three-microbatch updates with the optimized batching and eleven options:

| Native gather threads | Median seconds per update |
| --- | ---: |
| 20 | 1.107 |
| **32** | **0.868** |
| 64 | 1.033 |

Thirty-two threads is the selected setting. Sixty-four adds overhead and contention. The final measured peak GPU reservation was approximately **16.8 GiB**, leaving substantial space on the 32 GiB device.

### 5. Check a profile with far fewer CALLs

For a separate stress test, P2's second-decision fallback was uniform over legal actions. Regrets were reset before each update so that the benchmark repeatedly exercised this profile rather than learning away from it. These updates still execute both traversals, regret accumulation, averaging, and clipping; this is a workload stress test, not training.

P1's traversal then queried approximately **83.2 million cut leaves per three-microbatch update**, compared with about 5–8 million in the later reference-profile timing updates. The steady-state median was **2.314 seconds per three-microbatch update**, projecting to about **64 minutes** at the same 2,000-update schedule using proportional microbatch scaling. That stress projection does not include a separate two-microbatch measurement. Peak GPU reservation remained about **16.2 GiB**.

The useful planning range is therefore roughly **half an hour to an hour of CFR** across these tested profiles, not an unconditional 26-minute guarantee or a worst-case bound.

## Correctness checks

1. **Independent recursive traversal:** compare every opening, first-response, second-response, and menu regret increment, plus both P2 average accumulators, against a separate scalar recursive implementation. The test includes repeated infosets, nonuniform private-hand menu policies, and zero-regret fallbacks. It checks both the straightforward and cached policy paths.
2. **Packed storage:** dense and compact lookups match exactly, both when fetching all options and selecting one option.
3. **Real 69-claim values:** pack and load 64 public histories from the previous D1 pilot, querying all 14,160 compatible pairs at each history. **All 906,240 values match bit-for-bit**, including raising hands in both 64-bit mask words.
4. **Data integrity:** incomplete columns are rejected for training; missing entries and incompatible pairs raise errors. An identical block write is idempotent.
5. **Sampler boundaries:** the compiled inverse CDF matches expected choices at zero-probability slots and exact CDF boundaries.
6. **Streaming generation:** a 32-history, two-worker check builds compact blocks directly while comparing continuations with the straightforward rollout. Maximum payoff discrepancy was **7.33e-6** before float16 storage.
7. **Resume:** a separate output directory reused all 32 completed histories. It performed zero responder network queries and zero new rollouts.
8. **Policy export:** both P2 strategy tables are normalized; packed second-decision export took about **1.2 seconds** in the full-size final timing run.

The final recursive check with nonuniform private-hand menu policies differed by at most **3.5e-7** across the compared arrays; earlier checks were within 2.4e-7. This tolerance covers floating-point aggregation order, not Monte Carlo uncertainty in the original leaf values.

## Interpretation and next step

The earlier 1–2 hour allowance for CFR was deliberately provisional. For the tested workload, the implemented path is appreciably cheaper: roughly **half an hour** at the existing deal budget. Adding the earlier **2.7-hour new responder-column projection** suggests approximately **3.1 hours of continuation building plus CFR**, before evaluation, loading, and checkpoint overhead.

Allow roughly **3–4 hours for continuation construction plus CFR** under the measured profiles, then additional time for evaluation, checkpointing, and full-column loading. The full 2,000-update run and actual full continuation dataset have not been produced in this task. The timing fixture must not become the initial training dataset.

Before launching training we still need to agree the initial frozen policies, build their real four-claim columns, wire the two-table P2 policy into the responder/evaluation interfaces, and provide durable checkpoints and enough disk capacity. The storage primitives, complete update kernels, and policy exporter are now available for that work. No policy-strength conclusion follows from these benchmarks.

The existing disk had only roughly 12 GiB free before these tests. Compact columns help greatly, but do not remove the need to plan space for baseline columns, rolling checkpoints, and playable snapshots. No other artifacts were deleted.

## Code and artifacts

- Storage and loader: `scripts/cfr69_four_storage.py`.
- Native batch gather: `scripts/native/cfr69_four_store.cpp`.
- Four-action CFR updates and export: `scripts/cfr69_p2_four_solver.py`.
- Timing fixture: `scripts/benchmark_cfr69_p2_four_solver.py`.
- Recursive/storage checks: `scripts/check_cfr69_four_storage_solver.py`.
- Real-data storage check: `scripts/check_cfr69_four_real_storage.py`.
- Direct compressed rollout output: `scripts/benchmark_cfr69_p2_four_claim.py --compact-output`.
- Timing plot: `scripts/plot_cfr69_p2_four_solver.py`.
- VM results: `/root/liars_poker/artifacts/cfr69_q_four_solver_20261024/`.
- Local metadata: `artifacts/cfr69_q_four_solver_20261024/`; large benchmark arrays and policy files remain on the VM.

Recommended benchmark configuration:

```bash
NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /venv/main/bin/python scripts/benchmark_cfr69_p2_four_solver.py \
 --output artifacts/new_four_action_timing \
 --batch 32768 --microbatches 3 --parent-batch 524288 \
 --value-batch 2000000 --extra 8 --updates 6 \
 --cached-opponent --threads 32
```

This command is explicitly a benchmark using replicated pilot values. It is not a production training command.
