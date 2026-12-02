# Uniform-six solver: further speed work

## Objective

Reduce complete-update time on the existing RTX 5090 while preserving the
uniform-six game, selected extensions, alternating CFR+, fixed12 stored
integers, and reach-weighted policy averaging. The reference uniform update
was about 33 seconds. This is distinct from updates after adding extra edges.

Production `production_uniform6_10m_v1` reached **160 committed updates** and
5,625,000 extra edges. Recent updates were about **54 seconds**. Its next
read-only selection pass was interrupted for these diagnostics; all 160
updates and the nine completed growth stages remain in the durable trace.
No historical artifacts were removed. Restart requires reconstruction from
that trace, so the plan is to validate changes before one controlled restart.

## Tests in progress

1. Measure compression, transfers, and solver work separately at actual array
   sizes. Test batched nvCOMP encode/decode, verifying exact decoded integers.
2. Remove repeated GPU-to-CPU support checks in expanded-child processing;
   compare skipped groups and outputs against the existing implementation.
3. Reduce synchronization between small child batches, with explicit stream
   ordering and exception-safe completion.
4. Validate improvements on complete uniform updates and on the saved grown
   topology. Microbenchmark gains alone do not establish a faster solver.
5. Preserve the old runtime and record a versioned transition before resuming.

The installed compression API is nvCOMP 6; batch buffers are constructed with
`as_arrays`, not a `BatchArray` constructor. See [NVIDIA's API reference](https://docs.nvidia.com/cuda/nvcomp/py_api.html).

## Findings

### 14:02 UTC — state distributions

A representative four-ply suffix after 32 updates has zero fixed12 integers
in about 94% / 86% of the two real-action regret arrays, but only 50% / 38%
of the two latent-leaf arrays. Many remaining integers are small. A simple
dense 12-bit format would therefore waste substantial memory for large arrays;
the existing entropy compression remains a relevant baseline. These are
throughput-probe states, not measurements of the production policy's strength.

Results, rejected variants, correctness checks, and deployment status will be
appended here as they become available.

### 14:40 UTC — complete-tree improvement, not just a microbenchmark

Two matched five-update runs used the complete **154,617,246-edge** uniform-six
tree, the same partition layout and the same frozen continuation game. Both
included online first-four policy averages and durable trace writes.

| Measured fifth global update | Reference | New storage path |
|---|---:|---:|
| Seconds | 35.91 | 25.28 |
| Stored state, GiB | 119.10 | 106.53 |
| Reserved pinned state slabs, GiB | 141.06 | 133.06 |
| PyTorch GPU allocations, GiB | 16.20 | 17.02 |

This is **29.6% less time**, or about **1.42 times the throughput**. The older
33-second result came from a different measurement, so the matched 35.91-second
reference is the appropriate denominator. Initial updates include compilation,
allocation and changes in compression ratio; they are not steady-state timings.

The changes preserve the existing fixed12 integers exactly:

- Separate their low eight bits and upper four bits before entropy compression.
  The streams compress better than interleaved 16-bit integers; the decoder
  reconstructs the identical values and uses the same float32 dequantization.
- Reuse a PyTorch-owned nvCOMP output buffer. Repeated native output allocation
  was expensive at these sizes. This produced most of the measured gain.
- Share quantizer scratch space between arrays while retaining each array's
  original stochastic-rounding salt and counter.
- Pin immutable topology metadata and defer parent-state completion fences,
  with explicit CUDA events before subsequent reads.

Representative six-partition cycles improved by roughly 20–28%. Increasing the
leaf batch from 16,384 to 32,768, 65,536 or 131,072 was slightly slower, so the
16,384 setting remains. Batched nvCOMP encode was also slower (10.50 versus
9.62 ms for four representative arrays), so it was not adopted.

### Correctness and remaining probes

The repeated-growth/restart comparison passed **169 updates with zero maximum
regret error**, including the new storage path and batching. Byte-layout tests
also matched decoded integers and float32 values exactly over non-aligned sizes,
zero arrays, large arrays and repeated buffer reuse.

Read-only latent-leaf contractions were about **1.8 times faster** in the
representative large-suffix probe; root-value differences were at most
`4.55e-13`. A small grown-tree comparison found identical complete selection
score arrays. Its initially selected set was empty, so an additional uniform
reach case is being checked before claiming equivalent nonempty selections.
Cold small-test times include compilation and are not a production speed claim.

Two last transport experiments are pending: overlapping parent-state writes on
a separate CUDA stream, and keeping policy-average host arrays pinned to remove
per-partition CPU waits. Raw packing limits for small child arrays are also being
swept upwards. Each remains opt-in until correctness and complete-update timing
justify enabling it. Production is still preserved at update 160 while these
gates finish; no training progress is being replaced by the probe runs.

### 14:59 UTC — expanded-child sweep and a rejected overlap optimization

The full-tree old/new comparison found **zero differences** in all five recorded
upper strategy traces, upper regrets, averages, strategies and value sums.
The additional uniform-reach selection check selected **80 branches** in each
implementation, with identical branches and zero score differences. Its warm
small-tree timing was 3.04 versus 0.60 seconds; this is not a large-tree ETA.

For the saved 10M-edge expansion topology split into 16 growth stages, the most
fragmented parent contained 615 original child groups. The batching retains
each group's original integer quantizer layout and joins only independent
floating-point computation. Increasing the maximum child-array size eligible
for direct 12-bit packing gave:

| Maximum integers per raw child array | Local cycle, seconds |
|---:|---:|
| 1,048,576 | 1.263 |
| 4,194,304 | 1.091 |
| 16,777,216 | 1.052 |
| 1,073,741,824 (effectively all) | 0.927 |

This probe's stored bytes were identical for the final three limits, so their
timing differences should not be read as three distinct format improvements.
The useful result is avoiding many small ANS calls: about 27% lower local-cycle
time than the old threshold. Across the entire saved expanded topology, raw
children have a conservative 16.17 GiB upper bound. The parent-format saving
makes this feasible; the existing host guard still falls back to compression
as memory fills. Full production timing remains to be measured.

Separate-stream parent D2H writes passed the numerical checks and improved a
representative isolated cycle from 1.45 to 1.16 seconds. **However, they were
slower in the complete tree:** the last-three median was 35.43 seconds versus
25.28 for the simpler optimized path. They will remain disabled. The final
average-storage test therefore runs without this overlap option. The briefly
started combined probe was stopped; its logs remain, and it is not a completed
benchmark. The decision to deploy is based on whole-tree timings.

### 15:09 UTC — final decision and production resumption

The direct pinned-average variant also passed the numerical checks, including
**all 165 exported early-policy pages with zero differences**, but its steady
full-tree timing was 27.50 seconds. It remains disabled. Removing a visible
CPU fence is not necessarily an end-to-end improvement when transfers and
prefetch already share bandwidth.

The deployed path is therefore the **25.28-second** configuration, plus the
validated child and read-only-selection optimizations. Last-three medians were
36.19 seconds for the reference and 25.28 seconds for the deployed path:
**30.2% less time / 1.43 times throughput**. No further precision reduction,
fewer hands, smaller tree or reduced update budget was introduced.

Production resumed at **15:06 UTC**, PID **56557**, using frozen runtime
`production_uniform6_10m_speed_v2`. The original run name and durable trace
remain `production_uniform6_10m_v1`. It preserves 160 committed updates and
nine growth stages; the interrupted read-only scan is recomputed. The new
runtime is currently reconstructing the streamed state (3/165 partitions
completed at 15:08). The cost of this reconstruction is separate from steady
update timing. **The new rate for the grown production tree is not yet known**;
the 25-second measurement is for the complete uniform-six tree without extensions.

Deployed execution flags:

```text
--resume --fast-storage --fast-children --fast-readonly
--raw-child-limit 1073741824
```

The host-memory guard retains control over raw child packing. The original
game, partition layout, leaf batch16,384, alternating updates, fixed12 storage,
quantizer identities, reach-weighted averages, growth schedule and final8192
updates remain the same. `launch_before_speed_v2.json` and
`speed_transition_v2.json` record the preserved boundary and runtime change.
The usual `scripts.control_pbs_six` helper now uses the new immutable runtime.

The source archive is **3,157,200 bytes**, downloaded and independently hashed
on the laptop:
`25031b1f1257e8e8ab258fad0871150bb0daa962af116b929a81526ad0666d51`.
Detailed measurements and validation receipts are saved in
[the portable result record](../../data/pbs_uniform_six_speed_20261129.json).
All historical experiment artifacts remain; no VM lifecycle changes were made.

### 16:13 UTC — production expansion and the rising timing curve

Read-only inspection confirms that production has resumed genuine new work:
update 165, ten of sixteen growth stages, 6,250,000 extra edges, and
160,867,246 total edges. Each growth stage adds about 625,000 edges, extending
selected six-ply frontiers by two plies, after 16 selection updates. Selection
allocates 50% of the edge budget to ordinary reach and 25% to each player's
deviation reach. The final 8,192-update phase starts after all growth stages.

Historical timings below are medians of the last eight updates at each stage;
the new-runtime row instead reports its latest two individual warmed updates.

| Execution / extra edges | Seconds per update |
|---|---:|
| Original, uniform six only | 33.63 |
| Original, +0.625M | 42.14 |
| Original, +2.5M | 49.24 |
| Original, +5.625M | 54.07 |
| Optimized, +6.25M, latest two | 37.96 / 37.95 |

The rise exceeds the percentage increase in edge count. The irregular child
subtrees introduce additional batching, state transfers and compression work;
their cost is not equivalent to adding the same number of edges to a dense
uniform batch. There is also direct evidence of periodic allocator overhead:
the original runtime logged pinned-pool compactions lasting 11–22 seconds,
including three at growth stage nine. These explain individual timing spikes
in addition to the general growth-related increase. No compaction has been
logged since the optimized restart at this observation, but the post-recovery
sample is still short.

The new runtime's first five update times were 110.03, 65.14, 42.20, 37.96 and
37.95 seconds. Its rolling median initially includes startup costs and therefore
lags the latest rate. The earlier 25.28-second benchmark was uniform six without
the selected extensions; it was never a measurement of the grown production
tree. The latest growth-selection scan took 173.81 seconds, separately from
CFR update timing. This is a production observation, not a matched estimate
of the contribution of every optimization. The run was left uninterrupted.
