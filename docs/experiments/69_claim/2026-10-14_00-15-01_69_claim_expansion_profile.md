# 69 claims: expansion timing and schedule verification

## Purpose

Choose affordable expansion and fixed root counts before launching the next
learning comparison. Wider expansion may improve target quality but can
multiply work deeper in the tree. Small root counts can also underfill the
GPU, so seconds per root must be measured at more than one batch size.

## Verified historical schedule

On 14 October the trainer's deployed `neural_cfr_plus_gpu.py` SHA256 was
`9975d5bc6f803aac0fc13843ad95e026f49e7c9ca58639de1021fe2e3d40e4ad`,
matching the laptop. Its caller passes `(depth - traverser) // 2`, starting
at zero. The sampler indexes the schedule directly by that own-decision
number and repeats its final entry. Full-first expansion overrides decision
zero without shifting the later indices.

The deployed L1 manifest stores `[4, 2]`. Therefore the LR screen used
**full/2/2/...**, not full/4/2. The archived 69-claim overnight manifest has
the same sequence; its recipe description is corrected on this evidence.
The 30-claim sparse-selector archive instead stores `[30, 4, 2]`, which
really is full/4/2. Do not relabel that experiment. Raw manifests and
checkpoint contents are not edited: preserving them allows an independent
reconstruction of what ran.

## Timing method

Runner: `scripts/benchmark_cfr_plus_69_expansion.py`. Only this new script is
copied to the existing idle RTX 5090; no core algorithm code is replaced.
Compare full/2, full/4/2, full/8/2, full/4/3, and full/20/10/2. Each uses
the full production 2048x2048 regret and 1024x1024 strategy networks, 24/6
fitting steps, 8M replay capacities, CPU strategy replay, skip-ahead insertion
and traversal microbatches of 1024. CALL stays exact.

Use two workloads: fresh initialized networks without a ready Q, and L1's
final saved networks with its ready Q256. The checkpoint is only read.
These are timing probes, not continuations: network weights are reset before
each case, fitting optimizers and reservoirs start empty, and no checkpoint
is written. Thus mature reservoir insertion and warm optimizer cost are not
fully reproduced. Q fitting and O4 are excluded and must be added separately
when budgeting a learning run.

Warm up the GPU once with a tiny iteration, then test nominal K=256, 2048,
4096 and 8192 in ascending order. A nominal K specifies the existing rounded
0.6K/2.4K player allocation, not K roots per player. Every case logs traversal
time per total root, full iteration wall time, fitting breakdown, sampled
claim edges, regret and strategy rows, and peak GPU memory. Per-case and
overall time limits bound the pilot. Larger cases are skipped when projected
regret rows exceed 80% of buffer capacity, or a smaller case times out/OOMs.
This is a safety decision, not a measured result for the skipped case.

## How to interpret it

- Lower traversal seconds per root at higher K indicates better amortization,
  not better learning. K and inference microbatch size are different knobs.
- Compare fresh and trained workloads; learned policies can make tree sizes
  quite different. Neither is a worst-case guarantee for future training.
- Wider expansion is viable only if its time and generated rows are affordable.
  A large nominal K is not useful if data must be discarded before regret fitting.
- These are short single-iteration screens, not precise throughput rankings.
  Repeat promising close comparisons before using small timing differences.

## Results

The main fresh-network sweep took 111 seconds for measured cases and
cleanup; the trained-network sweep completed all five schedules through
K=8192. Setup and checkpoint loading are outside those timing budgets.
The source checkpoint remained unchanged. Seven local schedule/root tests
passed; real GPU iterations completed with production record insertion.
Two benchmark-driver setup errors were corrected before the affected timing
cases: resetting a strategy reservoir is different from clearing a regret
buffer, and Q's saved input width is 81 whereas the regret encoder is 75.
Neither required changing the core algorithms or source checkpoint.

At **nominal K=4096**, actual roots are **2432/9856**, or 12,288 in total:

| Effective schedule | Fresh iteration | Fresh traversal per root | L1-final iteration | L1-final traversal per root |
| --- | ---: | ---: | ---: | ---: |
| full/2/2... | 4.15s | 263 microseconds | 1.07s | 72 microseconds |
| full/4/2... | 6.35s | 409 microseconds | 1.22s | 83 microseconds |
| full/8/2... | 10.38s | 679 microseconds | 2.08s | 152 microseconds |
| full/4/3... | 7.81s | 500 microseconds | 1.47s | 104 microseconds |
| full/20/10/2... | Not completed: smaller K hit OOM | — | 5.30s | 404 microseconds |

![Iteration costs at several fixed root counts](../../figures/cfr69_expansion_profile_20261014.png)

Bars compare complete traversal-plus-24/6-fitting iterations; no Q refit or
O4 is included. Missing bars are failures/skips, not zero cost. These are
short screens, with no uncertainty bars. The left and right panels are
different policy/Q workloads, not before-and-after causal measurements of Q.

### How high can K go?

K=8192 means 4928/19648 actual roots. E42, E82 and E43 all completed on fresh
networks with microbatch 1024, taking 13.36s, 22.90s and 14.79s per iteration.
Their peak allocated GPU memory was 18.3, 24.0 and 20.8 GiB. Their largest
per-player regret counts were 2.67M, 4.47M and 3.61M, below the 8M capacities.
These are measured feasible cases, not guarantees for every future policy.

At K=4096 those three generated at most 1.45M, 2.21M and 1.78M regret rows
per player in the fresh workload, leaving appreciably more headroom.
Going from K=2048 to 4096 generally improves or maintains traversal throughput;
4096 to 8192 gives no consistent additional throughput benefit. For example,
fresh E42 is 422, 409 and 447 microseconds/root at those three K values;
trained E42 is 106, 83 and 85. Larger K can still improve sampling quality,
but this pilot does not test that benefit.

### The wider candidate

Full/20/10/2 completes on the trained L1 workload at K=8192 in 10.15 seconds,
with 15.7 GiB peak allocated GPU memory and only 0.39M/0.53M regret rows.
Its K=4096 workload costs about 4.35 times E42's complete iteration and
expands about 5.30M own-claim edges. That is sufficiently fast to investigate,
but not equivalent in compute to E42.

Fresh networks are much harder. At nominal K=256 it completes in 2.57s,
generates 0.56M/0.37M regret rows and peaks at 16.1 GiB. At K=2048 it hits
CUDA OOM with microbatch 1024. Reducing the microbatch to 128 also hits OOM;
thus root-microbatch reduction alone is not enough under these settings.
The bounded follow-up with microbatch 128 and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` completed at K=2048:
**21.84 seconds per iteration**, including **17.99 traversal** and **3.80 regret
fitting** seconds. It generated **5.39M/2.84M regret rows**, **16.56M own-claim
edges**, and peaked at **27.18 GiB allocated / 30.18 GiB reserved**.
This is feasible, but leaves little memory margin. The allocator result is
one short case, not a broad memory-safety validation. K=4096 for this schedule
would project more than 8M first-player regret rows from this workload and
is not a defensible from-scratch choice with the existing buffers.

The follow-up also completed K=1024. These extra cases have a different
microbatch and allocator from the main bars, so they are retained separately
in the exported data rather than silently merged into the main comparison.
No cap was reduced and no buffer overflow was accepted to make them finish.

### Takeaways

- Nominal K=1024 is not a hardware requirement. K=4096 and even 8192 worked
  for E42/E82/E43. **K=4096 is the current practical starting recommendation**:
  substantially more roots than 1024, good throughput, and more headroom than 8192.
- E43 is worth keeping: it broadens later own decisions for a modest measured
  cost above E42. E82 costs more because it broadens the earlier second decision.
- Wider budgets can be affordable once play is learned, but initial trees
  need separate checks. Do not set K using the late checkpoint alone.
- If full/20/10/2 must join a **same-K** comparison from scratch, nominal
  K=2048 is the largest tested working choice, with the smaller microbatch
  and expandable allocator. At that K it costs about 6.6 times fresh E42's
  iteration; testing the wider arm is a deliberate compute expense.
- Policy evolution changes traversal cost dramatically. Fixed-K arms should
  stay fixed, but their memory and row-count safety must be monitored rather
  than assuming the pilot establishes a global bound.

Full timing records are in
[the compact export](../../data/cfr69_expansion_profile_20261014.json).
No main learning arms have been launched; both rented VMs remain available.
