# Large-tree CFR+ speed and memory study

## Purpose

Make a roughly three-million-edge opening practical on the existing RTX 5090,
and reduce the cost of stronger later solves. This is an implementation study,
not a new policy-strength run. The user requested pausing current evaluations.

The intended next recipe is a full four-ply opening, up to two million extra
edges allocated 50/25/25 by ordinary/P1-deviation/P2-deviation reach, 16 growth
stages, and 8,192 final CFR+ updates. Later solves target 65,536 extra edges and
1,024 updates. None of that production run is launched by this study.

## What growth-state retention means

Each short selection solve helps choose which frontier nodes to expand next.
Retaining regrets for surviving real actions carries that information forward.
New decisions have zero initial regret. Restarting averages avoids mixing
strategies defined on different approximate games; the final fixed-tree phase
provides the played average. With 16 stages times 16 updates, these are only
256 selection updates, versus thousands of final updates. They are not meant
to dominate the budget. Tree reconstruction, copying, and inspection can still
cost more than those update counts suggest and must be measured separately.
The current transfer retains real-action regrets and gadget state; CALL/M leaf
regrets and all played averages restart after growth. Retention is a warm start
for the next short selection pass, not a claim that 256 updates replace the final
fixed-tree solve. It is inexpensive once copied/normalized in place.

## Preserved experiment state

On 25 November 05:52 UTC, coordinator 320699 was stopped. Its worker and three
older, already-stopped scorers were terminated to release their CUDA contexts.
They were holding about 8 GiB despite being recoverable from atomic score files.
All frozen openings, completed trajectories and policy artifacts remain on disk.
The current partial trajectory may need replaying; completed records do not.
Old schedulers remain paused; do not blindly resume them after their workers
were released. Receipt and score snapshot:
`artifacts/pbs_sog_learning_lab_20261121/large_solver_20261125/pause.json`.

## Measured historical baseline

| Opening | Edges | 4,096-update construction/solve time |
|---|---:|---:|
| C1 | 264,696 | 310 s |
| C2 | 1,024,235 | 2,463 s |
| C4 | 2,072,809 | 7,138 s |

C4's earlier smoke peaked at 28.293 GiB allocated, and disabled CUDA graphs
above two million edges. These historical elapsed times include setup and
checkpoint work; new comparisons time the update loop separately.

## Implementation candidates

An isolated `scripts/pbs_large_choice.py` leaves frozen experiment code intact.

1. Contract CALL/M values in bounded batches grouped by last claim; avoid full
   copies of both frontier reaches and the entire two-action Q array.
2. Fuse public-reach propagation, linear average accumulation, regret updates,
   and regret matching using GPU kernels. Remove large intermediate tensors.
3. Profile backup and matrix contraction separately before further changes.
4. Verify small-game CPU/CUDA agreement, both acting seats, both gadget seats,
   sparse ranges, batched roots, graph/eager agreement and exported handoffs.
5. Time representative later roots and full-size openings, sweep useful batch
   sizes, and test three million edges including growth and serialization.

The game, private-hand support, alternating CFR+ update order, float32 state,
CALL/M model, linear own-reach averaging and numerical roundoff floor stay the
same. Small floating-point reduction differences are permitted and measured.

## Running observations

- The first CPU and GPU update/inspection checks agree within their numerical
  tolerance. An initial test incorrectly used a one-opening export API for a
  batch of two; this was a test-harness error, not a policy change.
- Graph/eager execution differs by about 2.2e-6 in a small test's policy entries;
  a bitwise-equality assertion was inappropriate. Numerical checks remain.
- Performance results and remaining limitations will be appended below.

## Measured update improvements (06:33 UTC)

All runs use the existing RTX 5090, all 246 hands per seat, float32, alternating
CFR+, the same frozen projected continuation matrices and explicit CALL/M leaves.
These timings concern the solver, not whole-game evaluation or playing strength.

| Implementation / tree | Edges | Seconds per update | Peak allocated GiB |
|---|---:|---:|---:|
| Unchanged solver, eager | 1,024,235 | 0.864 | 13.79 |
| Unchanged solver, CUDA graph | 1,024,235 | 0.590 | 13.85 |
| Fused tree operations, bounded frontier | 3,121,387 | 0.492 | 27.23 |
| Plus fused CALL/M processing and reusable contraction buffers | 3,121,387 | **0.327** | **27.40** |

The last measurement used 32 timed updates. The 3.12M stress topology uses a
simple uniform selection score to test capacity. The separate full growth
smoke uses the actual 50/25/25 score and 16 stages; its result is recorded below
when complete. Projection from 0.327 s/update: 4,096 updates take about 22.4 min,
8,192 about 44.7 min, excluding tree growth, checkpointing and export.

### What changed

- Fused GPU kernels propagate reaches, accumulate own-reach averages and perform
  bottom-up value backup/regret matching. They avoid full edge-by-hand Q,
  advantage and reduction temporaries during each update.
- The two-action frontier policy is derived from regrets when needed. Keeping
  another complete frontier policy tensor was redundant (~4.8GiB at3.12M).
- CALL/M contractions remain dense batched matrix operations grouped by claim.
  Fused gather/update kernels and two reusable input/output buffers replace
  many temporary reach, probability, action-value and advantage arrays.
- The two reach arrays and one value array are reused across alternating seats
  and CUDA-graph replay. No strategy or private-hand support is pruned.
- Destructive export and growth inspection release training-only GPU tensors
  before allocating BR workspace; retained real-action regrets are offloaded
  to host RAM during growth.

### Failed probes and fixes

An initial3.12M implementation failed on a separate frontier value tensor.
Writing directly into backup workspace and eliminating persistent frontier
probabilities fixed eager execution. CUDA-graph warmup/capture then exposed
additional allocator pressure. Smaller chunks worked; fusing the frontier and
reusing its contraction buffers also made larger65,536-row chunks fit. These
were finite smoke failures, with evaluations already paused and saved results
untouched.

A custom tensor-core contraction with three-term TF32 arithmetic was checked
against float64 but was slower than cuBLAS in the measured cases; it is not the
recommended path. Ordinary float32 cuBLAS remains selected.

## Correctness checks so far

- 16 CPU/CUDA checks passed: alternating updates, both actors, either gadget
  seat, sparse ranges, batches, graph/eager execution, exported policy/bounds,
  and bounded selection distributions against the unchanged implementation.
- Real 246-hand sparse-range roots, 256 updates: largest normalized root-value
  difference 1.31e-6 utility; largest BR-value difference 2.38e-7. Since utility
  is win/loss in[-1,1], the corresponding win-rate differences are half these.
- Some individual action probabilities differ more near indifference, especially
  for impossible or almost unreached hands. The largest observed discrepancy
  was 0.0122 at zero own reach. We record root-row and reach-weighted differences
  separately; value agreement alone is not a claim of bitwise-identical policies.
- The integer topology and bulk regret-transfer implementations have separate
  exact-equality tests. Full-size growth, checkpoint recovery and export are
  the remaining operational gates at this point in the log.

## Full growth path and the transition allocation (06:50 UTC)

The first 16-stage attempt reached about 3M edges but failed in the old transfer
helper: `normalize(regrets)` allocated another 2.5 GiB policy tensor before
copying into the already allocated destination. This was a transition failure,
not an update-loop failure. The optimized transfer and restore paths now write
regret matching directly into the destination policy buffer.

`LargeTree` builds exactly the same integer topology/indices using NumPy
operations instead of repeated Python scans of millions of edges. Bulk regret
transfer maps matching decision histories, then transfers contiguous action
groups, avoiding a Python dictionary entry for every action. Five additional
exact-equality tests cover topology and transfer; 21 tests now pass in total.

The rerun completed all 16 actual 50/25/25 stages:

- Final tree: **3,121,385 edges**; target left two unspent edges.
- Final 32 updates: **10.31 s**, or **0.3222 s/update**.
- Peak allocated memory through growth/final solve: **28.04 GiB**.
- Stage 11 setup fell from 25.79 s to 15.21 s; stage 13 from 28.85 s to 17.70 s.
- Checkpoint saving/reloading and playable export verification continue next.

Artifacts are finite test outputs, not a new competitive policy: the final
solve has only 32 updates. They must not be compared to the 4096-update candidates
as evidence of strength. No candidate evaluation has resumed.

## Final optimization results and completed gates

The last backup optimization groups parent nodes by legal-action count instead
of padding every node to the largest action count at that depth. At 3.12M edges,
padded action slots fell from 22,372,714 to 4,272,887. Forced-CALL nodes use a
separate flat path. This preserves every legal action and every private hand.

| Tree | Previous implementation | Final implementation | Speedup |
|---|---:|---:|---:|
| 1,024,235 edges | 0.5897 s/update, graph | 0.05934 s/update, graph | 9.94× |
| 2,072,811 edges | 1.6622 s/update, eager | 0.11257 s/update, graph | 14.77× |
| 3,121,387-edge stress tree | Did not fit | 0.16263 s/update, graph | Newly feasible |

Peak allocated memory is 8.98 / 18.27 / 27.39 GiB respectively. The full-size
actual 16-stage selected tree has 3,121,385 edges; its checkpoint and playable
export both passed reload checks. The final benchmark is a 64-update probe;
the production run will establish sustained speed.

Twenty-two CPU/CUDA tests passed, including the single-claim forced-raise edge
case, which must not be mistaken for a forced CALL. Real 246-hand tests cover
both actors and both protected-seat orientations over 256 updates, with root
values and BR values agreeing to roughly 1e-6 utility or better. No tensor-core
approximation or lower precision is enabled.

Sweeps covered frontier chunks 4k–262k, hand tiles 8–128, and later-root batch
sizes 1,4,16,32,48. Production keeps the validated 32-hand tile and 65,536-row
opening frontier chunks. Same-topology later batches improve throughput, but
distinct selected trees cannot simply be treated as one identical-tree batch.
The production integration retains shared sibling queries and GPU-parallel
tree/hand operations; it does not claim all whole-game roots are batched together.

The final protected-seat later-root probe (66,807 edges) measured0.01123s/update
at batch1 and0.10276s/update at batch32: about3.5× aggregate root throughput at
batch32, with18.32GiB peak. This is an opportunity for future heterogeneous
evaluation batching, not a speedup already claimed for the production scorer.

The full-size handoff integration passed in **161.17 seconds**: actual saved
opening, early uncovered histories, full 64k/1,024 later solves, both defender
seats, exact repeat-query agreement, legal normalized rows, and complete games
against minimum-raise-then-D1. Representative later solves in those games took
about 18–25 seconds including tree growth and final solve.

Compact results are saved locally in
`artifacts/large_solver_20261125/compact_metrics.json`; large policies/checkpoints
stay on the VM. The construction smoke checkpoint is about 5.19 GiB and its
playable export about 2.65 GiB including metadata.

## Authorized production follow-through

The user subsequently authorized launching the full policy once optimization
finished. See [the overnight recipe and evaluation queue](2026-11-25_07-30-00_large_opening_overnight.md).
This reuses completed growth, continues to 4,096 then 8,192 updates, and evaluates
both saved policies with stronger later solves. Old evaluation queues remain
paused, and no old artifacts have been deleted.
