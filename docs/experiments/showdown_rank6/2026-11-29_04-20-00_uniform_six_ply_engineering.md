# Uniform six-ply opening: engineering and validation

**Status: built, validated, and production launched at 10:51 UTC on 29 November.**
The existing 2x2_50 versus G0/G50 matchup queue is paused; completed scores remain.
Dashboard: [uniform-six training](http://localhost:18114).

**Speed follow-up, 29 November 15:09 UTC:** matched uniform-six updates fell
from35.91 to25.28 seconds, with identical recorded strategies and upper state.
Production is recovering its preserved160 updates under the validated faster
runtime. See [the measurements and deployment record](2026-11-29_13-55-00_uniform_six_speed_followup.md).

## Outcome at launch

- **The requested scale works:** 154.6M uniform-six real edges plus 10M selected
  edges completed 20 global updates, a complete restart, and both-seat later-play
  handoffs on the existing 5090.
- **Speed:** uniform-only steady time improved from 209.6s to 33.0s. The full
  expanded stress solve's final two updates took about 59.8s and 63.2s, versus
  roughly 80s before the final batching/storage changes. These are different
  workloads; the uniform-only 6.35x improvement is not a claim of 6.35x on growth.
- **Memory:** full stress state 128.30 GiB in host RAM, 141.25 GiB reserved pinned
  slabs. GPU allocation 18.40 GiB at update boundaries; complete policy
  materialization peaked 25.37 GiB. nvCOMP also uses external GPU allocations.
- **Storage:** compact authoritative trace plus directly stored early averages;
  later pages are reconstructed and cached. A 16-update portable policy was
  206 MB and is independently verified on the laptop. The source archive is 3.14 MB.
  This saves disk, but full restart and cold policy access are costly.
- **Numerics:** scaled 12-bit regret storage, float32 computation. This is an
  explicit numerical approximation, tested against float32 and through replay,
  growth, averages and handoff. It does not prune hands or legal opening actions.
- **Production:** 16 growth stages × 16 selection updates, then 8,192 final updates,
  with the frozen 2x2_50 bank and G50 later handoffs. The final target is **multi-day**
  (roughly 6 days at the two-stage stress speed, before other overhead); earlier
  publications provide review points. There is **no new strength result yet**.

Evidence: [validation receipt](../../data/pbs_uniform_six_engineering_20261129.json).

## Objective

Make a real 5090 training run possible with all six opening plies and roughly
10 million additional selected edges. Use the frozen 2x2_50 continuation bank,
CALL/A/B versus hidden X/Y leaves, alternating CFR+, and linear own-reach
averaging. Commit to the opening until its frontier; use the existing G50
handoff rule afterwards. Selected growth uses the 50/25/25 reach/deviation
allocation. Preserve compatible real-action regrets across growth and restart
averaging after a topology change.

Success includes construction, useful throughput, bounded memory, resumable
checkpoints, and a playable export. A small successful GPU solve alone does not
meet this objective. Numerical tolerances are allowed; approximations must be
identified and checked rather than silently changing the game or averaging.

## Capacity, measured before starting

Research instance 61054688, RTX5090, 32 GiB VRAM. At 04:18 UTC: 19 GiB disk free.
The physical host has 503 GiB RAM, but the container's memory limit is
183,561,617,408 bytes (**171 GiB**). Host `free` is therefore misleading for
planning this experiment. No old artifacts are authorized for deletion here.

The six-ply topology has 132,035,296 public nodes, 154,617,246 real edges and
109,453,344 nonterminal latent-game frontiers. With 246 hands, dense float32
regret and average arrays alone need approximately **1.26 TiB**. The continuation
matrices themselves are small. Per-history solver state is the difficult part.

## Engineering order and gates

The resulting layout is one global game, divided for storage and execution:

```mermaid
flowchart TD
    T[First two plies: resident trunk] --> P[165 batches of independent public prefixes]
    P --> U[Four more uniform plies in each prefix]
    U --> X[Selected frontiers: two additional real plies]
    U --> L[Frozen CALL / A / B versus hidden X / Y game]
    X --> L
    P <--> S[Compressed regrets in bounded pinned host RAM]
    T --> R[Durable upper-policy trace]
    R --> A[Reconstruct exact reach-weighted suffix averages on demand]
```

Each global update runs P1 through **all** suffixes and the trunk, then P2
through all suffixes and the trunk using P1's updated strategy. Sharing a GPU
workspace never merges histories, ranges, regrets, or private information.
Numerical storage uses scaled 12-bit regrets with float32 computation; exact
average reconstruction means the average of this quantized training process,
not a claim of bitwise equivalence to an unquantized float32 training run.

The first four played plies are stored directly. Deeper policy pages and rich
handoff bounds are reconstructed from the trace, then cached with a size limit.
This makes preservation inexpensive but imposes cold-access and recovery costs.
It does not eliminate the cost of eventually materializing a frequently used
part of the policy.

1. Measure sparsity, lossless compression and transfer cost on actual solver
   state at several iteration counts. Do not extrapolate from all-zero buffers.
2. Split after two public claims. Independently store suffix state, but retain
   global alternating updates and correct counterfactual/own-reach scaling.
   Compare against the existing resident engine on identical small games.
3. Replace the global Python topology with bounded partition construction and
   compact history addressing. Share topology only, never private ranges/state.
4. Optimize the largest measured costs. Validate state encodings over longer
   solves; report policy/value error, not only file size or kernel speed.
5. Test selected growth, interruption/recovery, export and frontier handoff.
   Measure peak transition memory as well as steady-state memory.
6. Only launch the large solve after measured capacity and throughput gates
   pass. Publish progress continuously and retain restartable state.

## Important correctness constraints

- A partition is not a separately normalized subgame. Preserve per-hand
  counterfactual weights and the globally averaged realization reach.
- Complete a player's update across all partitions before updating that
  player's upper tree and starting the other player's pass.
- Latent X/Y is hidden from the actor. Do not turn it into an observed action.
- No assumption that ordinary zero reach makes counterfactual updates useless.
- The rich 2x2 handoff bounds need latent average-policy information; the
  single-matrix shortcut does not automatically reconstruct them.
- Real edge counts fit 32-bit indices, but flattened edge-by-hand offsets do
  not. GPU pointer arithmetic must account for this.

## Log

### 04:19 UTC — paused previous scoring

Used the existing identity-checked queue controller. Scores and playable
policies are retained. First diagnostic measures actual uniform-four solver
state at 16, 128, 512 and 2,048 updates, including lossless byte-shuffled
compression and a measurement-only scaled half-precision encoding.

### 04:38 UTC — exact decomposition and deferred averaging pass

Implemented a two-claim partition reference and checked all real regrets,
averages, current probabilities and latent-game state against the resident
engine, through 128 updates, for both actor orientations and depths four/six.
Tests include unnormalized ranges and zero-probability hands. Reassociation of
float32 reach products causes small differences, amplified in nearly indifferent
current strategies; played-average checks use a tighter tolerance.

A second test removes all suffix averaging accumulators during training,
records the upper-tree reach trace, and replays each suffix independently after
training. **All reconstructed regrets and averages are bitwise identical** to
online accumulation, for both orientations through 64 updates. This provides an
exact way to remove roughly half the persistent training state. It adds one
later reconstruction pass; it does not substitute the last iterate for an
average. Production should record the much smaller upper policy trace and derive
the suffix reaches from it.

The combinatorial tree constructor also reproduces the old indexing, including
histories wider than 64 bits, without materializing a Python mask dictionary.
The large test covers the 67-remaining-claim four-ply suffix needed immediately
after the first two claims of uniform six.

CPU quota is **23.04 cores**, despite `lscpu` listing 192 logical CPUs. PCIe is
generation 4, x16. Compression/transfer benchmarks must respect those limits.

### Storage findings and next gate

Actual uniform-four state at 2,048 updates does not compress enough with generic
lossless compression to store all six-ply accumulators. Real regrets are mostly
zero, but latent regrets and average sums are much less sparse. The average
replay result is therefore consequential.

Testing scaled half-precision **storage**, with float32 arithmetic, both nearest
and reproducible stochastic rounding. This is an approximation and is not yet
approved as the production format by these tests alone. It is applied after
every player's update, and assessed using final average policies and values.
Late-game checks are encouraging; an early-game long-run check is also needed.

### 04:43 UTC — first finite queue completed

All five gates completed successfully: replay, implicit topology, partition
equivalence, long late-game precision, and six-ply suffix state measurement.

For the late-game 8,192-update check, stochastic storage rounding had mean root
policy total-variation difference **0.00000821**, maximum entry difference
0.00195, and no measured change in root value or the tiny frozen-game gap.
Ordinary nearest rounding was worse (mean TV 0.000380). These are numerical
checks in a restricted late-game solve, not whole-game strength measurements.

The actual six-ply suffix has better compression than the four-ply opening,
especially in the latent actor state. This is useful evidence, but it starts
after claim 38; full-opening capacity must still be measured directly.

### 04:57 UTC — compute and transport work

The rich 2x2 engine still uses strict float32 `bmm` for its five leaf products.
Added a batched three-term TF32 tensor-core implementation, following the
precision approach already used by the single-M engine. A high-end sweep hit
the GPU shared-memory limit on one configuration; the sweep now skips
infeasible tiles and reduces pipeline stages. No production kernel changed.

PCIe transfers measured roughly 20 GB/s for large buffers. CPU Zstandard
compression is much slower and could dominate full-scale iteration time even
with 24 workers. Installed NVIDIA nvCOMP 6.0.0.12 (CUDA 13 build; no existing
PyTorch dependencies changed) to test GPU lossless compression of the encoded
state. A checksum-verified basic roundtrip passed. The documented zero-copy
interchange and GPU encode/decode API are described in
[NVIDIA's API reference](https://docs.nvidia.com/cuda/nvcomp/py_api.html).

Implemented, pending integration tests: a shared GPU arena, per-shape CUDA
graphs sharing their temporary pool, one-buffer topology transfers, a compressed
host regret store, and global alternating updates through that store. These
changes target allocation overhead and state traffic, while preserving distinct
state for every public history. Early-game precision is being tested separately
through 8,192 updates with all 246 hands and 60 remaining claims.

### 05:04 UTC — integrated streaming gate passes

The shared arena passed repeated switches across four different topology/batch
shapes for 32 updates (maximum counterfactual value difference 1.4e-9).
The complete streamed uniform-six solver then matched the resident reference
through eight updates using lossless GPU-compressed float32 state. Regret
differences remained below 1e-7 in the small-game check. This validates the
plumbing; full-size memory and speed are still unmeasured.

Added a durable upper-policy trace with per-record hashes and a separately
committed upper checkpoint. The proposed restart reconstructs suffix state from
that trace. Replay/export needs its own integration and interruption tests.

### Growth layout decision

Do not append a concentrated ten-million-edge extension into one giant suffix
allocation. Keep each uniform-four suffix (below the two-claim trunk) intact,
and attach selected two-ply child solves at its six-ply frontiers. During each
global half-pass, update those children first and insert their values before
backing up the parent. The same alternating order applies across the whole
hierarchy. This permits arbitrary allocation of selected edges without forcing
one chosen opening branch to fit its entire expansion in VRAM.

The fixed parent topology retains stable real-action rows. Latent choices at a
replaced frontier are no longer part of the played game; their values must be
overridden by the real child subtree, and export/handoff must use that child.
This is an implementation design, not yet a passed growth test.

### 05:30 UTC — precision, recovery and first capacity result

The early-game stochastic-storage test completed 8,192 updates: mean opening
policy total variation versus float32 was **0.0001572**, root-value difference
1.49e-8, and frozen-game gap 1.887e-5 versus 2.250e-5. Nearest rounding was worse
(mean TV 0.004142). These checks support stochastic storage, not lower-precision
CFR arithmetic. An idempotence guard now also prevents quantization drift when
unchanged regrets are repeatedly loaded and saved.

Streamed-vs-resident checks through 32 updates and checkpoint reconstruction
passed, including an incomplete trailing checkpoint record. A 37-claim,
246-hand, full-six-ply capacity probe completed four updates. Its first version
took about 8.4 seconds per steady update, but an audit found that DLPack could
expose the compressor's allocated capacity before its asynchronous used length
was resolved. Copying only the used bytes is now mandatory and covered by a
zero-buffer compression assertion. The repeat will establish useful numbers.

The custom TF32x3 leaf-product kernel was **slower** than the existing library
matrix product at all tested batch sizes, so it is not selected. GPU ANS
compression is much faster than LZ4 on the measured regret buffers and generally
smaller; it is being tested in the full streaming path. No algorithmic shortcut
is being inferred from a microbenchmark alone.

### 05:45 UTC — full-size limit and playable-page validation

The corrected medium probe uses 3.83 GiB of compressed state and about 5 seconds
per update. The first full 69-claim probe fits its GPU workspace (8.63 GiB arena)
but reaches the **130 GiB host-state guard** during the second half-pass of its
first update. This is a real remaining capacity problem; raising the guard
toward the container's 171 GiB limit would leave insufficient headroom.

Testing additional storage layouts, including scaled stochastic fixed-point
codes and per-action hand-vector scaling. These are explicit numerical
approximations and require policy/value checks. A row layout can also preserve
repeated normalized vectors across public histories, which the original
256-element flat layout disrupts.

The six-ply-plus-selected-two overlay matches the monolithic reference through
32 updates (maximum regret difference 6.9e-9). The first random-access policy
export also passes: analytical action indexing, lossless bounded-chunk page
IO, played action rows, both players' gadget bounds and reference ranges agree
with the resident six-ply export. Maximum action-probability error is 4.4e-6.
This gate uses a small game; full-scale export time/space remain unmeasured.

### 06:15 UTC — full six-ply capacity achieved; throughput is the next gate

Scaled stochastic 12-bit codes plus lossless GPU ANS compression completed
**two global updates of the actual 69-claim uniform-six tree**: 154,617,246
real edges, all 246 private hand types. Stored regrets used 116.52 GiB after
update one and 122.71 GiB after update two. PyTorch allocated 13.28 GiB;
13.72 GiB of GPU memory remained free after accounting for allocations outside
PyTorch. The upper-policy recovery trace was 0.80 MiB after two updates.

This clears the basic capacity test, **not the production-speed test**.
Update one took 266.4 seconds including template setup; update two took
209.6 seconds. An 8,192-update solve at that rate would be impractical. The
next work is an end-to-end load/solve/save profile, not a long training launch.

The transfer microbenchmark found a concrete inefficiency: copying a 768 MiB
GPU buffer into a newly allocated pageable CPU tensor achieved only 1.15 GB/s.
Reused pinned staging reached 28.27 GB/s, followed by an eight-thread CPU copy
at 32.7 GB/s. Reusing the previous compressed frame's capacity also avoids
repeated large allocations. These changes are included in the full probe, but
its remaining time shows why microbenchmark gains cannot be treated as whole
solver speedups.

Two successive growth stages now match a monolithic reference while retaining
compatible regrets and resetting averages (maximum regret difference 3.7e-9).
Growth-aware recovery and playable export are being added next. The engineering
dashboard is on local port **18114**; it distinguishes tests from training and
does not report unmeasured policy-strength results.

Fixed-point storage is an explicit approximation. An unchanged-state test
caught tiny scale drift from a fast division; the decoder now preserves each
block maximum exactly and passes 100 unchanged encode/decode cycles. The
corrected 12-bit path is undergoing an 8,192-update early-game comparison with
float32. No old policies or unrelated artifacts have been deleted.

### 06:55 UTC — recovery/export/selection pass; substantial normalization waste found

The corrected early-game fixed12 check finished 8,192 updates. Versus float32:
mean root TV **0.001196**, maximum individual action difference **0.05194**,
value difference **5.96e-8**, and frozen-game gap **3.002e-5 versus 2.250e-5**.
Near-indifferent actions can differ noticeably even when values remain close;
this is not a claim of bitwise policy equivalence. Float32 arithmetic remains
unchanged, with stochastic rounding only for stored regrets.

The following integration gates passed:

- Two growth stages, delayed average reconstruction, restart and one further
  global update agree with the resident reference (49 updates in total).
- Played action rows and both players' handoff bounds/reference ranges after
  growth agree with the resident export; maximum action difference 1.27e-5.
- Ordinary, P1-deviation and P2-deviation frontier scores from the partitioned
  average agree with the resident calculation; maximum score error 6.19e-13.
  Selection uses a global BR prefix, not separately normalized suffix BRs.

Detailed profiling uncovered a larger issue than PCIe bandwidth: normalization
padded every decision to the largest legal-action count. On the largest suffix,
each player's normalization took roughly **38 ms**, including the many nodes
with only CALL. Grouping by action count and sweeping hand tiles 32/64/128/256
reduces these to **0.91 ms and 7.36 ms** at tile 128. Maximum probability
differences in the kernel comparison were below 9e-8. Streamed and growth/replay
correctness tests passed after the change.

Two tempting changes did not yield useful gains: replacing exact constant
division in dequantization, and reusing nvCOMP decompression configurations.
The latter is still sensible bookkeeping, but was not the dominant cost.
The configuration API is documented by [NVIDIA](https://docs.nvidia.com/cuda/nvcomp/py_api.html).

Direct pinned storage reduced transfers but PyTorch's per-allocation rounding
wasted substantial memory. A separate guard stopped that finite probe before
OOM; no OOM kill occurred. Bounded shared pinned slabs now avoid that rounding
waste. Their first full update used 116.05 GiB of live state in 117.06 GiB of
slabs and took 179.5 seconds including compilation/allocation. Subsequent state
growth exposed fragmentation, so an in-place compactor and a restart from the
saved upper trace are being checked. The old experiment remains paused.

Partition-local topology is also being moved to checked 32-bit indices. The
global game is enormous, but each streamed hand-expanded array is explicitly
required to stay below 2^31 entries. This reduces cached topology memory without
changing global history addressing (which still supports more than 64 claims).

### 07:43 UTC — steady-state speed, high-side sweep and end-to-end recovery

The recovered full six-ply run completed update four in **43.56 seconds**,
with 120.80 GiB of live compressed state, 137.06 GiB of allocated pinned slabs,
13.59 GiB of PyTorch GPU allocations and 13.27 GiB GPU free. The first working
pageable version took 209.6 seconds/update. These are complete global updates,
not extrapolated microbenchmark rates. More iterations are still needed to
test capacity after the regret distribution changes and after selected growth.

Pinned allocations now return unused tails when compressed frames shrink.
In-place compaction handles fragmentation without allocating a second copy of
the full state. No historical artifacts were deleted.

**Transfer overlap:** double-buffered prefetch overlaps the next partition's
compressed host-to-GPU copies with current work. The first large test exposed a
cross-stream allocator dependency missing from the small test. A new GPU buffer
can reuse memory still occupied by queued work on its allocating stream; the
copy stream must wait for that work. After fixing this, large byte/decode checks
pass and prefetched versus synchronous training agrees exactly through 128
updates. Prefetch gives roughly 6–10% in representative complete-cycle tests.

The sweep went up to actual out-of-memory limits, in isolated worker processes:

| Second claim index | Batch sizes tested | Best feasible tested size | Seconds/prefix/update, prefetch |
|---|---|---:|---:|
| 8 | 1, 2, 3 | 2; 3 exceeded VRAM | 0.1572 |
| 24 | 4, 8, 12 | 8; 12 exceeded VRAM | 0.04247 |
| 40 | 16, 32, 40 | 40 | 0.006342 |

Increasing leaf-query chunks from 16,384 to 32,768 or 65,536 did not improve
the representative batch-eight test. Keep 16,384. A target of 1.2M public nodes
per streamed batch and maximum batch 64 is the next full-scale candidate;
the largest batches improve per-prefix time by about 5%, not an order of
magnitude. Recovery now reuses topology/graph workspaces across matching shapes.

**Growth scoring:** using the exact historical average at every growth stage
would repeatedly replay all preceding updates. The production proposal instead
uses the **current CFR strategy solely for the 50/25/25 growth heuristic**.
The played policy still uses the full linear own-reach average, restarted after
growth. Global unilateral BR prefixes are retained. This is an explicit change
to selection, not a claim that the current and average policies are identical.
The nonzero-deep-reach comparison against a resident grown tree passes.

The complete fixed12 path—prefetch, two growth stages, trace recovery and nine
further updates—agrees **bit-for-bit through 169 updates**. The small production
driver completed three growth stages and a 32-update final phase. It exposed a
PyTorch graph-pool lifetime issue after all old graphs were retired; each new
topology generation now gets a fresh pool handle. This failure occurred in the
smoke test, with its committed trace retained and successfully resumed.

**Storage remains a real constraint.** The largest early partition after four
updates needs about 743 MB as a lossless float32 policy/bounds page, or 309 MB
with float16 arrays. After 1,024 local updates at second-claim index 16, the
figures are still 264 MB and 105 MB. Byte shuffling makes only a small further
difference. Initial uniform averaging keeps many tiny probabilities positive;
we should not assume a sparse final export will solve disk usage.

A new compact policy format therefore retains the immutable upper-policy trace,
frozen matrices, growth decisions and small upper average. It reconstructs exact
averaged pages on demand, preserving the original batching/rounding layout, with
a bounded disk cache. It does not replace averages by the last iterate or a
distilled approximation. The tradeoff is substantial first-access latency for
an uncached partition; a full eager export remains available when storage
permits. Publication, handoff bounds, cache eviction and regeneration are being
checked before the full-six-plus-10M capacity run.

### 08:11 UTC — full uniform six reaches 33 seconds/update; first 5M growth

The larger 1.2M-node batches and single prefetch buffer completed the fourth
global update in **33.0067 seconds**. Live compressed regrets were 119.49 GiB,
pinned slab reservation 141.06 GiB, and GPU tensor allocations 17.65 GiB.
This is a measured whole-tree update, including transfer, compression and the
durable trace commit. It is about 6.35 times faster than the first working
209.6-second version. Early timings and compilation are not steady-state rates.

Single-buffer prefetch preserves exact update parity through 128 updates. In
the representative second-claim-8, batch-two test, complete-cycle median time
fell from 1.3749 to 1.0541 seconds. One buffer leaves more workspace headroom
than the earlier double-buffer experiment while retaining useful overlap.

The previous high-batch run encountered a transient GPU OOM during retry after
host-pool compaction. The retry was inside an exception handler, whose traceback
kept the failed compression call's GPU temporaries alive. Retrying after leaving
the handler fixes that lifetime issue. Recovery resumed the two committed
updates; no host OOM kill occurred and no completed update was lost.

The first full-scale selection pass took **203.44 seconds** and added exactly
**5,000,000 edges at 20,749 frontiers**. Its allocation was 2,499,999 ordinary
reach edges, 1,249,998 P1-deviation edges, 1,250,000 P2-deviation edges and three
leftover edges. This is a capacity test using only four selection updates, not
the intended production selection schedule or a playing-strength result.

The engineering dashboard is available at **localhost:18114**. Its labelled
timing, memory and opening-category charts passed browser checks, including
log-axis switching and zoom. A full-size materialization gate will test both
the largest batch and the batch containing the most selected frontiers.

Further prepared memory changes reuse the existing reach workspace during
read-only selection/export and skip action-policy construction when only a
best-response value is needed. They require the next correctness gate before
production. Training also gains clean update-boundary pauses and frozen policy
publications at 256/512/1024/2048/4096 final updates. Source and policy archives
will be verified by member hashes; policy transport copies only the frozen
trace prefix, excluding derived caches.

### 08:38 UTC — duplicate GPU state removed; early averages and portable recovery

An isolated grown-tree probe exposed a concrete VRAM bug: each compiled child
shape owned an identical CALL payoff tensor. The first 5M expansion produced
786 such shapes, duplicating about **12.3 GiB**. Shapes now share one tensor
per arena. With all those shapes compiled, allocated GPU memory fell from
**26.13 to 13.86 GiB**. Three representative full-size parent batches then
completed three updates each, retaining at least **7.12 GiB of free VRAM**.
The full run is resuming from its four committed updates and saved 5M growth.

The policy now accumulates its first four plies' reach-weighted averages online,
using **0.890 GiB of host memory**. This avoids replay for those common early
decisions. The test includes an exactly zero opponent counterfactual reach:
that permits skipping regret updates, but does **not** permit dropping the
player's own-reach average. Online sums matched replay with maximum error zero.
Fixed12, two growth stages, recovery and nine further updates also matched
through update 169, including these new sums.

Frozen publications contain the continuation bank, hand counts, upper average,
first-four-ply pages, growth decisions and the committed upper trace. The
archive check verifies every member hash and excludes uncommitted later trace
bytes. Deep pages remain reconstructible and their derived cache is bounded;
this saves storage at the cost of potentially substantial cold-access latency.
It is not a claim that the complete six-ply table fits on the current disk.

The current 5M growth has 2,903 child batches, many tiny. This is a possible
remaining throughput issue, especially with more growth stages. The complete
10M test and materialization test are still pending; the isolated VRAM probe
alone is not enough to declare the production path ready.

At the measured uniform-only 33 seconds/update, 8,192 final updates would already
take about **75 hours** before selected-growth overhead. This engineering task
has made the tree feasible; it has not made a full solve an overnight job.
No playing-strength conclusion has been measured for this new tree yet.

### 08:56 UTC — expanded-update CPU bottleneck and exact ranking optimization

The first complete 5M-expanded update committed successfully, but took
**521.90 seconds**, including recompilation. CPU utilization was roughly one
core while the GPU often waited. The pinned allocator was scanning all free
ranges for every small frame and sorting/coalescing entire free lists on every
release. It now indexes free space by both address and size.

A fragmented-pool workload with 16,000 allocations and 4,000 replacements
produced **identical allocation locations and final free lists**. The hot
replacement section improved 61.6x on the laptop and **47.9x on the VM**
(5.306 to 0.111 seconds). Relocation/compaction and the fixed12 growth/recovery
test passed afterwards. These are allocator measurements, not yet a measured
whole-solver improvement. The saved fifth update is being resumed with a full
CPU profile on update six.

Growth ranking now produces the exact stable ordering in chunks. Unlike a
fixed top-k approximation, it continues if the greedy budget still needs
lower-ranked affordable nodes. Tests cover complete order, ties, zero scores,
tiny budgets and early exits. Selecting the first 20,000 of 8M random candidates
took 0.36–0.41 seconds versus 3.20 seconds for the complete sort on the laptop.
The 50/25/25 allocation and tie order are unchanged.

The historical game loader silently reset PyTorch's CPU thread count to one;
the training driver now restores its explicit eight-thread setting after
loading. Each new run also freezes its own game tensors and continuation bank,
so resume does not depend on retaining the old research folder hierarchy.
Reloading this frozen game with the original loader disabled matched exactly.
Publications hard-link this immutable environment rather than duplicating it.

### 09:27 UTC — full 164.6M-edge capacity established; final adapters and batching

The two-stage stress solve completed all 16 global updates, ending with
**154,617,246 uniform edges + 9,999,998 selected edges**. The second growth
selected 23,804 additional frontiers. Steady full-size updates took about
**80–88 seconds** before the final child-storage improvements. Compressed
state was about **125.8 GiB**, with **141.19 GiB pinned slabs**. The container
reported no OOM and no OOM kill. This is engineering evidence, not strength.
The uniform-six trace used only **7.8 MiB** at 16 updates; its compact size is
achieved by reconstructing deep suffixes when required, not by retaining their
complete floating-point tables on disk.

Exporting the largest representative batch took 21.45 seconds / 157.8 MB;
exporting the most-expanded batch took 33.80 seconds / 541.4 MB. Peak GPU
allocation was 24.94 GiB. The complete-play gate then caught an adapter error:
`SOGPolicy` tried to re-wrap `PagedBlock` as an engine-backed solution. The
paged block now implements the existing `PolicyBlock` type contract directly.
The complete G50 handoff must pass before declaring the policy path ready.

The final optimization gate also tests:

- Direct 12-bit packing for small child frames: the **same quantized integers**
  as the ANS path, trading additional bounded host space for fewer compression
  and DLPack synchronization calls.
- Batching same-topology child solves across growth stages. Original stored
  groups, quantization blocks and replay identities remain unchanged; only
  independent GPU computations are combined. This matters because production
  uses 16 growth stages rather than the stress test's two.
- Caching identical child best-response vectors between the two read-only
  growth-selection passes, retaining parent CUDA graphs when overlay capacity
  permits, and bounded derivative trace columns.
- An exclusive writer lock, to prevent two resumption commands from modifying
  one run. Its cross-process Windows test passed after fixing locked-byte
  inspection; Linux validation is queued too.

The full-size materialization failure is retained in `final_gate_checks.json`.
Follow-up gates are in `storage_gate_checks.json`. No historical policy or
experiment data has been deleted during this work.

### 09:54 UTC — final storage gates pass; recovery is being tightened

The Linux writer lock, bounded trace columns, child batching, raw12 packing,
fixed12 recovery through update 169, cached selection and real G50 handoff
all passed. Combined child computation matched the original per-group path:
maximum regret error **1.46e-11** for float32 and **9.09e-13** for fixed12,
including four growth stages and replayed averages. The raw-storage/recovery
comparison itself had maximum error **zero**.

Raw12 round-trip microbenchmarks were 0.223/0.222/0.287 ms for 16K/262K/1M
values, versus 0.653/0.728/0.750 ms with ANS. This consumes more host memory,
so it is restricted to small child frames with an explicit space margin.
Sixteen simulated growth stages created 25,307 original child groups versus
5,737 for two stages. Combining their GPU computations prevents a matching
increase in graph launches; preserving original quantization groups still has
some storage overhead. The most fragmented representative parent took 1.58s
with sixteen stages versus 0.695s with two, before deferring redundant copy
fences. These are local throughput probes, not complete global-update times.

A full-support storage horizon probe at last claims 8/24/40 found no state-size
explosion through 512 updates. Last-8 compressed size was 553.1 MB at 16 and
555.6 MB at 512; last-24 decreased 148.3 to 145.9 MB; last-40 decreased 22.0 to
20.8 MB. These probes reduce one concrete capacity concern, without proving
all future global states will fit. The full-run memory guard remains active.

The complete restart test exposed avoidable work in recovery: repeatedly
compressing/transferring small child states even when one parent's collection
fits on the GPU, and rebuilding child graph templates for each parent.
Recovery now shares child graph templates and conditionally keeps one parent's
quantized state/averages resident. The same storage quantizer is still applied
after each half-pass. It reserves 6 GiB for other workspaces, caps this resident
cache at 3 GiB, and falls back to streamed children for concentrated expansions.
Small matched replay and 169-update restart tests passed. The old slow recovery
was interrupted at its saved 16-update boundary; no CFR progress was lost.
The actual 10M-expanded restart/continuation gate remains in progress.

Production is queued **behind successful gates**, using an immutable verified
source snapshot. Planned schedule: 16 growth stages × 16 selection updates,
then 8,192 final updates, with exact played-average publications at 256, 512,
1,024, 2,048, 4,096 and the final target. This is a multi-day solve, with early
publications for review; it is not represented as an overnight completion.

### 10:12 UTC — full restart exposed a workspace duplication; backup verified

The optimized restart failed while exporting reconstructed partition 83, after
83 earlier partitions had completed. This was a **GPU allocation failure** in
nvCOMP, not container RAM exhaustion, a lost checkpoint, or failed training
arithmetic. All 16 committed full-size updates remained intact. The production
launcher detected the failed gate and correctly did not start training.

Recovery had both its own large parent quantization buffers and the destination
store's equivalent buffers live, while still retaining finished child state.
It now shares the destination quantizers, exports/releases finished child state
first, and releases cached unused allocation space before large compression.
This preserves the same quantized integers and deterministic counter identities.
A focused full-size test is checking the failing partition, the largest parent,
the most-expanded parent, and then the failing partition again before repeating
the complete restart. This failure is retained in the logs; the revised gate is
still pending at the time of this entry.

The portable 16-update playable smoke bundle is now on the laptop:
`artifacts/pbs_uniform_six_20261129/full_size_playable_smoke.tar.zst`.
Its **206,472,361 compressed bytes**, complete archive SHA-256 and all **172
member hashes** passed independent laptop verification with bounded memory.
The bundle includes its frozen game, complete committed trace, growth decisions,
and early played-average pages. Deep pages are reconstructible; derived caches
are intentionally excluded. Receipt: `full_size_playable_smoke.tar.verified.json`.

### 10:33 UTC — complete full-size recovery succeeded

All **165 partitions** reconstructed successfully, including the former failure
and the largest parent. Recovered state occupied **125.155 GiB**. Recovery took
about **18 minutes at this 16-update checkpoint**, including graph construction
and compression; it is a practical cost, not an instantaneous checkpoint load.
The next four global updates and both-seat complete-policy checks are in progress.

On the focused capacity probe, the failing/largest/most-expanded/following
partitions peaked at **17.20 / 18.30 / 18.95 / 17.21 GiB** of PyTorch allocation.
Small matched recovery through169updates remained exact after sharing buffers.
The direct probe initially tried to adopt the same partition twice into a store
that intentionally forbids duplicate identities; that was corrected in the test
harness by choosing the following partition. It was not a solver failure.

The operational resume helper is `scripts/control_pbs_six.py`. It verifies the
frozen source and reuses the saved launch recipe. It checks for a live writer;
the solver independently holds an exclusive file lock. Resume still requires
reconstruction of the streamed state. A large, fast state checkpoint would need
substantially more disk than the current roughly16GiB free; no such capacity is
being assumed or silently obtained.

### 10:44 UTC — full continuation passed; bounded graph-shape gate added

The full-size run successfully continued through **20 global updates**. Update17
included recompilation and took260.94s; update18 took90.19s; the last two took
about59.8s and63.19s. Stored state ended at **128.30GiB**, with **141.25GiB**
reserved pinned slabs and18.40GiB of allocated GPU tensors. This improves the
previous roughly80s steady full-expanded time, while preserving original group
quantization and averaging semantics. It is still a multi-day target for8192
updates; the16-growth-stage production topology may have additional overhead.

Reviewing the long-run cache exposed a separate scaling risk: combined child
batches change size as counterfactual support changes. Caching every exact size
can eventually create thousands of CUDA graph templates. Child computation now
pads to a small set of capacities with **zero reach on unused rows**, retaining
the original saved quantization groups. A512-shape LRU bound also applies to
unbucketed selection/replay templates. Padding adds no game actions, hands or
probability mass. Tests deliberately exercise graph eviction, compare against
the unbatched solver, and replay actual246-hand saved partitions against the
unbucketed computation. A matched16-growth-stage throughput comparison is queued
before production. This final gate is in `shape_gate_checks.json`.

### 10:57 UTC — production running; final precision and throughput receipts

All launch gates passed. On the two actual 246-hand partitions, padding changed
the played root average by mean TV **4.47e-5 / 4.26e-8**, maximum TV
**8.92e-4 / 2.67e-5**, and maximum conditional utility error
**1.46e-4 / 6.91e-6**. Thus it is not bitwise identical; the differences are
small under the user's permitted numerical tolerance. The test checks
conditional values and averaged probabilities, rather than relying only on
small unnormalized counterfactual errors.

The matched 16-stage representative batch took **1.252s bucketed versus
1.301s unbucketed**. Its main benefit is bounded graph diversity over long runs;
the measured local speed improvement is modest. Earlier defer/batch work also
reduced this workload from about 1.58s. Original frame identities and quantizers
remain intact; unused padded rows carry zero reach.

The 20-update complete-policy check materialized the largest and most-expanded
pages in **18.07s / 39.00s**, using **172.8MB / 564.2MB** on disk. Actual G50
handoffs succeeded for both P1 and P2 in **15.29s / 13.91s**, including their
1,024-update later solves and 64K additional edges. This checks playability,
not strategic strength.

Production launched at **10:51:01 UTC**, PID **48691**, and has committed four
full updates. Its first update took **169.25s** including compilation; update4
took **33.93s**. Selected growth begins after the first 16 updates. Current stored
state is 119.49 GiB and disk free 14.63 GiB. These are initial uniform-tree timings;
full expanded timing is reported separately above.

Runtime: `artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_10m_v1/`.
Run: `artifacts/pbs_uniform_six_20261129/production_uniform6_10m_v1/`.
The immutable runtime archive was copied to the laptop and SHA-256 verified:
`060b461cf29889d8d12f6fc7efa6685751e476be697779e92bd6924293d050c5`.
Live monitor: [localhost:18114](http://localhost:18114), with labelled axes,
interactive zoom, log-x toggle, stored/pinned/GPU memory, and opening categories.
Final browser checks found zero script errors. Earlier failed prototypes remain
available in the collapsed validation history.

No new rental was obtained and no historical artifact was removed. The next
scientific question is whether the larger opening improves playing strength;
this engineering study does not yet answer it.
