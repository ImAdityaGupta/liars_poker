# Uniform six plus selected extensions: second pipeline optimization

## Outcome — deployed 29 November, 19:14 UTC

| Matched 6.875M-extra tree, fresh-state benchmark | Warm seconds/update |
|---|---:|
| Starting implementation | 43.81 |
| Global scheduling with original arithmetic batches | 30.41 |
| Merged child batches with reproducible kernels — deployed | **26.39** |
| Also decompress the next parent concurrently — rejected | 26.44 |

The deployed path reduces matched update time by **40%**, giving **1.66×**
throughput. A separate **full 10M-extra stress tree** passed six updates at
**34.65s** warmed median, with 123.2GiB peak stored host state and about19.7GiB
GPU tensors. Different extension distributions have different costs; the34.65s
capacity result is not a direct timing comparison with the6.875M tree.
**Neither the20s nor15s target has been reached.**

The new frozen runtime is `production_uniform6_10m_speed_v3`, PID70658 on the
existing research5090. It resumed from the preserved182updates /11growth
stages. At19:16UTC it was reconstructing saved partitions, before new updates;
this replay is real GPU work and historically takes roughly50–60minutes.
The live trained-state speed still needs to be observed after recovery.
The8192final-update schedule,10M growth target and continuation game remain.

The full merged-versus-grouped fixed-kernel comparison had **zero differences**
in six strategy traces, all upper state arrays and165early-average policy pages.
Mixed old/new-kernel recovery also passed. Old numerical kernels are retained
per historical update; future child contractions use a fixed kernel so live
merged batches and smaller replay batches reproduce each other. This is a
change in floating-point reduction implementation, not in CFR or stored precision.

[Machine-readable decision and timings](../../data/pbs_uniform_six_pipeline_20261129.json).
The3,184,752-byte source runtime archive and verification receipts are on the
laptop under `artifacts/pbs_uniform_six_20261129/pipeline_results/`; SHA256
`a8f6e5f85b47bdcc6afeb0c63a228567121380284cfff332598d932fb793b82b` was verified.
No historical artifacts were deleted. VM free disk at deployment: about9GiB.

## Aim and invariants

Target below 20 seconds per complete alternating CFR+ update on the current
5090, with 15 seconds a stretch target. These are engineering targets, not
measured rates. Production most recently took about 39 seconds with 6.875M
extra edges. Its committed trace and frozen runtime are preserved while GPU
probes run. No historical artifacts will be removed.

Keep the same game, hand support, alternating update order, storage precision,
growth decisions and reach-weighted averaging. Benchmarks must include full
load/solve/save cycles; isolated kernel speedups are only a screening tool.

## First investigations

1. Replace the duplicated dense parent forward pass with direct reaches along
   each selected four-action path. Multiply in the original order and test
   exact agreement, including zero reaches, multiple prefix batches and growth.
2. Measure expanded-child storage overhead and consolidate transfers/encoding
   without changing each original group's quantization identity.
3. Inspect parent load/solve/save costs for further fusion and wasted memory
   traffic. Recheck whole-tree behavior before deployment.

Correctness gates include multi-stage growth, stored regret comparisons,
restart/replay and averaged-policy agreement. Production will resume only with
validated improvements, from its existing committed progress.

## Results and decisions

### Initial measurements, 16:50 UTC

- Direct selected-path reaches passed three growth stages and 36 CFR updates
  with **zero reach, regret or early-average differences**. The busiest sampled
  expanded partition nevertheless stayed at 0.69 seconds: CPU dispatch and
  small state transfers dominated there.
- Coalesced child pages preserve each group's original scale blocks and
  stochastic-rounding indices. They passed the same comparison, including
  forced host-pool compaction. In the sampled partition, transfer calls fell
  from about 16,400 to 1,470 over the profiling window, and normal cycle time
  improved from **0.689 to 0.621 seconds**. The large call-count reduction is
  not a claim of a correspondingly large end-to-end speedup.
- A composite child CUDA graph is now being tested to remove dispatch between
  those batched operations. Its first small check caught an omitted first
  topology activation: the Python cache hint was not valid across graph replay.
  Capturing that activation and invalidating the hint after replay fixed the
  issue. The repeated test passed with **zero differences** through growth and
  compaction. This experimental failure did not touch production state.
- GPU-resident first-four policy averages match replay exactly, including a
  forced zero-counterfactual-reach update. The complete uniform-six trial's
  fourth update took **24.41 seconds** versus about 25 seconds previously;
  the benefit is modest, and costs roughly 0.9 GiB additional VRAM.
- Further candidates are two encode/transfer buffers and fused fixed12
  quantization plus byte packing. These preserve the represented values;
  deployment still requires full-tree timing and restart checks.

Production is paused at a committed update. Its original frozen runtime and
trace remain intact. All new throughput trials have separate names.

### Full-size gates, 17:10 UTC

Production stopped cleanly at **committed update182**, with11growth stages and
6,874,999extra edges. This trace is read-only throughout the speed work.

The new combined path passed restart at160updates and subsequent updates161
and169 with **zero stored-regret and policy-average differences**. Fused
quantization/packing also passed exact decoded-state comparisons across raw
and entropy-compressed storage, changing shapes and reused buffers.

`pipeline_grown_reference_v1` rebuilt the existing extension topology but
started fresh regrets, then timed six complete global updates. Its warmed
median was **43.81s/update**. This is a throughput probe, not a trained policy;
the first update's compilation/allocation and later host compaction are reported
separately. Do not equate its timing with production's different regret state.

The combined candidate uses direct selected reaches, child pages, resident
early averages and fused quantization/packing. Its first warmed update was
**37.54s**; a final comparison of all saved upper traces and165early policy
pages is pending. The target below20s has **not** been achieved.

Composite child graphs were rejected by the local screen: **0.716s** versus
**0.621s** with pages and ordinary child graphs. Fewer launches did not mean
faster execution. The next screen fuses decode with regret normalization and
tests overlapping parent writes using one/two output buffers. Complete-tree
phase timing will distinguish transfer/compression from actual CFR work.

### Remaining bottleneck and next engineering step, 17:30 UTC

The combined37.54s candidate matched all six saved upper traces, all upper
state arrays and all165early policy pages **exactly**. The overlapping-write
plus fused-normalization candidate reached39.25s without resident averages;
an in-process sweep is separating those effects. Its full-update phase times
were9.32s parent load/normalization,15.38s children,11.07s parent CFR and1.97s
parent save. CUDA intervals include dispatch gaps; CPU times overlap them and
must not be added to these numbers.

The **6.875M selected extra edges cost15s**, despite only adding4.5% to the
154.6M uniform edge count. Each parent currently handles its children locally,
creating many small, same-topology batches. The higher-impact next prototype
will batch children across parents within each global player half-pass.

Correct ordering is possible: child solves depend on the parent's **pre-half
policy** and trunk reaches; parents are otherwise independent. Cache each
selected path's four action probabilities, not their pre-multiplied products,
so multiplying a new trunk prefix retains the original floating-point order.
Refresh those cached probabilities from the **quantized** real-action regrets
at save time, using the same normalization reductions. Unquantized post-update
probabilities would subtly change the game being solved and are insufficient.

At a half-pass: derive all child incoming reaches from the cache and current
trunk; batch original child groups by last claim across parents; retain each
original quantization group and counter; save their values; then stream parent
updates with those precomputed child values. Parent updates refresh the cached
path probabilities for the next half-pass. Growth rebuilds the cache once from
current stored state. Replay/publication retain their reference path initially.

Gates: multi-growth exact stored-regret/average comparisons, zero-CF cases,
restart parity, a full grown-tree trace/page comparison, then10M-extra capacity
and deployment. This is still an engineering hypothesis, not a claimed speedup.

### Global child batching: speed gain and numerical gate, 18:10 UTC

Combining child matrix rows across parents reduced their measured time from
15.38s to **2.65s**. Full warmed updates reached **25.83s**, compared with the
43.81s matched reference. However, this version is **not approved for production**.
The changed cuBLAS batch shapes change floating-point reduction details. Initially
tiny differences were amplified by near-indifferent regret normalization and
fixed12 rounding: after six updates the largest trunk action difference was
0.000435, and the largest local early-page probability difference was0.01658.
Value-sum differences were below4e-10, but value agreement alone is insufficient
for a solver whose compact policy representation depends on reproducible replay.

A246-hand multi-growth test also exposed a CUDA-graph lifetime problem when
introducing larger merged child shapes. Eager execution passed; private graph
pools plus a fixed tensor contraction kernel passed with zero differences.
That alternative would need an explicit numerical-kernel epoch in the durable
trace to reproduce already-completed old updates. It has not been deployed.

The simpler revised candidate keeps each original arithmetic batch and its
support-dependent shape, while moving child work ahead of the parent sweep.
It uses one global support readback and one completion fence, plus the cached
quantized path probabilities. This preserves the historical contraction order.
It passed all36updates / three growth stages / forced host compaction at246hands
with **zero differences**. Its first warmed full update was **30.41s**; full
trace/page comparison and the overlapping-write sweep are in progress.

The next storage prototype combines the two arrays updated by each parent
half-pass into one lossless compressed payload. Fixed12 groups, scales, salts
and counter-based rounding stay separate and unchanged. This aims to remove
one compression completion fence per parent/player and reduce transfer calls.
Conversion, old-frame compatibility, prefetch and compaction checks precede
any full-size timing or adoption. No production progress has been replaced.

### Reproducible merged arithmetic and paired storage, 18:25 UTC

The conservative transport candidate completed its full comparison: all six
upper traces, all upper state arrays and all165early policy pages were **exactly
identical** to the original reference. Warmed time was about30.4s. Overlapping
writes and fused normalization did not produce a decisive further gain.

For the more aggressive candidate, child CALL and continuation contractions now
have an explicitly fixed reduction kernel. The same kernel is used by merged
live batches and the smaller batches needed for replay. Its numerical identity
is recorded per committed update; older records continue to use the old kernel.
This changes floating-point reduction details, not the game, regret update rule,
averaging, hand support or fixed12 storage precision. We must preserve this
history rather than pretending a different kernel reproduces old arithmetic.

With246hands, a test trained160updates with the old arithmetic, continued through
updates161and169 using the new arithmetic, and reconstructed the mixed history.
All compared stored regrets matched exactly. The separate paired-storage test
also matched exactly through eight conversion, async-write, prefetch and forced
compaction cycles. Full-scale speed and numerical gates are still running.

A one-time compilation inefficiency was also removed: a matrix batch stride
was unnecessarily a compile-time constant, creating a new kernel for many row
counts. Making that integer stride a runtime argument keeps the same arithmetic
and allows reuse of the kernel. The first full probe using the over-specialized
version was stopped during initialization; it contained no production work.

### Full-scale follow-up, 18:42 UTC

The paired compressed-parent payload was slower (about39s/update, with nearly
10s in saving parent state), so it is not a deployment choice. Its exactness
tests remain useful, but combining compression inputs did not improve throughput.
The merged child prototype also had too many cached private graph shapes. It
now uses one fixed padded capacity per last claim; fixed row-independent
contractions make that padding numerically reproducible. The revised246-hand
three-growth test and mixed old/new-kernel recovery, including early averages,
both passed with zero stored-state differences.

A separate exact transport prototype now decompresses the next parent's
fixed12 bytes on the prefetch stream. The current parent can continue computing
while that work runs; it changes neither quantization nor arithmetic. This
requires an additional bounded GPU buffer and must pass full-scale memory,
trace and policy-page checks before adoption. The intent is to overlap part
of the remaining parent-load cost with parent CFR, not merely tune small child
batches. Production remains preserved at182 while these bounded gates run.

The fixed-capacity merged candidate reached **26.39s** (26.19/26.41/26.39s
for its last three updates). Its measured phase costs were3.14s global children,
5.40s parent load/normalization,10.49s parent CFR,6.61s parent save, plus small
bookkeeping. The full comparison uses a separately executed grouped reference
with the same fixed contraction kernel. A first reference run revealed that
replay/grouped execution also needs fixed padded capacities to avoid excessive
private-graph churn; that incomplete non-production probe was stopped. The
same correction passed mixed-history recovery again before the new reference
was launched. Overlapped-decompression storage also passed128updates exactly.

At18:57UTC, the complete grouped fixed-kernel reference comparison **passed
with zero differences**: six recorded upper strategies, every upper state
array, and all165early-average policy pages. This certifies the26.39s merged
candidate against the same arithmetic without global batching. The grouped
fixed-kernel reference itself takes50.72s because it pads many small groups;
that number is a correctness reference, not the pre-optimization speed baseline.
The fair starting implementation for timing was43.81s on the same topology.

All authoritative production state is still at182. The old182updates will be
replayed with their original arithmetic. Future child updates use the recorded
fixed contraction kernel, so later materialization/recovery uses the matching
kernel rather than relying on accidental cuBLAS shape equivalence.

### Overlap result, 19:03 UTC

Prefetch-stream decompression did **not** improve total time:26.44s versus26.39s,
while using about1.08GiB more GPU tensors. The phase attribution explains why:
parent load/normalize fell5.40→4.72s, but parent solve rose10.49→11.20s. The
concurrent decompressor competes for GPU resources; moving work between phases
did not remove its cost. Keep it disabled in production. This is an important
limit on the overlap hypothesis, not evidence that the stored values changed.

At this point the validated reduction is43.81→26.39s, about40% less elapsed
time per update, or1.66times the throughput on the matched6.875M-extra topology.
The sub20s and15s targets have **not** been reached. The remaining budget is
dominated by parent solve plus state load/save; batching the small child work
further cannot supply the missing6–11seconds by itself.
# Dashboard repair and hardware comparison — 29 November, approximately 19:45 UTC

The monitor's API was healthy, but the browser renderer assumed every timing
probe had `identity.precision`. The new pipeline timing files omit `identity`,
so rendering the table threw before the charts updated. The HTML now tolerates
missing metadata and accepts both `gpu_allocated_gib` and `gpu_gib`. Deployed
only the HTML; production was neither paused nor restarted. A render check
against the live API passed all 74 timing rows and three charts, as did mixed
legacy/new and empty-startup fixtures. Checker: `scripts/check_pbs_six_dashboard.cjs`.
Production PID70658 remained alive; recovery had reached partition38 when checked.

Read-only Vast comparison, 150 GB storage, one GPU, advertised host RAM at least
170 GB and at least16 effective CPU cores. These offers have not been tested;
actual container RAM allowance and link speed still need verification before
any eventual move. No instance was rented, stopped or destroyed.

| Hardware | Hourly total, USD | Price / current | Required speedup to lower cost/update |
|---|---:|---:|---:|
| Current5090, PCIe4 |0.6444|1.00|Reference|
| Offered5090, PCIe5 |0.8417|1.31|Greater than1.31x|
| RTX PRO6000 WS,96 GB, PCIe5 |1.1750|1.82|Greater than1.82x|
| H200 NVL,141 GB, PCIe5 |2.7490|4.27|Greater than4.27x|

Matched grown-tree phases at26.39s: global children3.14s, parent load/normalize
5.40s, parent CFR10.49s, parent save6.61s. Load/save include compression and
normalization, not just PCIe traffic: a twice-faster bus cannot halve all this
time. A PCIe5 5090 is the most direct hardware hypothesis; a96 GB card needs a
GPU-resident compressed-page cache to exploit its capacity. The existing host
state is118–123 GiB plus GPU workspace, so96 GB cannot hold it all, and even
141 GB is tight. H200's higher memory bandwidth may help, but its current price
requires a substantial measured gain. GPU specifications alone do not establish
end-to-end iteration speed. Full10M fresh-state timing remains34.65s;26.39s is
the smaller6.875M-extra matched benchmark, not a new live production measurement.

Price snapshot: `artifacts/pbs_uniform_six_20261129/pipeline_results/gpu_offers_readonly.json`.
Read-only query helper: `scripts/inspect_uniform_six_gpu_offers.py`.
