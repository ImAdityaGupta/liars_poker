# Direct restart checkpoints and a replacement PRO 6000

## Objective and scope

Replace full-history replay as the normal recovery path for the uniform-six
plus10M-edge CFR+ run. Preserve the exact compressed solver state, keep the
training-time cost small, and demonstrate restart correctness and actual I/O
cost before launching a fresh long run. The user explicitly requires a
discussion before starting fresh on the second5090; that launch is not made.

The original5090 continues its existing recovery. Its immutable runtime is
unchanged by the implementation below.

## Rental actions

- Faulty PRO6000 instance63232169 destroyed with explicit user permission;
  benchmark logs and results were already local.
- The cheapest replacement listing resolved to the same physical host. Its
  new instance63243802 was stopped before running a benchmark. Its empty disk
  remains; no permission to destroy this additional instance was assumed.
- Distinct-host replacement63244164:14.136.19.62:20140, PRO6000 WS95GiB,
 600W limit, about235GiB container RAM,350GB disk, $1.5963/hour. The initial
  listing's RAM estimate was lower than the measured container limit.
- Under CUDA work it reaches about13,365MHz memory clock; the previous
  rental remained405MHz under sustained load. Cold kernel compilation and
  allocation are reported separately from warmed updates.
- H10063234042 completed matched full-update medians17.764s (grown) and
 18.998s (full10M). Its local collection coordinator lost its SSH connection;
  results were manually archived, downloaded and verified, and the instance is stopped.
  Archive SHA256:e42a3e2d841f4b95df902569031f5bca4b9ff3deffed9791f8b6be9b7abafa34.
  The resident-state extension did not run in that installed harness; do not
  claim a larger-VRAM optimisation result from those timings.

## Proposed restart policy

**User decision, after the full-size restart test:** save approximately hourly.
After a crash, resume directly from the latest completed full-state checkpoint,
accepting the loss of subsequent work rather than replaying that tail. Restore
the checkpoint's matching trace prefix, averages, iteration and growth topology
together, so later trace records cannot be combined with earlier solver state.
Keep the prior completed image while writing the new one. This is the approved
policy for the next production deployment; the current frozen runtime is not
changed, and a new run on the second5090 still awaits discussion. The existing
experimental resume implementation replays its bounded tail and needs an
explicit rollback path before deploying this decision.

1. Keep the compact upper-policy trace: it is required for policy construction
   and is a useful recovery journal.
2. Periodically save the **already compressed** parent and child regret frames,
   scales, upper regrets/policies/averages, early averages, iteration counters,
   selected-edge topology, and selected-path probability cache.
3. Save in a background CPU thread. Before a frame can be overwritten or
   relocated, its old bytes must have reached the checkpoint file. This avoids
   copying125GiB of state into a second RAM allocation. Coalesced child-page
   writes and slab compaction participate in the same protection.
4. Hash each tensor, fsync the payload and metadata, then atomically publish a
   small manifest pointer. An unfinished image never replaces a complete one.
5. Keep two image slots. Before beginning the next image, reclaim the older
   backup while retaining the current complete image. Only files created in
   the designated checkpoint directory are subject to this retention rule.
6. On restart, load the complete compressed state directly. Replay only a
   bounded number of subsequent **normal global updates**, rather than all
   historical updates for every partition. Check the reconstructed upper state
   against the saved trace checkpoint before continuing.

An initial candidate interval is16 updates, with a hard32-update recovery-tail
limit. This is **not yet a measured final choice**. If the background writer
cannot keep pace or introduces excessive stalls, consider staggered partition
images: spread disk writes over a small fixed update window and replay only
that window per partition. A mere promise of asynchronous I/O is not evidence
of low overhead; each full update mutates nearly all state.

The existing second5090 has only50GB disk. Roughly250GiB is needed for two
125GiB images alone, plus traces, policies and headroom. A350-400GB allocation
is the provisional production requirement, subject to measured payload sizes.

## Required checks

- Exact parent/child/upper/early state after save/load and continued updates.
- Multiple growth stages, fixed12 quantisation and global/coalesced children.
- Concurrent checkpoint writes while training updates and relocates pages.
- Slab compaction waits for outstanding checkpoint reads.
- Injected incomplete writes leave the previous complete generation usable.
- Corrupted/truncated payloads are rejected.
- Direct load plus a short committed trace tail reproduces uninterrupted work.
- Full-size image write, fsync, memory use and fresh-process restore timing.
- Paired update timing before/during checkpointing, including disk write stalls.
- Checkpoint failure and low disk cannot silently disable restart protection.

Implementation: `pbs_direct_checkpoint.py`, `pbs_checkpoint_resume.py`, opt-in
`--checkpoint-every` / `--checkpoint-max-tail` in the production runner.
These are experimental until the gates below pass. Neither production VM nor
the retained second5090 has been switched to this code.

## Results

### Numerical and failure checks

- Small GPU gate passed with exact decoded parent/child regrets and exact
  upper/early averages after restoring and continuing. Includes two growth
  stages, concurrent writes, page relocation, compaction, an injected write
  failure, corrupted-payload detection, and direct load plus four trace updates.
- Comparing recompressed nvCOMP bytes initially detected a few different
  header/padding bytes. The correct comparison is the decoded regret state;
  that comparison passed exactly. This was not evidence of strategy drift.
- A separate CPU test actually kills a writer process midway through its
  payload. The previous manifest and payload stay unchanged. Both first-image
  orphan cleanup and recovery with an older complete image pass. It also
  verifies two-generation retention.
- Code review identified an additional boundary: growth immediately after a
  saved image must invalidate the saved child-path cache. Fixed; the extended
  GPU gate passed, including growth after the saved image and rejection of an
  incompatible arithmetic configuration.
- Restart now checks arithmetic/layout flags and the journal prefix before
  loading the large image. Both reads and writes evict consumed file-cache
  chunks so pinned solver RAM does not compete with an unbounded disk cache.

### Replacement hardware, 01:30 UTC

The distinct PRO6000 completes the full uniform-six +9,999,998-edge benchmark.
Its last three updates are21.350,21.360,21.354s: **21.354s median**. First
update/setup556.3s, then50.99s and39.75s while storage/pages settle. These startup
updates are excluded from the steady timing. Peak compressed state123.15GiB;
pinned reservation141GiB. This is a real result from healthy13365MHz memory,
PCIe5 x16,600W-cap hardware (EPYC9654 host).

| Full10M topology | Warm seconds/update | Approx $/1,000 updates at tested rental price |
|---|---:|---:|
| Original5090 |34.648|6.20|
| Second5090 |24.575|6.56|
| Replacement PRO6000, host state |21.354|9.47|
| H100, host state |18.998|9.22|

Prices include the tested allocations, whose disk sizes differ; this is not
a quote for a future400GB production rental.

Cross-hardware caveat: H100 versus5090 is not bit-exact. After six updates,
maximum upper action-probability difference is0.00191, while regret/value
differences are below1.1e-8. The stricter2e-6/2e-5 comparison therefore fails.
This is consistent with small arithmetic differences being magnified near
regret ties, but is not a proof of equal playing strength. It also means an
H100 should not be assumed to reproduce a5090's saved replay numerically.
The checkpoint continuation test is on the same hardware and runtime.

### Full-size save and larger-VRAM experiment

The first direct image stores **122.42 GiB** of compressed regret state,
plus the smaller solver metadata/state. Writing it took **194.48 seconds**.
Three uninterrupted control updates took 21.289, 21.265 and 21.242 seconds;
the save plus three concurrent updates took 236.81 seconds. Thus its measured
additional wall time was **173.02 seconds**, rather than zero merely because
the writer runs in a background thread. The next update waits where it would
overwrite bytes the writer has not yet saved.

The user selected hourly saves. This is a reasonable practical cadence:
173 seconds per hour of useful training is approximately **4.8% overhead**.
It supersedes the provisional 16-update cadence as the preferred direction;
the production schedule has not been changed yet. On failure, the selected
behaviour is direct restoration of the last complete image, accepting roughly
an hour of lost work at worst (slightly more if a save was in progress). Tail
replay remains available in the experimental implementation but will not be
the default recovery behaviour for the next production run.

**194 seconds is a write measurement, not a restart measurement.** A fresh
process has now loaded the full image and continued three updates, checked
against the uninterrupted result. Results at 01:48 UTC:

| Fresh-process restart component | Measured seconds |
|---|---:|
| Construct solver and load/verify image | 174.79 |
| First resumed update, including lazy setup and profiling | 53.82 |
| Second resumed update | 21.16 |
| Third resumed update | 21.21 |
| Total including comparison | 272.82 |

Thus the first resumed update completes about **229 seconds (3.8 minutes)**
after benchmark start. Three updates and the saved-result comparison complete
in **4.55 minutes**. The upper-state maximum difference is **zero**, and early
averages pass the numerical comparison. This is a new Python process on the
same rental with existing compiled-kernel caches, not a full VM provisioning
or cross-hardware migration measurement. The source checkpoint is at update9;
the test reconstructs update12 and compares with uninterrupted update12.

This supports the user's practical hourly-save approach. It does not change
the original5090's ongoing old-format recovery; that process has no full-state
image to load and has deliberately been left untouched.

A separate probe attributes material cost to SHA-256 (1.70 GiB/s on this host)
and durable disk flushing. XXH3-128 measured 39.4 GiB/s, but changing integrity
checks needs its own format/compatibility decision. A durable 4 GiB read/write
copy took 3.53 seconds. No checksum change has been deployed.

Using the larger GPU's memory, 48 GiB of compressed parent state was moved
onto the GPU. Five full updates took 20.567, 20.571, 20.576, 20.549 and 20.417
seconds; moving it back produced 21.283, 21.343 and 21.338 seconds. This is a
real but modest **3.6% speedup**, following an exact small-case parity check.
It does not make this PRO 6000 cheaper per update than the tested 5090s.

### Collection and remaining scope

The temporary PRO benchmark is finished. Its 7,259,233-byte results archive
is downloaded, SHA-256 verified and extracted on the laptop; no giant state
image was downloaded. Archive hash:
`3d0fc30aa73310dd8f256df2d172303418b4319729ec0b6250968072bec2a826`.
The instance is verified stopped, retaining its disk. The second5090
has not been started for production; that step remains for discussion.

One short checksum probe found four-thread BLAKE3 at20.28GiB/s versus SHA-256
at1.69GiB/s; single-thread BLAKE3 was4.96GiB/s. BLAKE3 could reduce checkpoint
overhead while retaining a cryptographic integrity check, but changing the
checkpoint format is optional follow-up rather than a prerequisite for hourly
saves. Those are checksum microbenchmarks, not measured full-image speedups.

The PRO-versus5090 six-update trace comparison also fails strict bit-level-like
policy tolerances: maximum upper policy difference0.00183, regret difference
7.43e-9, value difference4.59e-9. As with H100, tiny arithmetic changes can alter
policy near zero regret. This does not invalidate the same-machine full restart
check, which passed with zero upper-state difference; it prevents claiming
cross-hardware replay parity without qualification.

### H100 tuning discussion and PRO retirement

The user explicitly retired the tested replacement PRO6000,63244164. It is
destroyed and verified absent; the local results archive remains. H100 and
second5090 remain stopped while the next step is discussed.

The H100 full-update profile gives approximately8.57s main parent solve,
2.79s parent load/normalisation,3.93s parent save, and3.49s global selected
children, versus19.00s whole-update wall time. These CUDA-event regions can
include waits; CPU wrapper times must not be added to them as separate work.

Promising bounded follow-up, not launched yet:

1. Tune H100 batch/partition and contraction-kernel shapes; the current
   fixed child contraction uses32x64x32 tiles,4warps,2stages.
2. Use spare VRAM for exact packed state that avoids repeated lossless
   compression/decompression, retaining the existing fixed12 rounding.
   Merely caching compressed bytes gave only3.6% on the PRO, so that alone is
   not a basis for predicting a large H100 gain.
3. Try deeper read/compute/write pipelining with additional GPU buffers.
   Earlier5090 overlap attempts did not reliably improve whole updates;
   larger memory makes retesting plausible, not guaranteed.
4. Compare complete warmed updates and numerical behaviour after each change,
   reusing one initialized full tree instead of paying repeated startup costs.

At the tested prices, H100 needs about13.52s/update to equal the second5090's
cost per update (versus19.00s measured now). A15-17s outcome would improve
turnaround but remain more expensive per update. These are decision thresholds
and proposed targets, not measured optimisation results; production disk
allocation and checkpoint overhead still need inclusion in the final choice.
