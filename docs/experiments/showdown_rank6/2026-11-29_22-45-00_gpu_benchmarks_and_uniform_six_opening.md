# GPU benchmarks and the first uniform-six opening behaviour

**29 November 2026. Codex-authored research and operations record.** The user
authorized temporary benchmark rentals, with no benchmark GPU left running,
and requested a comparison of the current policy's behaviour. The original
research instance remains the production machine.

## Questions and controls

1. Does a faster host link or more GPU memory improve whole-update speed enough
   to offset a higher rental price?
2. Has the six-ply opening changed how P1 opens, compared with G50 and 2x2_50?

Hardware tests use the same frozen 2x2 continuation bank, hands, game, tree
topology, fixed12 regret storage, alternating updates and seed as the existing
benchmarks. Six updates are run from fresh regrets; report the median of the
last three separately from compilation/setup. Two topologies are tested:
154,617,246 uniform-six edges plus 6,874,999 selected edges, and the saved
full-10M stress topology. The existing references are 26.394 and 34.648 seconds
respectively. Production's more mature, differently distributed 10M tree was
recently running at 27.7 seconds; that is **not** the matched benchmark baseline.

Rentals have 50 GB disks because the portable benchmark input is only 39.6 MB
compressed. There is no need to transfer the 120+ GiB in-memory regret state.
The temporary jobs have a 35-minute remote limit, local collection/verification,
and an unconditional stop request on completion or failure. Stopping retains
their disks; no destruction is authorized in this task. Actual CPU/RAM limits,
GPU power cap, driver and dependency versions are recorded, not inferred from
the offer's headline GPU name.

| Instance | Hardware | Total USD/hour | Actual power cap |
|---|---|---:|---:|
|61054688|Original PCIe4 RTX5090|0.6444|500 W|
|63232151|PCIe5 RTX5090|0.9611|400 W|
|63232169|PCIe5 RTX PRO6000 WS,96 GB|1.3472|300 W|
|63234042|H100 SXM,80 GB|1.7472|700 W|

Both rentals passed real CUDA checks. The 5090 image initially loaded an
incompatible forward-compatibility library (CUDA error804); preferring the
mounted native driver library fixed it without changing the host driver.
PyTorch is2.14.1 on both: cu130 on5090 and cu132 onPRO. Triton3.8.0 and nvCOMP
6.0.0.12 match. This is a comparison of the rented systems, not a laboratory
isolation of GPU silicon from CUDA version or power caps.

The planned larger-memory-card follow-up is an opt-in test with up to48 GiB of compressed
parent state resident on the GPU, after the matched six-update results are
saved. Quantization/compression arithmetic stays the same. A small-game exact
parity check is required first. A return-to-host control follows to expose
timing changes caused merely by later iteration count. This experimental path
is not deployed to production. **It was not reached on the PRO6000**, which
timed out during the first topology. No residency speedup is claimed.

## Production interruption found during the initial check

Production had stopped at22:46 UTC, with432 committed updates: all16 growth
stages and176 final-tree averaging updates retained. The compressed prefetch
buffer needed to grow by a small amount, but its old allocation and views were
still alive when the replacement was allocated. This transient double
allocation exhausted the32 GB GPU.

The fix waits for the recorded last consumer, drops old views and the buffer,
then allocates its replacement. A256-to320 MiB GPU resize now peaks at just
64 MiB additional live storage. Prefetched and synchronous solving matched
exactly through128 small-game updates. Only this file changed in immutable
production runtime `production_uniform6_10m_speed_v4`. PID74413 restarted
recovery from432 at22:55 UTC. Replay takes time; it is not new training progress.
No saved update, strategy or matrix was discarded.

## Opening comparison: exact, without new games

![Saved opening behaviour](../../figures/pbs_uniform_six_opening_20261129.png)

Read the committed upper checkpoint and the saved old root rows on CPU. Weight
all246 rank-count hands by their exact physical-deal probability. This has no
Monte Carlo sampling interval. These are opening statistics, **not strength or
exploitability measurements**. Only176 averaging updates have been completed on
the final six-ply-plus10M tree, versus4,096/8,192 for the older references.

| Played opening average | High cards1–5 | Six high | Any pair | Own-hand action entropy |
|---|---:|---:|---:|---:|
|G50|1.16%|26.01%|72.69%|1.910 bits|
|2x2_50|0.96%|25.02%|73.89%|1.966 bits|
|Uniform six, final-tree update176|12.92%|6.28%|80.12%|2.549 bits|

The main difference is not just more pairs: **six high loses about19 percentage
points while lower high cards gain about12**. Pair66 remains almost identical
at33.45% versus33.33% for2x2_50. Pairs55/44/33 remain important. The distribution
is broader, with more low high cards and low pairs.

On the final fixed tree so far, any-high-card average has declined from about
25% toward19%; pair frequency has risen from about74% toward80%. Six high has
stayed near6–7%. It is too early to treat this as an equilibrium opening rule:
different tree depth and much shorter averaging are confounded.

### What remains similar

Conditional on making a pair claim, the number of copies of that rank in P1's
own hand is strikingly similar:

| Own copies of claimed rank | G50 |2x2_50|Uniform six|
|---|---:|---:|---:|
|0|29.68%|29.30%|28.86%|
|1|30.80%|31.40%|31.47%|
|2|32.37%|31.64%|32.41%|
|3+|7.14%|7.65%|7.26%|

Thus the new opening is not simply making pair claims only when holding a
pair. With no pair in its own hand, it still opens a pair76.72% of the time.
Among six-high openings, P1 holds a six62.15% of the time, close to the
unconditional63.52% prior and the older policies'61.54%. Six-high remains a
pooled action rather than a strong signal that P1 personally holds a six.

Deal-weighted per-hand total variation from2x2_50 is21.93 percentage points;
the marginal action distributions differ by19.74pp. Most of the aggregate
change is therefore visible in the category/rank plots, although individual
hands also change. The current single CFR iterate differs from the played
average by6.45pp of per-hand total variation: use the average for comparisons.

**Interpretation:** this is a substantially different opening, with familiar
pair bluff/support structure. It is promising evidence that deeper search can
change the opening, not evidence yet that the change is stronger. Continue the
planned solve before inferring a human rule or evaluating an immature snapshot.

Data: [saved root probabilities and summaries](../../data/pbs_uniform_six_opening_20261129.json).
Inspector: `scripts/review_uniform_six_opening.py`; figure:
`scripts/plot_uniform_six_opening.py`. No new game evaluations were launched.

## Hardware results

### Completed matched comparison

| Tree | Original5090, seconds/update | Rental5090, seconds/update | Speedup | Original USD/1,000 updates | Rental USD/1,000 updates |
|---|---:|---:|---:|---:|---:|
|Uniform six +6.875M selected|26.394|23.463|1.125x|4.72|6.26|
|Uniform six +10M stress topology|34.648|24.575|1.410x|6.20|6.56|

These are warmed medians of updates4–6. The rental's first update included
352 seconds of compilation/setup on the first topology. All six recorded
policy triples and all upper regret/probability/averaging/value arrays matched
the original **exactly**. All165 exported early-policy page hashes matched on
each topology. This is an arithmetic-preserving hardware comparison.

The rental is faster but costs33% and6% more per update respectively, even
with its50 GB disk versus production's150 GB. Normalizing the rental to150 GB
raises its costs to6.63 and6.94 USD/1,000 updates. The larger speedup on the
stress tree comes mainly from state write/transfer time; it does not mean
production's different10M topology would speed up by exactly41%.

**Decision:** retain the original5090. This particular replacement does not
offer better cost efficiency. This is not evidence that all PCIe5 systems or
all larger GPUs have poor value.

### PRO6000: failed bounded trial

The card passed CUDA and nvCOMP initialization, but the first update took
814 seconds including compilation. The second update was still incomplete
after373 seconds of its own execution when the20-minute child limit was
reached. Therefore there is **no valid warmed median**. Its300 W cap, CUDA
version and host/transfer behaviour differ; the saved logs do not isolate the
cause. Do not interpret this as a general benchmark of the PRO6000 family.
The full10M and GPU-resident-state follow-up were not run.

The interruption also ended the local collection coordinator before its
cleanup finished. On resumption, the partial logs/trace were downloaded,
SHA256-verified, and the instance was stopped. Future local interruption is
not covered by Python `finally`: the remote runtime timeout bounds the job,
but rental shutdown must still be verified explicitly.

### H100: blocked before benchmark

CUDA-visible hardware was confirmed (80 GB,700 W), but automatic approval
review rejected the40 MB benchmark input upload. An audit confirmed no
credential paths or private keys; review still required explicit approval
to export the private solver source/game/topology to this endpoint. The user
was asked, and the idle instance was stopped pending their answer. No H100
performance number exists yet.

As of23:34 UTC, Vast confirmed **all three benchmark instances exited**;
the original production5090 remains running. Disks were retained, not
destroyed. Results and receipts:
`artifacts/pbs_uniform_six_20261129/hardware_results/`.
Machine-readable comparison:
[hardware results](../../data/pbs_uniform_six_hardware_20261129.json).

## Dashboard and recovery follow-up,23:36 UTC

The remote dashboard server was healthy; the laptop SSH tunnel had exited.
Restored localhost18114 and installed `scripts/tunnel_uniform_six.ps1` to
reconnect the tunnel after network failures. The dashboard now distinguishes
recovery of saved updates from new training and shows the active partition
and its replay counter. Rendering checks passed against the live API payload.

Production PID74413 is still recovering432 committed updates. It had recovered
12/165 partitions at23:33 UTC, with the next partition advancing. This is much
slower than the earlier50–60-minute estimate from a shorter trace. Do not
claim new CFR+ progress until the trace advances beyond432. Recovery continues
automatically into the original8192-final-update schedule; no new writer or
evaluation queue was launched. The unchanged committed final-tree average
still has176 updates. The speed_v4 source archive is also downloaded and
SHA256-verified locally (3,184,133 bytes; hash60cb7db5…f4d69).
