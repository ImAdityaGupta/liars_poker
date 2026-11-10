# CFR throughput audit and matched 4v5 recipe forks

## Purpose

Get better policies sooner by reducing implementation overhead and testing whether
the neural fitting recipe limits 4v5 progress. User authorized parking 5v4,
three 4v5 branches, and 5v5 publications every 2,000 updates.

## 2v5 implementation audit

The production meta queue was paused at a safe boundary. Benchmarks restored the
completed P2 round-six state at update 2,000, with eight continuation options and
32,768 deals/update. Benchmark updates never replaced production regrets or RNG.

### Changes and measurements

| Setting | Median seconds/update |
|---|---:|
| Original: all menu values, parent batch 524,288, 16 gather workers | 1.604 |
| Fetch sampled option only on non-menu-owner traversals, otherwise identical | 1.340 |
| Selected lookup, parent batch 131,072, 16 workers | 2.059 |
| Selected lookup, parent batch 1,048,576, 16 workers | 1.372 |
| Selected lookup, parent batch 2,097,152, 16 workers | 1.538 |
| Selected lookup, parent batch 1,048,576, 8 workers | 1.352 |
| **Selected lookup, parent batch 1,048,576, 32 workers** | **1.124** |

Each row used a warm-up and three measured updates restored from a common state.
The largest batch also had a **263.55-second outlier**; it was not selected.
These are short timing samples on one real menu, not an end-to-end guarantee.
The chosen path gives about **30% less update time / 43% greater throughput**.
At that rate, 2,000 updates take about **37.5 minutes versus 53.5 minutes**,
excluding loading, saves, exports, evaluation and new continuation construction.

Why the selected lookup is valid: on the menu owner's traversal CFR needs every
option's value to update regrets. On the other traversal it samples one option
and only uses that option's payoff. The previous implementation unnecessarily
loaded all columns in both cases. The new path keeps the same sampling procedure.

Small-game tests compare complete updates for both seats exactly. The real-GPU
same-batch comparison matched average weights and RNG exactly; maximum regret
difference was 7.45e-9 from floating-point accumulation. Changing parent batch
can change how RNG draws are assigned, without changing the sampling algorithm.
Regret increments still aggregate before CFR+ clipping.

Four parallel column loaders read the real eight-column dataset and initialized
the game in **17.44 seconds** on this warm machine. This is not a cold-disk speedup
measurement. Peak allocated GPU memory in the selected update benchmark was
7.90 GiB; no cgroup OOM or memory-limit events occurred.

### Export and checkpoint path

The saved round-six timestamps showed a 39-minute interval between the final
update log and publication. That interval is **not a controlled measurement of
export alone**, so its full cause remains unproven.

Code inspection found avoidable work in export: enumerate public histories,
construct padded action indices on GPU, copy indices/masks back to CPU, then
fill unvisited rows. Packed prefix tables already group histories by last claim,
so each group can be reshaped directly into legal-action rows. The replacement
fills zero-sum average rows from the baseline without those index transfers.

Exporting the real P2 round-six policy with the new path took **5.244 seconds**.
All four resulting average tables matched the old playable export **exactly**.
Loading took 9.089 seconds and full comparison 3.878 seconds. Small-game tests
also cover all four depths, untouched rows, and partially populated rows.

The worker now reports `exporting_policy` and `checkpointing` explicitly and
records `publication_timings.jsonl`. It also avoids the duplicate unchanged final
checkpoint save. The existing verified compressed checkpoint took 7.25 seconds
for 2.40 GB uncompressed / 214 MB compressed.

### Remaining bottlenecks and implications

A selected-path profile shows 326 stream synchronizations and 4,772 kernel
launches per update. CUDA work is dominated by indexing and copying; CPU time
reported by the profiler includes waiting for GPU work. This supports further
work on eliminating padded indices, reducing dynamic-shape synchronizations and
batching tree levels. It does **not** establish that every synchronization is
removable or that Python alone dominates elapsed time.

The current optimization increases updates per second; it does not fix noisy
continuation estimates or guarantee better policies per update. Earlier 8k
results showed meaningful extra P2 improvement but little P1 gain. Therefore
the normal two-seat rounds retain their 2k budget while the faster path runs.
Normal rounds 5–8 were resumed after the audit; no menu entries were dropped.

## Matched 4v5 branches

Dashboard: [18806](http://localhost:18806). VM 58474559.

All branches start from the same **37,408-update** resumable 4v5 checkpoint,
including replay buffers, optimizer state, prefix regrets and accumulated
averages. They do not restart O4 averaging. Source checkpoint SHA-256:
`84343de7f2a21b48647a2e1c774785cc1db3578b4fdd4517f7b79b678e0e0c8d`.

| Branch | Regret LR | Regret fitting steps/update | Strategy fitting steps |
|---|---:|---:|---:|
| `4v5-control` | 0.001 | 24 | 6 |
| `4v5-lower-lr` | 0.0003 | 24 | 6 |
| `4v5-more-regret` | 0.001 | 48 | 6 |

Rotate for 60 minutes each, repeatedly. Keep 8M intended edges/update, existing
tuned traversal/inference settings, and publications every 1,000 updates with
1,048,576 evaluation games per seat. First boundary is 38,000. Compare D1 gap
and each seat's score both by **additional wall time** and **additional updates**;
more fitting consumes additional time per update. Single forks give practical
evidence, not multiple-seed statistical certainty. Retained historical averages
can make recipe effects appear gradually.

5v4 is parked; original 4v5 is the preserved common starting point. Branches are
under `artifacts/showdown_rank6_hybrid45_20261031/` and provenance is in
`recipe_forks_20261102.json`. Initial compressed checkpoints are hard-linked;
future checkpoint replacement is atomic and does not mutate the common source.

Startup exposed two setup issues before any branch update: a hard-coded first
publication cadence, and serializing an internally derived configuration field.
Both were corrected, all three complete configs validated, and the control
branch was verified advancing beyond 37,408 at about 2.14s/update. Its observed
split was traversal 1.62s, regret fitting 0.46s, strategy fitting 0.063s.
No comparative branch score is available yet.

## 5v5 schedule

Dashboard [18805](http://localhost:18805), VM 55757575. The already-started
14,500 publication finishes first, then O4 fitting/evaluation uses the requested
**2,000-update interval**. At inspection active updates were about 2.20s:
traversal 1.62s, regret fitting 0.51s, strategy fitting 0.064s. Reducing publication
frequency amortizes O4, evaluation and process-resume overhead; it does not make
the traversal itself faster. Training remains at 8M intended edges/update.

## Evidence

### 3 November: tighter fork evaluations

At the user's request, raise all three forks to **4,194,304 games per seat**
for future publications. A resumable backfill first scores every already-published
fork checkpoint and the last shared pre-fork publication, latest branch checkpoints
first. Existing 1,048,576-game shards are reused; additional game indices use the
same evaluator/seed and continuation conventions. No CFR training is repeated.
Expected gap CI half-width falls from roughly0.077 to0.038 percentage points.
This reduces sampling uncertainty, not limitations of the D1 attacker.

The dedicated `rescore_showdown_45_forks.py` worker requests a graceful training
checkpoint, acquires the existing GPU ownership lock, and restores hourly fork
rotation afterward. Progress appears on18806, with scores/CIs updated per shard.
The queue and progress live in `fork_precision_plan.json` and
`fork_precision_status.json`; future targets are per-run `evaluation_games.json`.

Dashboard follow-up:18806 now overlays the common pre-fork history and all
three branches on one D1-gap chart, retaining sampling CIs. Branch lines connect
to the last evaluated common policy; no score is invented at the37408 fork.
All three dashboards regenerate major/minor ticks and numeric precision from
the visible range when zooming/panning. Browser checks cover buttons, wheel,
drag, redraw persistence, reset, and distinct x/y labels in a tight view.

- [Real CFR timing and correctness results](../../data/showdown_cfr_speed_20261102.json)
- [Real export timing and exact table comparison](../../data/showdown_packed_export_20261102.json)
- VM audit: `artifacts/showdown_2v5_meta_20261031/cfr_speed_20261102/`
- Tests: `tests/test_showdown_selected_leaf.py`, `tests/test_showdown_rotation.py`.
