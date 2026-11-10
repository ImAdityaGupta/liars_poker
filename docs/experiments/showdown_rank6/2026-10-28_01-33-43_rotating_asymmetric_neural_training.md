# Showdown rank six: rotating neural training

## Next-cycle fitting changes (28 October, evening)

After reviewing the per-seat curves, schedule **2v4** to retain 4M edges/update
but change regret LR **1e-3 → 3e-4**, regret fit steps **24 → 120**, and online
strategy fit steps **6 → 30** on its next visit (zero-based global visit17).
Keep O4 at5,000 steps and publication/evaluation every2B intended edges.
2v3, 3v2 and3v3 retain their existing recipes; no8M promotion is scheduled.

**4v2** retains its current recipe through the first scored 4M-edge publications.
From its next-cycle visit18, check the latest two completed scores at updates
7,500 or later. Apply the same late-fit recipe if their mean P2 target win rate
has not improved by more than **0.1 percentage points** over update7,000.
This is an operational flatness threshold, not a significance test. If fewer
than two scores exist, defer; if P2 is improving, retain the recipe and reassess
at a later visit. Once applied, the transition persists across resumes.

Implementation: per-game `next_visit_fit_recipe.json`, read at publication-loop
startup by `scripts/showdown_fit_schedule.py`. Plans are eligible from global
visit15 (fourth queue cycle). The running visit is not interrupted. The trainer
accepts only the three explicitly recorded fit-setting changes, restores its
existing checkpoint, and updates fit counts without recreating models, replay,
optimizer states or RNG. The fixed LR is applied to optimizer groups before
each training update. All unrelated configuration compatibility checks remain.
`fit_recipe_transition.json` records application/evidence; `fit_recipe_gate.json`
records a deferred 4v2 decision. Eight scheduling/rotation tests passed on VM.

### Resumable checkpoints and hypothetical VM shutdown

Each of the five games owns a separate **`latest_checkpoint.pt.zst`** under
`artifacts/showdown_rank6_rotation_20261028/<allocation>/`. Files verified present
on28October, roughly1.5–1.6GiB each. These contain regret/strategy networks,
optimizer states, strategy reservoir and validation state, Q replay/fitter,
training/controller progress and random-generator states. Transient regret
records are regenerated each iteration; cumulative regret information is in the
regret networks. They are full training checkpoints, not just playable policies.

Checkpoint replacement is atomic. Save on clean pause/visit handoff, publication
boundaries and the ten-measured-training-minute checkpoint cadence. An abrupt
shutdown can lose work since the last completed checkpoint; normal queue resumes
already exercise this checkpoint path.

For a future migration: pause cleanly, copy each checkpoint plus its manifest,
controller/summary/publication/config/recipe files, latest published O4 policy
and any pending-publication files, along with queue state, logs and compatible
source/environment details. Verify checksums before releasing the machine.
The five active rolling files total roughly7.5GiB, plus policies and metadata;
the paused2v2 run is separate if it is also to be retained. **No shutdown,
deletion or bulk transfer was requested or performed here.**

## Schedule update after overnight progress (28 October)

After two complete queue cycles, each allocation uses **4M intended edges per
update from its third visit onward**. Two 75-minute visits include publication
and evaluation overhead; observed measured training was roughly 88–90 minutes
for the first completed allocations. Per the follow-up instruction, O4/evaluation
now runs every **2B intended edges**: **1,000 updates at 2M**, **500 at 4M**.
An unfinished publication completes first, then the new cadence starts at aligned
update boundaries; the transition interval can contain fewer than 2B new edges.

Implementation: `visit_recipe` activates at zero-based global queue visit 10.
Each run gets a derived `queue_config.json` and, on promotion,
a local `edge_target.json` override of 4,000,000. The publication loop derives
its subsequent cadence from `--publication-edges 2000000000`, saving a
`publication_config.json`. The original base config and
stored network/replay state are preserved. The trainer reads the local edge
override before its historical parent-directory control, so one allocation's
transition cannot prematurely change another allocation's target. The existing
root controller adjusts sampled work toward the new target, and Q-fit cadence
tracks it. Schedule tests cover all five allocations and preservation of the
base config. No further GPU benchmark is needed to install this schedule.

The [progress tracker](../../explainers/showdown_rank6_progress.md) now contains
completed high-sample scores for **7/16** allocations. Its saved source extract
includes the publication and sample count for every updated neural row.

## Purpose and agreed schedule

Train **2v3, 3v2, 2v4, 4v2, 3v3**, in that order, on Showdown VM
**58022207**. Each ordered allocation learns both seats. Six ranks, four suits,
rank-high/pair/two-pair/trips/full-house/quads; no EXACT, straights or flushes.
This is single-round equilibrium training, not full-match optimization.

Each game receives **75 minutes per visit**, including normal checkpoint,
O4 and evaluation work. Finish the active operation and checkpoint at the
deadline, then move to the next allocation. After 3v3, return to 2v3 and
**resume its existing state**. The queue has no planned final pass.
First-time correctness/tuning preflight precedes that game's first timed visit.
A full pass therefore takes about **6h15m plus preflight and clean-stop overhead**.

| Setting | Recipe |
| --- | --- |
| Initial updates 1–500 | 1M intended edges/update |
| Updates 501 onward | 2M intended edges/update |
| O4 and evaluation | Every 500 updates: first at 500M, then every 1B intended edges |
| O4 | 5,000 optimizer steps; batch 16,384 |
| Evaluation | Tensor/batched own D1, 1,048,576 games per seat, sampling CIs |
| Regret/average training | D8M: 24/6 fit steps; unit regret records; aggregate then clip |
| Root allocation | Explicit equal root weights [1,1] in both orientations |
| Traversal batch | Per-allocation sweep, then repeat on the first published checkpoint |
| Traversal neural inference | At most 65,536 feature rows per forward pass |
| Q record density | Reference traversal batch 512; preserve density under runtime batch override |

An asymmetric game's equilibrium seat win rates need not be 50%. The primary
joint diagnostic remains `1 - P1 target wins - P2 target wins`. D1 is a
restricted attacker; its gap is not a certificate of equilibrium.

## Previous run paused

2v2 paused cleanly at **update 4,447**, with **3.294B intended / 3.28970B actual
sampled edges**, **59.47 measured training minutes** and **21.02 O4 minutes**.
Its rolling checkpoint and published policies remain intact at
`artifacts/showdown_rank6_2v2_2m_20261028`. The in-progress target was publication
4,500; resuming should complete that boundary. The rho VM was not touched.

## Implementation and correctness gates

- `scripts/run_showdown_rotation.py`: one GPU-owning child at a time, process
  lock, persistent queue position, per-visit logs, graceful PAUSE/checkpoint.
- `scripts/run_showdown_publication_loop.py`: finish an incomplete publication
  before advancing; serialized training, O4 and resumable evaluation shards.
- Five explicit configs under `configs/neural_cfr_plus/showdown_rank6_*v*.json`.
- `scripts/tune_showdown_allocation.py`: full-width startup sweep with isolated
  trainers; confirmed CUDA OOM ends the upward sweep, other errors fail preflight.
- `scripts/benchmark_showdown_checkpoint_batches.py`: repeat from one frozen
  checkpoint at batches 512/1024/2048/4096/8192 after the first publication.
  Benchmark updates are discarded; the production policy/checkpoint are unchanged.
- `scripts/benchmark_showdown_2v2.py --hands X Y`: generalized evaluator parity
  against the independent generic scorer on matched draws, followed by throughput
  tuning. Each allocation must pass before its production training begins.

Four asymmetric CUDA traversal tests passed, covering both ordered orientations
and ordinary/EXACT rules. Five queue/monitor tests passed on the VM. Browser-side
chart checks passed for iteration/edge axes and linear/log x settings.
All six asymmetric experiment-pipeline tests also passed, including actual
launcher/publication/evaluation/resume and Q/RNG checkpoint continuity.

### Memory issue found during tuning

The initial unbounded 2v3 sweep passed traversal batches 256 and 512, but **1,024
ran out of VRAM**: an expanded layer was forwarded through the 2048-wide regret
network in one call. This was a preflight failure, not a production checkpoint
failure. Enabled the existing chunked traversal inference path through an explicit
runtime argument. It bounds neural activation memory without pruning actions or
changing the sampled traversal algorithm. Large-batch results must be remeasured
with this setting; the 2v2 winner is not assumed to transfer to asymmetric games.

Cold-start root counts are misleading for batch tuning: a 1M-edge pilot initially
requested only about 100 roots, so all larger batches were identical. Startup
sweeps now use at least 2,048 roots per seat; the post-publication sweep uses
8,192. This stress work is only for tuning, not a change to production edge budgets.

## Monitoring and operations

- Dashboard: **http://localhost:18804**. Queue overview plus selectable per-game
  curves, numerical win rates/CIs and discovered gap. Paused 2v2 remains selectable.
- Root: `/root/liars_poker/artifacts/showdown_rank6_rotation_20261028`.
- Each allocation owns its checkpoint, replay, Q model, O4 snapshots and scores
  in a separate `2v3`, `3v2`, `2v4`, `4v2` or `3v3` subdirectory.
- `rotation.json`, `visits.jsonl`, `rotation.log`, and per-game `train.log`
  identify current stage and prior visits. Tuning/parity results are saved alongside.
- Launch: `bash scripts/start_showdown_rotation.sh`; tmux `showdown_r6_rotation`.
- Pause the queue: create `PAUSE` in the rotation root. It waits for the active
  child to checkpoint. Resume: remove that marker and relaunch after the old
  session exits. Restart preserves the queue position.
- Below 15 GiB free, the queue stops visibly rather than deleting artifacts.
  About 147 GB filesystem space was free before this queue's launch.

The runtime choices and observed production status are recorded below after
verification; unvisited allocations are still awaiting their own preflight.

## Initial launch verification

Queue launched **28 October 01:49:51 UTC**; 2v3's timed visit began **01:49:59**.
Observed production at **update 106**, with finite losses and about **one second
per update** (101.42 measured training seconds through update 105). The adaptive
edge controller is still settling: update 106 sampled 844,452 edges versus its
1M target. GPU memory sample was 13,253 MiB. These are startup measurements,
not a forecast of mature 2M-update throughput.

Bounded-inference 2v3 startup sweep:

| Traversal batch | Measured edges/s | Peak allocated GiB |
| ---: | ---: | ---: |
| 256 | 969,918 | 11.07 |
| 512 | 1,006,857 | 11.26 |
| **1,024 (selected)** | **1,066,128** | **11.79** |
| 2,048 | 1,083,555 | 13.57 |

Choose the smallest batch within 3% of best measured throughput. These are
short fresh-trainer tests, with different sampled trajectories across batch
sizes; they measure practical throughput, not paired policy quality.

Evaluator parity max absolute score error: **3.3074e-10**. Selected trajectory
batch **8,192**, neural inference rows **65,536**: **76,047 games/s combined
across both seats** on the randomized test policy. Actual learned-policy
evaluation may differ. Full results: `tuning_2v3/selected.json` and
`evaluation_2v3.json` under the rotation root. Other allocations run these
gates automatically immediately before their first training visit.

## Measured recipe breakdown: update 752

Paused the queue cleanly at 752, restored a disposable checkpoint copy, ran one
warm-up plus twelve updates (six with CUDA forward events, six without), then
resumed production from its original checkpoint. The visit retains its unused
time budget across the profiling pause. No benchmark-trained weights were saved
into production. Script: `scripts/profile_showdown_recipe.py`. Raw result on the
laptop: `artifacts/showdown_recipe_profile_20261028.json`; VM directory:
`artifacts/showdown_recipe_profile_20261028`.

The automatic warm sweep had selected **8,192**. Profile used 6,966/6,965 roots
per seat and inference chunks of 65,536, matching the live 2M-edge regime.

| Component | Seconds/update | Evidence |
| --- | ---: | --- |
| Regret-network forwards within traversal | **0.371** | CUDA events, both seats including posterior-related network calls |
| Q-network forwards within traversal | **0.019** | CUDA events |
| Remaining traversal | **0.143** | Traversal wall time minus measured neural-forward intervals |
| Total traversal | **0.534** | Instrumented mean; production recent-100 mean also 0.534 |
| Regret fitting | **0.169** | Production updates 653–752 |
| Online average-network fitting | **0.044** | Production updates 653–752 |
| Total ordinary update | **0.747** | Production recent-100 mean |
| Periodic Q fitting, amortized | **0.021** | 2.124 seconds across those 100 updates |
| O4 publication, amortized over 500 updates | **0.257** | First observed publication 128.258 seconds / 500 |

Neural forwards account for **73.1% of traversal**; regret forwards alone 69.4%,
Q forwards 3.6%. Forward CUDA events measure stream elapsed time around module
calls, not exclusive kernel busy time; the residual includes CPU/launch/sync
effects, feature construction, sampling, bookkeeping, backups and record handling.
Profiled updates averaged 0.7514 seconds versus 0.7429 unprofiled, about **1.1%**
overhead. Samples are short and neighboring rather than identically replayed.

### Completed first publication cycle

First 500 updates used the initial 1M budget and smaller traversal batch:

| Component | Wall seconds |
| --- | ---: |
| Ordinary updates | 405.07 |
| Of which traversal | 300.82 |
| Of which regret fitting | 82.14 |
| Of which online average fitting | 21.91 |
| Periodic Q fits | 5.37 |
| O4 publication (includes staging/startup) | 128.26 |
| After O4 completion through final evaluation score | 22.40 |
| Remaining startup/checkpoint/orchestration time | approximately 38.11 |
| Complete visit-start to first score | **599.21 (9.99 minutes)** |

The 22.4-second tail includes evaluator startup and preceding trainer exit; it
is not a separately instrumented pure evaluation kernel time. The one-time warm
batch sweep followed this cycle and is excluded. Restoring the disposable
checkpoint took **25.71 seconds**, illustrating that reload overhead is measurable.

**Interpretation:** regret inference is a meaningful optimization target, but
being a large component does not prove the present inference batch is inefficient.
Even a hypothetical 20% reduction in *all* traversal neural-forward time saves
only about 0.078 seconds/update, roughly **8%** of update + Q-fit + amortized O4
time, before other overhead. O4 remains substantial at about a quarter of that
subtotal. These measurements support targeted inference/O4 improvements, not an
expectation of an order-of-magnitude speedup from another batch sweep.

## Regret inference-size sweep: update 1,966

Paused 2v3 at update **1,966**; loaded its checkpoint once into a disposable
trainer. Held policy weights fixed, traversal batch **8,192**, roots **7,159 per
seat**, Q settings unchanged. Swept 8,192 through 524,288 inference rows, one
warm-up per size followed by eight matched-seed trials per size in shuffled
order. Every size produced the same mean **1,997,070.125 sampled edges**.
No benchmark updates were applied to the production policy.

| Rows per regret forward | Mean total traversal | Regret forwards | Peak allocated VRAM |
| ---: | ---: | ---: | ---: |
| 8,192 | 541.0 ms | 418.3 ms | 12.69 GiB |
| 16,384 | 520.6 ms | 397.3 ms | 12.69 GiB |
| 32,768 | 503.6 ms | 380.9 ms | 12.69 GiB |
| **65,536 — retained** | **493.3 ms** | **370.7 ms** | **12.69 GiB** |
| 131,072 | 489.5 ms | 366.8 ms | 12.95 GiB |
| 262,144 | 488.2 ms | 365.3 ms | 14.68 GiB |
| 524,288 | 489.9 ms | 367.1 ms | 18.59 GiB |

**Conclusion:** 262k was fastest by only **1.04% in traversal** versus 64k,
saving about 5.1 ms/update before fitting/publication costs. Retain the smallest
size within 2% of the best, **65,536**. Smaller chunks incur extra overhead;
larger chunks have reached a throughput plateau. No CUDA OOM occurred. The high
end was genuinely exercised: the 524k setting forwarded up to 518,858 rows.
CUDA forward timing hooks add some instrumentation overhead, so these small
differences should not be treated as a precise production speedup estimate.

This conclusion is for the measured 2v3 policy on this 5090; it does not establish
the optimum for every allocation or training stage. Other allocations retain
the existing 65,536 default. The 2v3 choice is saved in its
`inference_tuning.json` and is read automatically on subsequent queue visits.
The queue resumes from update 1,966 with its unused visit budget preserved.

Script: `scripts/sweep_showdown_inference.py`. Laptop results:
`artifacts/showdown_inference_sweep_20261028.json`; VM:
`artifacts/showdown_inference_sweep_20261028/result.json`. An initial harness
attempt failed before measurement because the strategy reservoir has no `clear`
method; corrected by resetting its counters to the checkpoint values before
each trial. All production artifacts remained intact.

## Accepted allocation decision, 28 October

3v2 is done for the current training phase; 2v3 is parked. Both retain their checkpoints and policies. Resume the repeating **3v3 -> 2v4 -> 4v2** rotation, with a fresh 75-minute visit for 3v3, 4M intended edges/update and O4 publication/evaluation every 2B intended edges. Existing 2v4 fitting changes and the conditional 4v2 fitting change remain scheduled. No changes to the separate rho diagnostic. Dashboard: http://localhost:18804.
