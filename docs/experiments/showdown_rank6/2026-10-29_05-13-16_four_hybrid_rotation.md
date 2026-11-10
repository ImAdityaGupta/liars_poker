# Four-game hybrid rotation: 2v3, 2v4, 4v2, 3v3

**Current schedule,29 October:** 2v3-hybrid is now parked after completing its
15,000-update O4 fit and1,048,576-game/seat evaluation. Only **2v4 → 4v2 → 3v3**
hybrids rotate,60 minutes each.2v3's final policy, rolling checkpoint, logs and
dashboard view remain available. The original four-game setup is recorded below.

## Purpose and recipe

Extend the fresh four-public-decision tabular + neural CFR+ approach to 2v4,
4v2 and 3v3. Resume the existing 2v3-hybrid. All original neural policies and
checkpoints remain available as baselines; nothing is deleted or reseeded in
the existing hybrid.

- Six ranks, four suits; rank high, pair, two pair, trips, full house, quads.
  No EXACT, straights or flushes. Each ordered allocation trains both seats.
- First two decisions of each seat are tabular. Neural regret and average
  networks handle public depth four onward. Fresh runs begin with zero
  tabular regrets/averages, fresh networks and empty replay.
- Repeated order: **2v3-hybrid → 2v4-hybrid → 4v2-hybrid → 3v3-hybrid**.
- **60 minutes per visit**, followed by a clean checkpoint handoff. Finishing
  a current update, publication or tuning stage can extend a visit slightly.
- New-game preflights run once before the rotation starts. Startup checks are
  excluded from the first timed training visits.
- Fresh edge ramp: **1M/update through 500; 2M through 1,500; then 4M**.
  Existing 2v3-hybrid stays at 4M. Root weights are equal, subject to replay
  limits; the edge budget applies to the combined update.
- O4 fit and tensor D1 evaluation every **500 updates**, using **1,048,576
  games per seat**, with numeric sampling CIs and the combined D1 gap.
- D8M-derived fit settings: 24 regret steps, batch4,096, LR0.001; six online
  average steps; O4 5,000 steps, batch16,384. Existing full/8/8 expansion and
  aggregate-before-clip table updates are retained.

## Machine, dashboard and recovery

VM58022207, RTX5090, direct SSH `180.70.178.129:60921`.
Root: `/root/liars_poker/artifacts/showdown_rank6_rotation_20261028`.
[Dashboard](http://localhost:18804) follows the active game or lets the user
select any of the four. Each hybrid overlays its own parked neural baseline,
with the existing seat-score and gap CIs, log axes and cumulative-edge view.

`four_hybrid_switch_20261029.json` preserves the prior queue/state. Rolling
compressed checkpoints retain each run independently. Touch root `PAUSE` for
a clean global pause; `owner.lock` prevents concurrent GPU owners. Sessions:
`showdown_r6_rotation`, `showdown_r6_monitor`.

The separate 3v4/4v3 GPU and dashboard18805 are unchanged.

## Efficiency and checks

Reuse the [3v4/4v3 efficiency protocol](2026-10-29_04-05-34_3v4_4v3_hybrid_rotation.md):
GPU smoke each new allocation, compare tensor/reference scores, verify
per-deal agreement across evaluation batches, and sweep traversal batches
through the largest useful batch. Keep Q-record density fixed across arms.
Choose the smallest batch within3% of peak measured sampled-edge throughput.

After first publication and after reaching4M, retune traversal batches from a
frozen checkpoint, then sweep regret-network inference limits up to524,288
where useful. Isolated benchmark updates never replace production training.
The mature 2v3 hybrid retains its previously selected4,096 traversal batch;
the new tuning protocol will check it again at a publication boundary.

**21 VM tests passed**, including asymmetric hybrid indexing, averaging,
checkpoint round-trip, queue scheduling and dashboard baseline selection.
The existing trainer, hybrid implementation and GPU traverser were verified
byte-identical to local tested files before deployment; only orchestration,
checks and fresh configs needed uploading.

The existing 2v3-hybrid checkpoint paused cleanly at **update 7,191** before
the switch. Dashboard checks verified all three plots in linear/log update
and edge modes, and verified that all four selectors load the correct neural
baseline (25 / 20 / 21 / 21 baseline publications respectively).

## Storage

Approximately **134GiB free of150GiB** before launch. Existing artifacts take
17GiB, including about4GiB for2v3-hybrid (1.1GiB rolling checkpoint and2.9GiB
published snapshots). Approximate per-policy publication storage: 210MiB for
2v3,450MiB for2v4,100MiB for4v2,210MiB for3v3. Twenty additional publications
of every allocation total about19GiB, plus checkpoints and temporary work.
The existing15GiB low-space guard remains; no cleanup was needed.

## Results

### 2v3 retirement at15,000

The final15k publication and evaluation were verified before removing2v3 from
the active allocation list. Its discovered D1 gap was **0.174405%**, using
1,048,576 games/seat. The old queue was cleanly checkpointed, the completion
metadata was recorded, and the remaining three-game queue launched on2v4.
`retire_2v3_15000_20261029.json` preserves the old queue, checkpoint summary and
final evaluation. Nothing was deleted;2v3 remains selectable as a parked run.

### Startup completed; rotation running

All three new games passed GPU training, suffix-record, serialization and
tensor/reference checks. Maximum score errors were **1.36e-9 (2v4)**,
**3.94e-9 (4v2)** and **5.86e-10 (3v3)**. Per-deal evaluation outputs agreed
across trajectory batches 2,048, 8,192, 32,768 and 65,536.

| Traversal batch | 2v4 edges/s | 4v2 edges/s | 3v3 edges/s |
| ---: | ---: | ---: | ---: |
| 256 | 1,061,128 | 867,162 | 943,241 |
| 512 | 1,057,182 | 890,763 | 988,407 |
| 1,024 | **1,096,302** | 926,500 | **1,013,373** |
| 2,048 | 1,109,781 | **968,363** | 1,034,247 |

Bold denotes the selected batch (smallest within3% of best throughput).
Cold sweeps used1,259 roots per seat, so the2,048 arm covered all useful roots;
higher nominal batches would be identical. New games all select65,536
evaluation trajectories, with **84,127 / 53,471 / 82,803 games/s** respectively.
Cold throughput is provisional; warm retuning uses the later actual workload.

**Production resumption verified:** 2v3-hybrid restored update7,191 and advanced
past7,205, with the next publication at7,500. All four one-hour visits repeat
automatically. Existing2v3 retains batch4,096 until its next publication's warm
retune. New games retune after their first publication and after reaching4M
edges/update; each warm traversal sweep is followed by an inference-cap sweep.

[Saved startup evidence](../../data/showdown_four_hybrid_launch_20261029.json).

Fresh-policy results pending. GPU checks and sweeps are in `smoke_*`,
`tuning_*` and `evaluation_*`; production results and logs remain inside each
allocation's directory. The neural-baseline overlays compare independent
training trajectories. D1 gap remains a restricted-attacker estimate, not
certified exploitability.

## Dashboard view-switch latency fix (29 October)

Switching previously waited for a new HTTP request, full training-log parsing,
baseline reconstruction and redundant GPU-status queries. Measured requests
took 4.58 seconds on18804 and3.79 seconds on18805.

Both dashboards now assemble all configured views in a background cache,
query GPU status once per refresh, read only evaluation summaries for parked
baselines, and serve pre-encoded gzip responses. The browser loads all game
views together and switches synchronously from memory, with no network request.
Background updates respect whichever game is currently selected; displayed
data carries its snapshot timestamp. Both training queues stayed running;
only the monitor processes were restarted.

Eight monitor tests passed locally and on each VM. Deployed JavaScript tests
verified zero-request switching, selection during an in-flight refresh, active
game selection, and all chart axis modes. Whole-bundle background transfers
were173,577 /117,097 compressed bytes for18804 /18805. Their remaining network
latency is outside the view-switch path. Reload an already-open page once to
activate the new browser code.

## 29 October: active three-game rotation promoted to 8M

Following the 3v4/4v3 increase, the user requested the same doubling here.
**2v4-hybrid, 4v2-hybrid and 3v3-hybrid now target 8M intended sampled
edges/update**, up from 4M. Persistent per-run `edge_target.json` files affect
only these three games; 2v3-hybrid remains parked at its completed 15k snapshot.

The queue checkpointed cleanly and resumed the same 2v4 visit, preserving its
remaining time, policies, accumulated averages and all replay state. Rotation
continues for 60 minutes per game. O4 and 1,048,576-game/seat D1 evaluations
remain every500updates, now about4B intended edges per complete interval.
Learning rates, fitting counts and other training settings remain unchanged.

The publisher now retunes traversal batches and regret inference after each
budget increase of at least4M, including this8M promotion. Each game's first
8M publication triggers its sweep. Previously selected settings remain active
until then (traversal8192 for all three; active2v4 inference131072). Nine
scheduler/retuning tests passed on this VM. Before promotion there was110.5GiB
free; latest completed updates were approximately0.89–0.99seconds at4M.

Audit and pre-change summaries are saved on the VM in
`artifacts/showdown_rank6_rotation_20261028/promotion_8m_20261029.json`.
Dashboard remains <http://localhost:18804>.

Verified after resume: 2v4 update9,641 sampled7,958,564edges in1.789seconds,
with11,511roots/seat,19.69GiB peak allocated memory and no controller limits.
This is a single-update observation before retuning. CUDA allocator retry
warnings appeared during the ramp; updates continued successfully afterward.
[Saved promotion audit](../../data/showdown_three_hybrid_8m_20261029.json).

## 30 October: park 4v2 and migrate the remaining queue

The user requested waiting for 4v2-hybrid's 13,000-update O4 publication and
evaluation, then pausing the entire source VM before migration. This completed
at exactly update13,000, with no pending O4 fit. Its direct-D1 gap is
**0.31605% [0.22538%, 0.40672%]** from1,048,576 games per seat. This is a
restricted-attacker estimate with sampling uncertainty, not an exact equilibrium
certificate.4v2 is parked alongside2v3,3v2 and2v2.

The replacement is Vast **58333403**, RTX5090/EPYC7B12, approximately64GB RAM,
150GB storage, **$0.601111/hour**. Its offer advertised approximately28.5days
remaining and no maintenance in the returned fields. The user's earlier new
instance had been destroyed for scheduled maintenance; a cheaper$0.574 offer
was unavailable when creation was attempted.

The source VM remains intact and paused. A streaming archive of **7.40GiB**
contains six compressed resumable checkpoints, each selected latest playable
policy, final neural baseline policies, score histories/logs/configuration and
matching code. Checkpoint iterations:2v2=4447,2v3-hybrid=15000,
2v4-hybrid=12383,3v2=11692,3v3-hybrid=11446,4v2-hybrid=13000. Old policy binaries,
redundant checkpoints and raw evaluation draws are omitted. Laptop policy
backups are explicitly deferred; only small operational receipts are local.

Direct intercontinental SSH transfer was too slow; a bounded-memory laptop
streaming relay was also slow and stopped. A32-stream destination-proxy transfer
was initially faster, but later stalled and coincided with SSH timeouts. After
stopping it, the destination responded normally with low load and no reported IO
pressure. Hashing the partial archive recovered about5.32GB of valid chunks.
The replacement transfer sends only missing8MiB chunks through **four persistent
SSH connections**, acknowledging each chunk before saving resume progress.
This avoids both large retry losses and repeated authentication overhead.
Source artifacts are not modified. Completion requires matching the archive
SHA256 and all2452 manifest entries on the target.

The destination passed23 unit tests and GPU smoke checks for fresh2v5 and5v2.
Tensor/reference trajectory score differences were below2e-6 (observed about
5e-10). Cold traversal sweeps selected256 for2v5 and512 for5v2; they swept up to
2048, already above the1259 useful roots/seat in these tests. The2v5 evaluator's
65,536-trajectory trial ran out of memory, so its successful32,768 batch is used.
Warm batch and inference retuning remains enabled after publication and ramping.

After archive verification and restored-checkpoint batch sweeps, the coordinator
launched **2v4-hybrid -> 3v3-hybrid -> 2v5-hybrid -> 5v2-hybrid**, repeating
60-minute visits. Existing games retain8M edges/update; new games start fresh
with four tabular public moves and neural suffixes,1M edges through499,
2M through1499, then4M. Every500 updates: O4 fit and1,048,576 D1 games/seat.
Dashboard18804 now serves the replacement, verified through the local tunnel.
`/root/showdown_migration/migration_status.json` reports `launched`;
`verified.json` records the matching archive SHA256 and all2,452 member hashes.
The archive hash is
`57dd8e08a57629aac14ac950ba7bde209d76d88a41573a2f755a6c2cf0b8d011`.

Restored-checkpoint sweeps tested4096/8192/16384 and selected8192 for both
existing games, with65,536 inference rows. Selection takes the smallest batch
within3% of the best measured throughput. For3v3,8192 took1.723s/update
(4.665M edges/s,18.75GiB peak), versus1.680s at16384 (22.62GiB peak).
For2v4,16384 took1.742s/update;8192 was within the3% band. Each measurement
used four updates after three warmup updates, so these are short throughput
checks rather than long-run guarantees.

Live2v4 training advanced from restored12,383 to12,495, confirming successful
resume. An allocator retry warning did not prevent subsequent updates.
The destination has approximately132GiB free. The source VM remains paused
with its artifacts intact, awaiting the retirement decision. Laptop policy and
checkpoint backups remain deferred; only small verification receipts are local.

### Source VM retired

With explicit user permission, VM58022207 was destroyed on30October after
rechecking the destination verification receipt, complete7.40GiB archive and
live2v4 evaluation at12,500 updates. The replacement58333403 and separate
3v4/4v3 machine55757575 remain active. Laptop backups have not started; the
verified migration archive remains on the replacement for selective export.
