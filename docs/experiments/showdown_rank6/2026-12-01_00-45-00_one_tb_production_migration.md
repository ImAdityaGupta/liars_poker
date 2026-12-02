# Uniform-six production: migration to a 1 TB 5090

**COMPLETE: production has advanced to 2,687 on the replacement, about 27 s/update.**
All 96 journaled updates beyond the old full checkpoint were recovered and checked.
New full checkpoint 2,678 is verified and directly playable. Averaging still begins
after 2,262; no reset. About 651.5 GiB free. Old instance 63261329 stopped, disk retained.

## Purpose and preservation contract

Credit exhaustion stopped the production rental. The user authorized moving to a
1 TB disk and requested preservation of progress beyond the last full checkpoint.
The tree, continuation model, regrets and averaging window must remain unchanged.
This is a storage/recovery operation, not a new experiment.

| Item | Source | Replacement |
|---|---|---|
| Vast instance | 63261329 | 63415361 |
| GPU | RTX 5090 | RTX 5090 |
| Provisioned disk | 400 GB | 1,000 GB |
| Host memory allowance | about 239 GiB | about 239 GiB cgroup limit |
| Direct SSH | 84.216.160.221:40084 | 113.150.232.222:42208 |
| Total rental rate | $1.156/hour | $1.439/hour |

The source was restarted only to retrieve data. No training was restarted there,
and its original checkpoint files remain untouched. Other rentals are excluded.

## State found after the interruption

- Last complete full checkpoint: **2,580**.
- Last committed trace/telemetry update: **2,676**.
- Tail to reconstruct: **96 updates**. These are not falsely described as a full checkpoint.
- Full-tree averaging began after **2,262**. At 2,676 its count should be **414**.
- Fixed topology: uniform six ply plus 9,999,998 selected edges; **164,617,244 total edges**.
- No growth selection, averaging reset or change to continuation matrices is intended.

Original generation:
`update_00002580_1796081460544674539`.
Its manifest SHA256 is
`714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab328b7250d7297`.
The journal and saved upper state allow bounded replay of the 96-update tail.
Replay must pass the existing numerical comparison with saved upper regrets,
policies and averages. A mismatch stops migration; it does not silently roll back.

## Transfer and recovery implementation

The initial single-stream copy managed about 7 MB/s. We replaced the main payload
copy with 32 concurrent, resumable, read-only range transfers. Each 2 GiB range
has a SHA256 sent from the source and checked at the destination. The source key
can only invoke the scoped read-only rsync/range helper. No private keys move
between the machines. Current metadata/journals use compressed rsync; historical
publications are copied separately so that they do not delay recovery.

The source inventory contains 29 current files, totalling 3,462,814,805 bytes,
excluding the separately transferred 176,629,071,147-byte frame payload.
All current files must match source SHA256 hashes. The checkpoint restore then
checks **every stored tensor's original SHA256**, as well as its numerical layout.
Source instance and its older checkpoint are retained during these checks.

Recovery sequence:

1. Verify transfer, generation identity, trace prefix and all current metadata.
2. Restore 2,580 and explicitly replay through 2,676 (`--checkpoint-recovery replay`,
   maximum permitted tail 128), preserving the average clock.
3. Compare the recovered upper state against the saved 2,676 state.
4. Immediately save recovered 2,676 before doing new work.
5. Run two fresh updates, save and pause at 2,678.
6. Load that policy independently and check finite, normalized, legal action rows
   at both early and deeper histories. Expected average count: 416.
7. Resume toward the original target of 8,192. Keep synchronous saves every
   3,000 seconds and two rolling checkpoint generations.

The replacement's pointer omits the older 2,478 generation, which was not needed
for recovery and remains on the source. Its original pointer is retained as an
audit artifact. No source checkpoint is removed by the migration helpers.

## Memory and storage safeguards

The passive-average capacity is raised from 60 to **70 GiB**, with no change to
stored sums or their weights. The restore path previously ignored the supplied
average limit; that is fixed. The new guard checks only between complete updates:

- Pause and save if average headroom falls within max(4 GiB, twice recent growth).
- Pause and save if available host memory falls below max(12 GiB, twice recent
  growth + 4 GiB).
- Respect both cgroup v1 and v2 memory limits and reclaimable inactive file cache.

This guard is predictive, not a promise against arbitrarily large allocation
spikes or provider failures. The disk expansion does not enlarge RAM. The frozen
solver arithmetic and regret trajectory are unchanged.

## Validation results before full recovery

- Five local guard tests passed, including cgroup v1/v2 limits and growth margins.
- On the new 5090, exact sparse-average codec round trips passed.
- Dense average/reference maximum error: **2.98e-8**.
- Adding passive average collection changed no regret values: maximum error **0**.
- Direct policy reader: **2,024 rows**, **80 handoff anchors**, maximum bound error
  **1.79e-7**, with **zero replayed updates**.
- Small checkpoint restore plus next update: **exact equality**, maximum error **0**;
  averaging start and count preserved.
- Runtime diff reviewed: only the recovery capacity, proactive guard and immediate
  post-replay checkpoint were changed. Torch/CUDA matched to **2.14.1+cu130**.

## Live status — 1 December, 01:18 UTC

Transfer and recovery sequence are running on the replacement. About 66 GiB of
the frame payload has arrived. **Full recovery has not yet been verified.**
The dashboard is restored at **http://localhost:18114/** with a migration banner.
The one-command figure refresher now targets the replacement endpoint.

Machine-readable receipts and logs:
`artifacts/pbs_uniform_six_20261129/migration_1tb_20261201/` on the replacement;
rental receipt and source inventory also retained locally.

Relevant helpers: `pbs_transfer_ranges.py`, `pbs_migration_audit.py`,
`pbs_migrate_1tb.py`, `pbs_finish_1tb_migration.py`, `pbs_resource_guard.py`.

## 01:38 UTC — transfer verified, full checkpoint restored

- Main payload: all 176,629,071,147 bytes transferred in **1,642.58 seconds**
  (27.38 minutes; about108 MB/s). All range hashes passed.
- Current metadata and journals: all29 source-file hashes passed.
- Historical publications: all **688 files** passed SHA256 checks; logical size
  9,115,593,479 bytes (hard links avoid copying their common trace repeatedly).
- Full checkpoint2,580 restored in **157.58 seconds**, including original per-tensor
  hash validation. New worker PID1678 is compiling kernels and replaying the tail.
- Temporary source transfer key revoked after verification.
- Source compute was **not stopped**: automatic approval review requires completed
  tail recovery and resumed production before that action. Its disk remains intact.

The tail-recovery result remains pending. No claim of preserving all96 updates
is made until the saved-upper-state comparison and checkpoint2678 checks pass.

## Final outcome — recovery and production resume verified

1. Replayed all 96 updates from 2,580 through 2,676. The comparison against the saved
   upper regrets, strategies and averages **passed**. Replay took 2,999.83 seconds,
   including first-use compilation; steady iterations were about 27 seconds.
2. Saved recovered 2,676 in **135.48 seconds**, before doing any new updates.
3. Advanced to 2,678 and saved a second complete image:
   `update_00002678_1796092256045890781`.
4. Independently loaded this policy and checked seven early/deeper public histories
   for finite, normalized, legal action probabilities. Average start 2,262, count 416.
5. Launched normal production PID 6920 from that full image, restored it successfully,
   and observed new updates through **2,687**. Latest update 26.99 seconds; average
   count 425, average storage 45 GiB, same 164,617,244-edge fixed tree and target 8,192.
6. Confirmed source 63261329 had no GPU worker, then stopped it **after** successful
   recovery and production resume. Vast confirms `exited`/`stopped`; its 400 GB disk
   remains retained. It was **not destroyed**. Replacement 63415361 is `running`.

Replacement disk free space is **651.5 GiB with both rolling generations present**.
All source publications and logs were preserved. No completed journaled update
was discarded. Temporary source migration key was revoked after transfer.

The verification archive was downloaded to the laptop and its SHA256 matched:

`artifacts/pbs_uniform_six_20261129/migration_1tb_20261201/verified_migration_receipts.tar.gz`

- Size: 45,783 bytes (the large training tensors remain on the VM).
- SHA256: `2067179d45941334bdec1f2356bd442e67a797df95680edffe4eaddf362497d6`.
- Includes source inventories, transfer range hashes, runtime patch provenance,
  recovery verification and the migration sequence log.

The dashboard remains **http://localhost:18114/**. The figure refresh command
`refresh-six-ply.ps1` now contacts the replacement's direct endpoint.
