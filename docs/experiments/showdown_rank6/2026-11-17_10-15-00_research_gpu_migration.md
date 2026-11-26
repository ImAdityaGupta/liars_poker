# Research GPU migration — 17 November 2026

## Why

GPU B (58333403) remained reachable, but CUDA failed after a reboot. Its disk
and experiment artifacts were intact. The user authorized a replacement GPU,
careful migration of relevant research, and stopping B with its disk retained.

The initial 2 GiB bundle covered only the active matrix, D1 pilot, learner and
their dependencies. **It was not a complete research backup.** Following the
user's correction, preservation was expanded to the whole research workspace.

## Replacement

| Instance | Role | Price including 150 GB | State |
|---|---|---:|---|
| 58333403 | Old B; failed CUDA | $0.6011/hour while running | Temporarily reachable for migration |
| 61053833 | Rejected expensive replacement | $0.7611/hour while running | Stopped; never used for research |
| 61054688 | New research 5090 | $0.6444/hour | CUDA allocation, matrix multiplication and synchronization passed |

The cheaper replacement is on machine 141010, a different host, with an EPYC
7K62 and advertised 64 GB host memory allocation. The live container reports a
larger memory limit; the D1 memory guard must still pass before constructing its
opening cache. No precision or attacker-method change is part of migration.

## Preservation scope

The source workspace occupies about 83 GiB physically. File sizes sum to about
95 GiB because shared hardlinks/sparse storage must be preserved. This includes:

- Current dense learner: full teacher/student/Adam/replay/RNG checkpoint,
  saved fits, pending PBS data and configuration.
- Matrix results, frozen candidates, raw scoring records, historical solver
  modules, hybrid74k/hybrid152k references, and the queued N006 D1 experiment.
- Earlier 18/30/69-claim PBS experiments, oracle comparisons and saved datasets.
- Earlier 5v5 representation, baseline, depth, A/B, and learning experiments.
- Showdown snapshots, resumable checkpoints, 2v5 meta continuation tables,
  policies, diagnostics, and existing compressed archives.
- Scripts, tests, configurations, reports, logs and receipts.

Only Git internals, virtual environments, Python bytecode and pytest caches are
excluded by the transfer helper. Credentials are not copied. There are no
artifact deletions. Older files are copied as well as active dependencies.

## Verification and recovery

`scripts/transfer_pbs_workspace_20261117.py` hashes the source files, transfers
directly between VMs with resumable rsync, preserving hardlinks/symlinks/sparse
files, then checks every destination file against its source SHA-256 and size.
It also checks symlink targets. The laptop receives only small inventories,
verification receipts and reports.

Remote manifest/receipts live in `/root/pbs_full_migration_20261117` on each VM.
The initial active-only archive remains on the source at
`/root/pbs_migration_20261117.tar.zst`; it is redundant with the full transfer.
The old VM will be stopped only after destination verification. Its disk will
remain retained. No VM destruction is authorized or performed.

## Progress

- 10:11 UTC: new VM passed actual CUDA work (PyTorch 2.14.1+cu130).
- 10:13 UTC: first transfer connection rejected the newly attached public key;
  a subsequent direct SSH test succeeded after key propagation. No files lost.
- Source rsync was unexpectedly a zero-byte, non-executable file. Reinstalling
  its package restored the transport tool; research artifacts were unaffected.
- Both direct container SSH and the native host copy were slow. A bounded
  16-stream archive copy through the Vast proxy transferred the active bundle
  at an aggregate **7.8 MiB/s**. No large bytes were buffered on the laptop.
- 10:38 UTC: all 2,053,481,476 active-archive bytes transferred; destination
  extraction and per-file checks are the next gate.
- 10:39 UTC: active archive and **all 2,841 extracted files verified**. Archive
  SHA-256: `3546ec07fdc03ac0f86d991dfdac62d5241266bfa30d55841a4d55f4b50e4b6f`.
  The remaining **40,026 historical files** began copying separately.
- 10:41 UTC: all **20 CPU correctness tests passed** on the replacement.
  Two of the selected test files had existed only locally and were uploaded;
  this was a missing-test-file issue, not failed policy checks. GPU validation
  and the actual learner checkpoint reload follow before launch.
- 10:44 UTC: GPU matrix checks passed. CALL4/HALF0/N006 raw scores changed by
  exactly zero when controls were enabled. Neural D1 observer checks at latest
  claims 20, 49 and 60 passed: sampled strategies/beliefs matched exactly;
  maximum averaged-value difference was 2.4e-7.
- The first reload check used the CLI's default 16 updates and correctly refused
  the saved 32-update recipe. The recovery helper now reads the selected setting
  from `probe.json`; no learner or optimizer state was reset.
- **10:47 UTC: queue resumed on 61054688.** CALL4/A011 is running; N006 D1
  waits for the matrix and then resumes learning automatically. Reload confirmed
  56,927 new labels, 67,386 replay rows, seven fits and persistent Adam state.
  [Dashboard](http://localhost:18810) responds through the replacement tunnel.
  Historical copying is still in progress; full migration is not yet claimed.
- The active bundle and historical transfer now have separate verification:
  the active queue may resume after its 2,841 files verify; the remaining
  files are assigned to 16 independent resumable rsync shards, keeping each
  hardlink group together. All original manifest entries must be covered.
- A local watcher saves receipts and stops old B only after both verification
  passes succeed. Failed/incomplete verification leaves the source available.
- The D1 RAM guard now accounts for reclaimable inactive file cache and is
  capped by host `MemAvailable`; it retains its 24 GiB tensor/staging reserve.
  This avoids counting all recently copied files as unavailable tensor memory.
  It changes neither the policy nor the attacker calculation.
- Authorized experiment order remains: final CALL4/A011 matrix cell, bounded
  N006 D1 pilot, then resume the saved dense-data learner.
