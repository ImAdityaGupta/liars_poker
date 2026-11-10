# Compact backup and GPU plan

## Approved backup execution

**Completed:** both archives downloaded and fully verified on the laptop.
Forks has 688 verified file entries; meta has 596. Combined size is
1,525,876,108 bytes (1.421 GiB); laptop free space after transfer was about
16.9 GiB. VM58474559 was destroyed with the user's authorization, and a fresh
provider listing confirmed only meta58333403 and5v5 55757575 remain. Meta stays
paused;5v5 retains its continuous queue. Local `receipt.json`,
`*.contents_verified.json` and `remaining_instances.json` preserve the evidence.

The user subsequently authorized downloading both compact backups and releasing
the more expensive VM after verification. Live rental prices confirmed:
meta VM58333403 **$0.601111/hour**, forks VM58474559 **$0.644444/hour**.
The forks VM is therefore the retirement target; preserve meta and 5v5.

Final archives include a small copy of the actual loader/experiment source as
well as the policies and records listed below:

- `artifacts/showdown_compact_backup_20261103/forks/forks.tar.zst`:
  **976,373,936 bytes**; SHA-256
  `706abdfac5188e4b42b6de52a1d7331c28e8a8b7773f2fb1b011964223b31700`.
- `artifacts/showdown_compact_backup_20261103/meta/meta.tar.zst`:
  **549,502,172 bytes**; SHA-256
  `39b1abddd1d162ca83a705eb35a7ab72787b4c3fef5bc382f9d2fa6e23c49bae`.

Both remote archives passed full member hashing and extraction to temporary
directories. All seven retained policies loaded successfully from those restored
copies, including their tabular components. Local transfer uses two bounded-memory
streams per archive and a 10GiB free-space reserve. The local verifier hashes the
entire archive and every archived file, checking hardlink targets against the
manifest. Receipts beside each archive record completed checks; only after both
local contents-verification receipts exist may the forks VM be released.

## Decision and current state

The user requested pausing the 2v5 meta and 4v5 fork experiments, retaining 5v5
overnight, and profiling the other machines before deleting anything. Only the
control fork needs a retained playable policy; keep the other branches' small
experiment records for interpreting their results.

Both requested pauses completed at checkpoint boundaries. No artifacts have
been deleted, no instances stopped, and no bulk policy download has started.

| VM | Work | State | Free disk at inventory |
|---|---|---|---:|
| 58333403 | 2v5 meta | Paused; P2 round 8 checkpoint at update 1018 | About 112 GiB |
| 58474559 | 4v5 forks | Paused; extra-fitting branch checkpoint saved | About 71 GiB |
| 55757575 | 5v5 | Original continuous queue remains active | Not part of this storage inventory |

The 5v5 dashboard was refreshed successfully after the inventory: queue running,
GPU utilization 100%, next publication 24,000, 8M intended edges/update and
2,000-update publication cadence. No configuration was changed there.

## Proposed laptop backup

Measured using a streaming tar + Zstandard level 3 compression dry run. Bytes
were counted and discarded on each VM: these are measured compressed sizes,
not estimates from tensor dimensions. Shared hardlinks are preserved. No tensor
loading or large laptop memory allocation is needed.

| Bundle | Contents | Compressed bytes | GiB |
|---|---|---:|---:|
| Forks and 5v4 | Control at 40,000; parked 5v4 at 37,000; branch configs, logs and scores | 976,125,349 | 0.909 |
| Meta | Baseline; completed round 7 policies for both seats; longer-solve P1 round 4 at 4,000 and P2 round 4 at 8,000; records | 549,174,639 | 0.511 |
| Total | Both bundles | 1,525,299,988 | 1.421 |

Laptop free space was about 18.3 GiB. Keep archives compressed locally; there is
no need to extract every policy at once. Each retained policy must include its
component files, especially `prefix_components`, rather than just the manifest.

Exclude lower-LR and extra-fitting fork policies/checkpoints, intermediate
snapshots, raw per-game score arrays, continuation tables and resumable training
state from this proposed laptop backup. Retain their small records. This keeps
the selected policies playable/evaluable but does not preserve exact training
resumption after a VM is eventually deleted. The unfinished round 8 checkpoint
is currently safe on the meta VM, but is not a completed policy in this bundle.

## Storage inventory and research GPU

The forks experiment occupies about 78.7 GiB: 67.1 GiB policy components,
8.7 GiB resumable checkpoints, 1.2 GiB raw evaluation scores, plus records and
other files. Several tuning checkpoint paths are hardlinks; their displayed
path sizes must not be added as independent reclaimable space.

The meta experiment occupies about 14.8 GiB, including approximately 7.9 GiB
compressed continuation columns. Other older experiments also remain on that
VM. Their artifacts are not implicitly disposable and are outside the proposed
meta policy bundle.

Recommendation: retain VM 58333403 for PBS/value work and eventually release
the forks VM after the compact backup is downloaded and verified, with explicit
user authorization. The meta VM has more free space and was slightly faster in
the prior matched benchmark. Last recorded prices were about $0.601/hour versus
$0.644/hour; current billing rates were not verified in this inventory.

## Evidence and reproducibility

- `scripts/profile_showdown_retirement.py`: read-only, inode-aware inventory.
- `scripts/size_showdown_compact_backup.py`: bounded-memory compression dry run.
- `artifacts/showdown_retirement_meta_20261103.json`
- `artifacts/showdown_retirement_forks_20261103.json`
- `artifacts/showdown_backup_size_meta_20261103.json`
- `artifacts/showdown_backup_size_forks_20261103.json`

Pause markers: meta has `PAUSE`, `PAUSE_ROTATION`, `PAUSE_MORE_META` and
`PAUSE_LONG_SOLVE`; forks has its queue-root `PAUSE`. Leave these in place until
the user requests more work. Per-directory sizes may overlap through hardlinks;
the unique-file inventory and actual compression dry run account for this.
