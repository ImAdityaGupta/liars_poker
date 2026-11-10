# Continuation GPU: bounded retention and lossless policy components

## Motivation

VM 58333403 repeatedly stopped at disk guards despite modest continuation-table
storage. Before maintenance, approximately 135 GiB of its 150 GiB disk was used:
43.6 GiB of 2v5 neural publications, 19.1 GiB of parked 4v4 publications,
28.1 GiB of meta solves, 5.2 GiB of continuation columns, and 8.6 GiB of stale
migration fragments, plus other retained games and supporting files.

P1 meta round 4 reached update 2000 but could not publish: the last durable
checkpoint was update 1956. The save guard was only about 121 MiB short. This
was not a GPU-memory problem. The queued compression happened after the entire
meta sequence, too late to prevent the stop.

The user approved thinning superseded publications, compressing retained data,
sharing unchanged tables, removing obsolete transfers, and ongoing retention.
The goal was approximately 100 GiB free, without altering policy arithmetic.

## Implementation

- `liars_poker/training/prefix_storage.py`: lossless Zstandard components,
  keyed by SHA-256 of dtype, shape and exact tensor bytes. The small
  `hybrid_prefix.pt` manifest references local `prefix_components/` files.
- Identical meta tables share hard links with `.policy_components/`. In
  particular, the unchanged opponent seat no longer takes another full copy.
- Every policy directory is self-contained: copy the whole directory, including
  `prefix_components`, to transfer a playable policy. No external store is
  required. Use the updated repository loader; direct `torch.load` of the
  manifest alone does not reconstruct its tensors.
- Components are streamed, verified before publication, and read with checksum
  validation. No precision reduction or probability rounding is involved.
- Legacy policies still load. Converted neural publications preserve their
  previous evaluator identity through `prefix_identity.json`, validated against
  the unchanged network files and new manifest.
- Meta checkpoint saves retain one previous verified generation. Compressed
  restore still needs temporary disk space; the save guard remains conservative
  and budgets component payloads rather than just manifest size.

## Retention

`scripts/showdown_retention.py` retains neural first/latest-two publications,
the best existing score for each seat and combined gap, and two milestones.
Duplicates collapse. Unscored publications and explicit `storage_pins.json`
entries are protected. All score shards, logs and configurations are retained.

All final meta candidates and optimized attackers are retained. Intermediate
exports from completed solves are removed, including old intermediate archives.
Active solves retain their latest two intermediate exports. Latest per-seat
resumable states are retained for continuation/extension; obsolete completed
solve states can be removed. The queued 4k and 8k extension policies are pinned.

Meta housekeeping executes between solves and after completion, rather than
waiting for the whole sequence. Neural housekeeping is enabled by a
`storage_policy.json` marker and executes after evaluation. This marker was
enabled for the retired/parked neural allocation root on this VM; the other two
VMs were not changed.

The audit trail is `storage_retention.jsonl` within each run. The migration report
is `artifacts/showdown_2v5_meta_20261031/storage_migration_20261102.json`.
No continuation columns or final meta policy were removed. Existing neural
resumable checkpoints were retained. Old migration `.partial` files were removed
after checking the successful transfer-verification record.

## Validation and outcome

Local tests cover exact tensor round trips, shared components, standalone copies,
corruption rejection, failed-publication safety, legacy loading, checkpoint
rollback generation, retention pins and preservation of score histories.
Existing hybrid policy/evaluator equivalence tests also passed.

The VM runs bitwise comparisons for every converted prefix and paired D1
playback checks for both seats of the baseline and latest completed P2 meta
candidate (32 games per seat per policy). Training resumes only after these
checks complete. Final disk totals and resume status are recorded below.

### Completed migration

At 00:35:57 UTC, free space was **119.267 GiB**, versus **15.351 GiB** before:
approximately **103.9 GiB recovered**. Paired playback matched exactly for all
128 test trajectories (two policies, both seats, 32 each). The final deployment
passed eight targeted VM tests; local hybrid serialization/evaluator tests also
passed. Evidence: [migration report](../../data/showdown_storage_migration_20261102.json).

| Retained data | Before | After |
|---|---:|---:|
| 2v5 neural publications | 43.6 GiB | about 2.1 GiB |
| 4v4 neural publications | 19.1 GiB | about 1.3 GiB |
| Meta solve outputs | 28.1 GiB | about 1.6 GiB |
| Entire meta experiment | about 36 GiB | about 7.3 GiB |
| Continuation columns | about 5.2 GiB | unchanged |

Directory totals use `du`, which counts shared hard-linked components only once
within a traversal. The overall free-space change is the authoritative measure.
These reductions combine retention, compression and sharing; they are not claims
of a universal compression ratio for arbitrary policy tables.

The existing meta-only coordinator resumed P1 round4 from its durable state.
The 8k extension and subsequent both-seat rounds5–8 remain queued. Their waiting
orchestrators were restarted to pick up the extension retention pins. The parked
4v4 training and the other two GPUs were not resumed or changed.
Dashboard18807 now reports live disk free space.
