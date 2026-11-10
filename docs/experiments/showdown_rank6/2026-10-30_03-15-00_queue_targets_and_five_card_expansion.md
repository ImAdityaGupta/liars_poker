# Showdown: stopping targets, five-card expansion and laptop backup

## Decision

Park2v4-hybrid and3v3-hybrid on their first **completed normal direct-D1
evaluation with gap <=0.5%**. Keep evaluating as before: O4 publication every500
updates,1,048,576 games/seat. This uses the point estimate, without requiring its
confidence interval to lie below the target. It is a practical scheduling rule,
not a certificate of equilibrium quality.

3v4 has already crossed the threshold: its22,500-update policy has gap
**0.499224% [0.413833%,0.584615%]**. It is parked, with the current resumable
checkpoint and published policies retained. No threshold was added for4v3 or
the fresh five-card games.

## Active queues

| GPU / dashboard | Repeating order | Visit |
| --- | --- | --- |
|58333403 /[18804](http://localhost:18804)|2v4 →3v3 →2v5 →5v2, skipping games after their stopping rule fires|60min|
|55757575 /[18805](http://localhost:18805)|4v3 →5v3 →3v5|60min|

All these runs are hybrids: the first four public decisions are tabular, then
neural play. Existing2v4/3v3/4v3 retain8M intended edges/update. Fresh3v5/5v3 use
the same initialization and1M/2M/4M ramp as2v5/5v2: increases at500 and1500
updates. The second machine's shared8M override was saved and replaced by
per-game overrides for its old games, preserving the fresh games' ramps.

Before a new game's first visit, the scheduler runs GPU smoke tests, compares
the tensor evaluator with the reference, sweeps evaluation batches, and tunes
traversal batches. Warm batch and inference sweeps follow first publication and
larger mature edge budgets. These checks run on the machine that trains the game.

## Implementation and checks

`showdown_gap_stop.py` requires a published READY snapshot, depth1 evaluation,
and the complete requested sample count. A persisted `stopped_at_gap_goal.json`
prevents a stopped game from rejoining on restart. The publisher checks after
evaluation and before further tuning/training; the scheduler skips the marker.
The dashboard retains its results and labels it parked. No policies are deleted.

Twenty-one scheduler/stopping/dashboard tests passed locally and on both VMs.
They cover incomplete evaluations, unpublished snapshots, wrong attacker depth,
the latest completed snapshot, persistence after crossing, and rotation with
some or all games stopped. Both queues were cleanly checkpointed for deployment
and resumed.2v4 was verified advancing to12,740;4v3 completed its23,000 evaluation
and resumed training. New-game GPU checks run automatically on first visit.

## Compact laptop backup

Only the four parked games2v2,2v3-hybrid,3v2 and4v2-hybrid are included:
one compressed resumable checkpoint each, latest complete playable O4 policy
(including hybrid prefix), logs/scores/configurations and matching source code.
Raw evaluation draws and older policy/checkpoint binaries are omitted.

The archive is **5,159,795,113bytes (4.81GiB)**, containing1,522 files.
SHA256:`b419ed0d572dbeca4a3cc1e196c6f7ed38e7d8843e302ae9b42bd898729b359c`.
It is downloaded into `artifacts/showdown_parked_backup_20261030` using two
bounded-memory streams with an8GiB free-space reserve. Interrupted downloads
resume; successful completion requires full SHA256 verification. It is not
automatically extracted, avoiding a second large disk copy. Check
`transfer_progress.json` and the archive's `.verified.json` receipt for status.

The backup download was started; completion is not implied by this document.

## Later30October: backup verified and active games promoted to8M

The laptop download completed and passed the full SHA256 check. It remains a
single4.81GiB compressed archive, without an extracted duplicate. The local
`.verified.json` receipt confirms the hash above; elapsed download time was
approximately19.3minutes, leaving19.2GiB free at completion.

Both requested stopping rules fired:2v4 parked at14,500 updates with a0.493497%
direct-D1 gap;3v3 at13,500 with0.468572%. Thus18804 now rotates2v5/5v2.18805
continues4v3/5v3/3v5. Parked games retain their policies and resumable state.

At the user's request, **all five active games now target8M intended edges per
update**. Per-game controls were changed live, with no training interruption.
The next visit picks up the override for waiting games. Existing500-update O4
and evaluation cadence is unchanged (about4B intended edges per publication),
as are the60-minute visits and1,048,576 evaluation games per seat. The existing
warm traversal/inference sweep is triggered after a publication observes the
new8M budget.4v3 was already at8M.

Audits are `active_budget_1793367452.json` and `active_budget_1793366917.json`
in the respective remote queue roots. This section supersedes the earlier
4M ceiling for fresh games and pending-backup statement.
