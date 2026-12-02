# Full checkpoint crash cycle on the selected 5090

## Purpose

Before launching another long uniform-six-ply solve, verify this exact sequence:

1. Complete two CFR+ updates.
2. Publish a complete compressed-state checkpoint.
3. Calculate update 3 as an uninterrupted reference, then kill the process with SIGKILL.
4. Start a fresh process, roll back to update 2, and calculate update 3 again.
5. Compare the solver state and policy averages with the reference.

The full test uses uniform six ply plus the saved 9,999,998 extra edges,
the frozen 2x2 continuation game, fixed12 storage, 1.2M partition target,
maximum batch 64, and the validated direct CALL kernels. It is a recovery
test, not a new long training run or policy-strength comparison.

## Hardware and storage

The selected benchmark rental, 63232151, had a fixed 50 GB disk. Its benchmark
results and input bundle were verified on the laptop before replacement.
With explicit user approval it was destroyed and recreated on the same host
(machine 101691) as **63261329**, with **400 GB** storage.
The total quoted rental cost is **$1.15556/hour**, including that storage.
The original production 5090 was subsequently paused and stopped with explicit
user permission, at committed update **577** (321 final-solve updates after
the growth stages). Its disk and saved journal remain intact; it still uses
the old replay-based recovery path.

The two-generation checkpoint policy needs roughly 245 GiB for the previously
measured full state. The current complete image remains valid while the next
one is written. Only a fully written, fsynced and hashed image is published.

## Recovery changes

- **Rollback is now explicit and the default.** Restore the saved regrets,
  averages, upper solver, child-path cache and growth state. Restore the same
  trace prefix. Do not replay hours of subsequent work.
- The two rotating upper checkpoints can have been overwritten since the full
  image. Recovery writes a new upper checkpoint from the restored image,
  rather than trusting the old filename in its saved trace manifest.
- Publish the rollback journal atomically. Keep a small audit record of the
  discarded tail's metadata. Subsequent appends replace the uncommitted tail.
- If published policies hard-link the journal, detach the trainer's journal
  before replacing its tail, preserving those policies' frozen histories.
- Direct CALL arithmetic is part of the checkpoint's compatibility checks.
- When time-based checkpoints are enabled, a missing full image cannot silently
  cause a long replay; recovery requires an explicit replay choice after more
  than the initial two updates.

## Save schedule for the next production run

Use `--checkpoint-seconds 3000 --checkpoint-recovery rollback --fast-calls`.
The first image is saved after update 2. Subsequent saves are triggered by
elapsed time, not an assumed iterations-per-hour rate. The proposed 50-minute
interval leaves ten minutes for an update boundary and checkpoint I/O.

Publication is synchronous: training waits for a durable image, and a write
failure stops the runner rather than allowing hours of unprotected progress.
Normal stops and completion also save the latest state. The previous full
measurement took about 195 seconds to write an image.

This is a bound on lost **training progress**, subject to finishing one
indivisible update. It is not an unconditional one-hour guarantee for arbitrary
filesystem stalls, disk loss, or a single operation lasting over an hour.
The full test below measures whether the actual save/restart costs fit the
chosen margin on this machine.

## Results so far

The small GPU test passed with **zero numerical difference across every decoded
regret value and all upper/early averages**. It deliberately advanced to
update 5 and added another growth stage after saving update 2. A fresh process
discarded those three updates and the extra growth, then reproduced update 3.
The rotating upper checkpoint had already been overwritten; recovery succeeded.

The time-based scheduler unit test passed, including variable update counts,
checkpoint I/O consuming part of the interval, and a write failure not advancing
the protected iteration.

The full-size test and all remaining failure guards **passed**.

| Full uniform-six + 10M test | Measured result |
|---|---:|
| Complete checkpoint size | 120.34 GiB |
| Synchronous durable save | 68.84 s |
| Uninterrupted next update | 24.63 s |
| Read and restore full image | 81.39 s |
| First update after fresh-process restore | 42.34 s |
| Restore, next update and numerical comparison, excluding initial setup | 132.62 s |
| Maximum observed numerical difference | 0 |

The full test verifies the hash of every checkpoint payload, all upper-solver
and early-average values, and 257 sampled decoded values per compressed frame.
The small tests compare **every** decoded value. This distinction matters:
the full numerical comparison is extensive but does not compare every element
of the approximately 123 GiB continued state.

The separate small failure suite passed checks for growth, growth after an
image, incompatible arithmetic configuration, continued updates, asynchronous
mutation, page relocation, slab compaction, injected write failure and corrupt
checkpoint data. The immutable-publication test also preserved a hard-linked
published journal across rollback.

The initial cold compilation took 561 seconds; the corrected repeat's first
update took 60 seconds with cached kernels. That setup cost and the sampler
mistake below explain the lengthy test session. They are separate from the
measured 69-second checkpoint save and 81-second restore.

All 25 small evidence files were downloaded and individually hash-verified:
`artifacts/pbs_uniform_six_20261129/hardware_results/63261329/checkpoint_cycle/`.
The archive is 135,921 bytes, SHA256
`309f379e43cb0eb656325995e93307cf83c7872690455ced9c4289f7bba8c324`.
Large test images remain on the rental. The bounded test has ended; no long
production training has been launched. The replacement's stop was requested
after verification, then reversed at the user's request: **63261329 is running
and idle, ready for production preparation**. The original remains stopped.
The runner now exposes `--pool-gib 192 --host-gib 170` to match the full test.
The user approved removal of the disposable test checkpoints. At 04:30 UTC,
only the two `checkpoint_cycle_full_v1/restart` and
`checkpoint_cycle_full_v2/restart` directories were deleted: **242.8 GiB**
reclaimed, **397.6 GiB** free. Logs, reference comparisons and the verified
archive remain. The cleanup receipt is saved beside the laptop archive.

### Overnight reliability assessment

The actual full-size save, SIGKILL, fresh restore and next-update comparison
passed. Smaller tests exercised repeated image replacement, write failure,
corruption and mutation guards. No host OOM events were recorded in the test
container. This supports production use, but is not a multi-hour full-size
soak test or a guarantee against host/provider failure.

Production deliberately uses synchronous saves: the same process pauses
updates, writes and publishes the image, then resumes. At the measured
69-107 seconds per save and a 3,000-second interval, this costs approximately
2-4% of wall time. It does not duplicate the full compressed state in RAM:
it streams that state to disk, with bounded write buffers and page-cache
flushing. The tested pool limit is192GiB within a239GiB host-RAM allowance.
Two complete images use approximately245-250GiB at the current state size,
leaving about150GiB for growth and other artifacts. During replacement the
current complete image remains valid; failed writes stop the runner rather
than allowing unprotected training to continue.

### Verification-harness correction

The first full attempt completed updates 1–3 and saved update 2 successfully
in **106.68 seconds** (120.34 GiB). The additional state sampler then failed:
float32 `linspace` can round an endpoint above `numel-1` for very large arrays.
This was in the inspection code after update 3, not the solver update or save.
Sampling now uses exact int64 indices, with explicit boundary checks including
billion-element arrays. The uninterrupted-reference/restart comparison is being
repeated successfully under `checkpoint_cycle_full_v2`; the failed attempt's logs and complete
checkpoint remain available. No OOM occurred.

## Files

- Test: `scripts/check_pbs_checkpoint_cycle.py`
- Recovery: `scripts/pbs_checkpoint_resume.py`
- Durable images: `scripts/pbs_direct_checkpoint.py`
- Journal rollback: `scripts/pbs_upper_trace.py`
- Scheduling: `scripts/pbs_checkpoint_schedule.py`
- VM output: `artifacts/pbs_uniform_six_20261129/checkpoint_cycle_full_v2/`
- VM orchestrator log: `/root/checkpoint_remaining_checks.log`
