# Restoring the retained six-ply policies

This archive preserves **S6-4685 as both a playable average and a resumable CFR+
state**, and **S6-2580 as a playable average only**. Both use the original frozen
2×2 continuation matrices. The experimental refitted matrices did not replace
them.

## Location and identity

- The three original 5090 rentals (61054688, 63261329, 63415361) were destroyed
  on 2 December after the user's authorization and a fresh preservation check.
  Their original disks are no longer available. The independent archive volume,
  stopped helper 63649537, and laptop backups remain retained.
- Replacement Vast volume **63649536**, directory `/showdown_s6/`, 350 GB allocation
  (mounted as `/archive/showdown_s6/` on temporary helper 63649537).
- Original failed volume 63635990 was deleted with the user's permission after
  verification of the replacement. It is no longer a backup location.
- Expected primary payload: **240,914,042,237 bytes** (224.37 GiB), 1,702 files; see `MANIFEST.json`.
- Canonical 4685 checkpoint manifest SHA-256:
  `50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1`.
- The saved average starts after update 2262 and includes **2,423 updates**.
- Local catalogs and verification receipts:
  `artifacts/six_retirement_plan_20261201/storage_20261202/`.

The volume is host-local storage, not a replicated service. Its current allocation
costs about $9.33 per 30 days. It can be attached to a compatible rental on its
host, or copied to another rental. The direct SSH transfer used during archival
is documented in the execution log. The large S6 files are not duplicated on
the laptop. Retained source-rental disks incur separate storage charges until
their eventual deletion is authorized.

## Restore and verify

Copy `/showdown_s6/` from the volume to a Linux machine. Do not run a solver
against the archived files themselves. Verify every file with:

```sh
python support/verify_s6_archive_files.py /path/to/showdown_s6 \
  --manifest /path/to/showdown_s6/MANIFEST.json
```

For training, use an RTX 5090-compatible CUDA/PyTorch environment and the archived
`support/packages.txt`. The original working machine had about 249 GiB of system RAM and a
32 GB GPU. Allow at least 210 GiB **additional free disk** for an isolated new
checkpoint, beyond the restored archive; two rolling checkpoint generations need
more. A 1 TB working disk is comfortable. Avoid loading this state on the laptop.

```sh
python support/restore_s6_archive.py /path/to/showdown_s6 /path/to/new_work
sh /path/to/new_work/resume.sh
```

The helper copies the frozen runtime and mutable trace into a new workspace,
creates the checkpoint pointer and relocates the fixed topology. It preserves
the stored regrets, original iteration 4685 and averaging counter 2423. There is
no reconstruction of thousands of earlier updates and no averaging reset.

To perform the same bounded recovery check used during archival, add `--smoke`
to the Python command. It resumes one update, saves 4686 and pauses. This test
does not alter the canonical 4685 archive. The December 2 test took 467.6 seconds
for restore/update/save; a full reload of the saved 4686 took 127.8 seconds with
zero replay. Timings depend on the new machine.

## Playing without resuming training

Using the archived runtime on `PYTHONPATH`:

```python
from scripts.pbs_checkpoint_policy import CheckpointOpening
opening = CheckpointOpening.load('/path/to/showdown_s6/six4685/checkpoint')
rows = opening.rows(0)  # one action distribution for each private hand
```

The same interface accepts `/path/to/showdown_s6/six2580`. Policy queries decode
only required saved average chunks and need no CFR replay. Complete agents also
need the saved continuation environment and the documented later-search recipe:
commit to the saved opening frontier; gadget alpha 0.5; later 1,024 updates with
65,536 extra edges. The frozen source contains these evaluation/deployment paths.

## Other research and evaluation records

The laptop retains H152, G0/G50/G100, 2x2_50, A011/B005 and earlier selected
showdown archives. The new `old_research_backup_20261202` bundle adds C1–C5, H074,
N006, the original 2×2 training data, selected 18/30-claim testbeds and research
records. It deliberately omits superseded intermediate checkpoints and caches.

To restore the old research bundle, extract `old_research_selected.tar.zst`,
then overlay its adjacent `supplement/` directory. The supplement contains
H074's 794-byte `metadata.json`, independently recovered and checked against
its original hash. Its receipt is `supplement_verified.json`.

One mutable benchmark-status file, `pbs_matrix_extension_20261116/gates.json`,
differs from the November inventory. Its archived bytes were independently
re-read from the source and match exactly. This exception is recorded in
`old_status_difference_verified.json`; it does not affect policy tensors.

Final matchup reports are in the local `pbs_six_closeout`, `pbs_six_g0`,
`pbs_six_duel` and `pbs_six_gadgets` artifact folders; the readable matrix is
[the combined frozen-policy matrix](../experiments/showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md).

Consult the [archival execution log](../experiments/showdown_rank6/2026-12-02_05-30-00_archive_execution.md)
for actual transfer/retirement status. This guide is not itself a certificate
that the transfers have finished.
