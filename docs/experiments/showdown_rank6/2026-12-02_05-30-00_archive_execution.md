# S6 and old-research preservation: execution log

Actions by Codex on 2 December 2026. No source rental or source artifact has been destroyed.

## Instance 61054688

`pbs-research-replacement-20261117` is the stopped research 5090 preceding the two S6 machines. Its 150 GB retained disk costs **$0.111111/hour (~$80 per 30 days)**. It is not a third training job.

The selected missing backup is **46,583 files / 5,748,924,837 bytes (5.354 GiB)**:

| Selection | GiB |
|---|---:|
| Four distinct playable openings for C1–C5 | 3.965 |
| H074 playable policy | 0.657 |
| Original 2×2 continuation labels | 0.325 |
| Selected 18-claim testbed models/data | 0.211 |
| Selected 30-claim testbed models/data | 0.125 |
| Fitting provenance, N006, source and research records | 0.071 |

The detailed [retention manifest](2026-12-02_05-15-00_old_research_retention_manifest.md) explains the selection and existing laptop backups. Already-verified archives are not downloaded again.

The GPU could not immediately restart. A selective rsync path was prepared with a mandatory dry run checking the exact selected byte count. A temporary key was rejected by the host and subsequently revoked. Forwarding the laptop's existing key authenticated successfully without copying that key, but exposed a legacy-versus-`C.instance` rsync-module naming mismatch. The corrected retry is **awaiting explicit approval**: automatic review rejected the endpoint request's repository-root base, despite the actual transfer being restricted by `--files-from`. No old-research payload has yet been verified on the laptop.

## New storage, now rented

| Property | Value |
|---|---|
| Volume | **63635990**, `showdown_s6_archive_20261202` |
| Capacity | 350 GB |
| Host | Machine 154065; advertised Hong Kong location |
| Price | **$0.012962963/hour; $9.33 per 30 days** |
| GPU attached | None |
| Intended content | S6-4685 fully resumable/playable; S6-2580 playable only |

This is host-local persistent storage, not replicated object storage. Vast supports copying its contents to another host. The rental is not evidence of a completed backup.

## Completed engineering/checks

- Rechecked running processes before deployment. Evaluations were left running.
- Staged **1,702 files / 240,914,042,237 bytes (224.37 GiB)** on 63415361 using hardlinks, without another 224 GiB source allocation.
- SHA-256 hashed every staged payload file with bounded-memory reads: **116 seconds**.
- Retained the original 4685 regrets and saved average over updates 2263–4685, original frozen 2×2 environment, topology, trace and frozen runtime.
- Reused the already-verified average-only 2580 export. Did not export a duplicate 4685 average.
- Tested a small directory copy to the volume and back. Returned manifest hash exactly matched `50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1`.
- Requested the full S6 transfer to `V.63635990:/showdown_s6/` at **05:33:27 UTC**.
- Started separate restore/full-hash verification into `artifacts/s6_storage_20261202/restore/` on 63415361. Incomplete restores are never accepted as backups.
- Added a temporary archive hold to the production evaluation manager: scores are still backed up, but the VM is not stopped during archival work.

## Evaluation state

At **05:33:53 UTC**, S6-4685's G50/G100 follow-ups were complete and their compact result backup verified. S6-2580's G100 evaluation was still running at 05:45 UTC. Archival work has not restarted or modified either policy.

## Remaining gates before retiring sources

1. Full volume transfer and restored-file hash verification.
2. Self-contained restore layout, including environment link, checkpoint pointer and relocated runtime paths; isolated policy-query and resume/save/reload checks.
3. Selected old-research transfer, compressed laptop download, archive/member hash verification, then policy-load checks.
4. Final evaluation-backup reconciliation and a source-retirement decision.

Machine-readable records: `artifacts/six_retirement_plan_20261201/storage_20261202/`, including `MANIFEST.json`, `volumes.json`, `s6_bulk_copy.json`, `roundtrip_status.json` and transfer logs. The selection is under `61054688/copy_manifest_20261202.json`.

**A “copy requested” or “archive staged” receipt does not make a VM disposable.** All original disks remain retained until the outstanding checks pass.

## Follow-up: retirement authorized; recovery tested

The user explicitly authorized completing archival and destroying **61054688,
63261329 and63415361**, conditional on verifying the relevant information on the
laptop or archive volume. No other rental is included.

At approximately06:35 UTC:

- Both final G50/G100 panels and the2580/4685 duel are complete. Fresh local
  SHA-256 checks passed for all six recent evaluation bundles and the selected
  existing reference archives:33 files,13,683,188,827bytes. The matrix report was
  refreshed with the final results.
- `restore_s6_archive.py` built an isolated layout from the exact archive payload,
  retained4685's regrets and average, resumed to4686 and saved successfully.
  Total restore/update/save time:467.6seconds. The original4685 was unchanged.
- Both original saved policies and the new4686 passed CPU policy-row and both-seat
  handoff checks. A full second load of4686's190,558,292,801bytes passed in127.8s,
  with zero replay and averaging start2262/count2424 intact.
- The old research selective transfer passed its mandatory dry run with exactly
  46,583files/5,748,924,837bytes. Its single stream was slow, so it was deliberately
  interrupted with partial files retained and resumed using eight disjoint file
  lists. These workers cannot write the same destination file.
- Full volume round-trip hashing and the new laptop archive remain pending.
  Therefore **none of the three source rentals is yet destroyed**.

Verification receipts are in `storage_20261202/{local_preservation_verified,
resume_passed,policy_verified,reload_verified}.json`. The isolated4686 is a
recovery test, not a new research result or replacement for the canonical4685.

## 07:25 UTC: failed storage route replaced; destruction cancelled

The user revised the lifecycle instruction: **stop all 5090s after verified
archival, retain their disks for morning review, destroy nothing**. Both earlier
controllers were stopped; the replacement `finish_s6_direct_archive.py` contains
only stop operations, gated on preservation checks.

The original volume63635990 stopped making useful transfer progress, subsequently
reported `status=error`, and its public host IP changed from23.246.154.113 to
154.81.36.79. Repeated reverse-copy probes were also removed because they could
interfere with the shared host copy service. The exact cause of the provider-side
failure is not established; the error/IP change and stalled outbound counter are
observed. Its partial files are **not** a backup.

Under the user's authorization to use another storage route, rented temporary
helper63649537 (RTX3090,Virginia,about$0.298/hour including20GB container disk) and
attached volume63649536 (350GB,about$9.33/30days). The helper is solely for copying
and verification, then is also stopped. No new policy training or evaluation.

`transfer_s6_archive_direct.py` uses eight independent SSH streams,256MiB ranges,
bounded-memory Zstd, a generated helper key restricted on the source to read-only
manifest-listed archive ranges, per-range SHA-256 receipts, resumable destination
chunks, and a final full-file SHA-256 pass. The laptop private key is not copied.
The destination is checked to be the mounted persistent volume before writes.
Initial measurement:6,474,600,191verified bytes in84.4s (~76.7MB/s), markedly faster
and directly observable. Destination policy queries and the previously completed
resume/save/reload test provide separate semantic checks. Full-file hashes on the
mounted destination replace the unnecessary second240GB network round trip.

The old-research transfer was reverted to serial disjoint file lists after the
stopped host rejected simultaneous connections. At07:25 it had copied roughly
3.13GB of5.75GB; all partial data is retained, and the subsequent laptop download
checks the compressed archive and every member without extracting it.

### Transfer tuning and safeguards

- After~30GB of verified chunks, tested16 concurrent streams instead of8. The
  completed chunks were rechecked and reused; no source data was modified.
- A small read-only compression probe at offsets40,100 and170GiB compared
  Zstd1/3/6. The first two64MiB samples were essentially incompressible at every
  level. The last sample fell from53.6MB (level1) to48.9MB (level6), but this was
  not representative enough to justify changing the transfer format mid-copy.
- Raised the pending laptop download's SFTP receive window to64MiB and read
  concurrency from16 to128 requests. This keeps memory bounded while avoiding
  a small in-flight window on the long-distance connection.
- Cancelled the obsolete provider-managed copy on63415361 after switching to
  direct SSH. This does not terminate the direct transfer or remove copied data.
- Destination policy-reader imports passed before the large transfer completed.

## Final verification findings

The direct 240.914 GB payload finished transferring at about 08:46 UTC; the
destination then began hashing every complete file. No second network copy is
needed for this check.

The old-research bundle compressed to 5,176,243,992 bytes. Verification caught
two issues before any source shutdown:

- A single 448-byte mutable benchmark gate record differed from its historical
  November hash. An independent source re-read matched the archived bytes
  exactly; its passed checks and timing values are retained in
  `old_status_difference_verified.json`. Every other historical comparison
  matched. This is a documented exception, not a suppressed checksum failure.
- H074's 794-byte `metadata.json` was absent from the selected copy list.
  Recovered it from the old source and verified its original SHA-256. It is
  saved beside the laptop archive under `supplement/`, with a separate manifest
  and explicit restore instructions. Policy loading is rechecked with it.

The laptop downloader now uses a 64 MiB SSH window and 128 outstanding reads;
observed throughput is roughly 9 MB/s. It verifies both the compressed archive
and every decompressed member without extracting the large arrays. A small
receipt-construction bug found during review was corrected before completion.


## Completed: verified direct archive and laptop backup

Completed at **08:58 UTC on 2 December**. An independent Vast API check confirmed
`actual_status=exited`, `intended_status=stopped` for all four relevant rentals.

- Volume **63649536**, `/showdown_s6/`: all **1,702 files / 224.37 GiB** matched
  SHA-256. Both saved policies passed queries on the destination. The separate
  original-4685 resume/save/reload test passed on identical archived bytes.
- Laptop: **4.82 GiB** compressed old-research archive, all **46,583 members**
  verified, plus the verified H074 metadata supplement. Historical reference
  policies and all final evaluation reports remain in their existing backups.
- Instances **61054688, 63261329, 63415361**, and temporary helper **63649537**:
  stopped, **all disks retained**. Nothing was destroyed.
- Original volume **63635990** is an unverified, failed transfer destination;
  do not rely on it. It remains retained for the user's morning cleanup review.

The replacement direct transfer plus full destination hashing took **90.7 minutes**
from its initial launch, including the stream-count adjustment. The original
provider-managed route had stalled and was abandoned. The laptop download plus
member verification took about **10.5 minutes** after packing; retrieving the
selected files from the stopped host was the slower part of that route.

The stop-only certificate and all gate receipts are in
`artifacts/six_retirement_plan_20261201/storage_20261202/retirement_certificate.json`.
Stopped rentals and retained volumes still incur storage charges; future deletion
requires the user's review, as requested.

## User-approved final retirement

Later on 2 December the user explicitly authorized destroying all three 5090s
after a double-check. Freshly hashed 35 local backup files totaling
18,859,433,613 bytes, including the new old-research archive and metadata
supplement. All matched. Rechecked the immutable preservation certificates,
policy-load and resume/save/reload receipts, and the live archive volume's
independent machine identity and non-error status.

Destroyed **61054688, 63261329, and 63415361**. A subsequent Vast inventory
confirmed all three absent. Archive volume **63649536**, stopped helper
**63649537**, and the unverified old volume **63635990** were not destroyed.
The original source disks are now gone; the verified archive and laptop backups
are the retained copies. Full receipts are `destruction_preflight_verified.json`
and `destruction_confirmed.json` in the archival receipts directory.

The user subsequently authorized deleting failed volume **63635990**. Deletion
succeeded, and a fresh volume inventory confirmed only verified archive volume
**63649536** remains. The stopped transfer helper and other unrelated rentals
were left unchanged.
