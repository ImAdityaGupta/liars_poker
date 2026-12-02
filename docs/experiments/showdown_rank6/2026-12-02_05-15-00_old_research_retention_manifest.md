# Old research VM: final proposed retention set

**2 December 2026. Status: selection prepared; no payload transfer or deletion performed.**

This resolves the remaining selection work for stopped research instance **61054688**. It does not replace the separate S6 storage plan or authorize retirement of a source disk.

## Decision

Copy one incremental research bundle to the laptop: **5,748,924,837 bytes = 5.354 GiB of existing file contents**, across 46,583 files. Most files are tiny training-label records. Use a streaming archive, not individual SCP transfers or whole-archive extraction.

This is a measured selection size, **not a measured compressed archive size**. The largest payloads are already compressed. Reserve **6 GiB** for the download and verify the final archive size before transferring. The laptop had **10.90 GiB free** at the final check; a copy of the listed contents would leave about **5.55 GiB**, before archive overhead or unrelated writes. Do not keep both an extracted bundle and its archive.

| Additional preservation | Stored contents | Reason |
|---|---:|---|
| Four unique C1–C5 openings | **3.965 GiB** | C1/C3 share `opening256k`; preserve C2's uniform four-ply, C4's four-ply plus one million, and C5's 16-growth-stage opening once each. Exactly eight files per opening. |
| H074 playable policy | **0.657 GiB** | The H152 archive contains H074 evaluation records, **not H074's playable tables**. No complete H074 policy was found in the checked local archives or loose component search. |
| Original 2×2 training/validation data | **0.325 GiB** | 39,465 files containing the original inputs, labels and associated records. Directory disk allocation was about404 MiB; actual file lengths are smaller. This is separate from the later S6 frontier dataset. |
| 18-claim exact-evaluation testbed | **0.211 GiB** | Small learned models, selected deployments, final block policies and representative targets; preserve the useful diagnostic environment. |
| 30-claim testbed | **0.125 GiB** | Initial/final baseline, recipe-comparison models/openings and representative target batches. |
| 2×2 fitting records and dense comparator | **0.016 GiB** | Retain the dense comparison and fitting evidence. The winning game model is already in the reference archive. |
| N006 and historical deployment source | **0.013 GiB** | N006 weights and the isolated historical source used for matrix comparisons. |
| Additional selected research records | **0.041 GiB** | Scores, configurations, training/task metadata, fitting diagnostics and logs. |
| **Total** | **5.354 GiB** | Additional laptop payload; existing backups are excluded. |

The common projected M and the November29 source archive needed by the C-series are already covered by the verified reference backup. They are dependencies of the new bundle, not another download.

## Already preserved: keep these local copies

| Reference or research | Preservation evidence |
|---|---|
| G0/G50/G100 and 2x2_50 | `artifacts/showdown55_references_20261129/manifest.json` and `verified.json`: 22 verified files, including shared openings, both matrices, source and scores. Catalogued the nested source and score archives as well. |
| H152 | Verified `artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst`; streamed its member list without loading tensors. |
| A011, B005, L030 | Local comparison weights were SHA256-matched to the November17 source manifest. Do not fetch again. |
| Earlier GPU-A models and 5v3/3v5 references | Verified `artifacts/gpu_A_backup_20261129/gpu_A_selected.tar.zst`, with its file-level manifest. |
| Later S6 frontier data/refitting | Verified `artifacts/pbs_six_frontier_20261201/backup/research_backup_final.tar.zst`; distinct from the original 2×2 labels now selected. |
| 2v2, 2v3, 3v2, 4v2 parked runs | Catalogued `artifacts/showdown_parked_backup_20261030/showdown_parked.tar.zst`: includes rolling resumable states and selected policies, including 2v3@15000 and 4v2@13000. |
| 2v5 meta policies | Verified compact meta archive: baseline, both round7 policies, P1's4k and P2's8k long solves. The old continuation-column cache need not be retained. |
| 4v5/5v4 | Verified compact forks archive: 4v5 control@40000 and 5v4@37000, with prior restored-policy load checks. |
| 2v4@14500, 3v3@13500, 5v2@17000 | Local `artifacts/showdown_web_20261030/src/...` contains metadata, neural weights and raw prefix tables. Matching metadata/weight files were rehashed against the migration manifest. Raw table archives were separately hashed and CRC-checked without loading tensors. Packed website policies and test vectors also remain local. |
| Earlier M/mu/R/rho and18e work | Existing named archives remain the preservation source; this task does not replace or duplicate them. |

**Verification distinction:** the website's raw `.pt` tables and the remote compressed table format are not byte-identical representations. The checks above establish local file integrity and matching policy metadata/weights; they are not a fresh semantic comparison of every table entry. Existing export test vectors remain available. Do not describe filename/size agreement alone as a hash verification.

## What we deliberately do not preserve from61054688

- The entire approximately139 GiB artifact tree.
- Repetitive intermediate neural snapshots, optimizer states and old replay buffers, apart from the explicitly selected small testbed material.
- Reconstructed opening banks, attacker caches, later-plan caches and per-match working arrays. Keep outcomes and settings, not regenerable evaluator state.
- Duplicate H152, G-series, 2x2_50 and asymmetric-policy uploads.
- Per-claim fitting shards that duplicate an assembled retained model.
- Old experiment resumability as a general requirement. The important **S6-4685 resumable state** is handled separately on the proposed archive volume.

These are retention choices, not assertions that every omitted experiment was useless. The small reports, source snapshots and selected targets preserve the research conclusions and useful starting points.

## Exact manifests and verification limits

- [Copy manifest](../../../artifacts/six_retirement_plan_20261201/61054688/copy_manifest_20261202.json): each selected path, byte count, group and reason; separately lists already-covered dependencies and evidence.
- [Copy path list](../../../artifacts/six_retirement_plan_20261201/61054688/copy_files_20261202.txt): explicit paths for packing; no broad recursive copy needed.
- [Summary](../../data/old_research_retention_20261202.json): small durable record of counts, sizes and decisions.
- `artifacts/six_retirement_plan_20261201/archive_catalogs/`: streamed local archive member catalogs. No large tensors were loaded or archives extracted.
- `web_source_matches_20261202.json` and `web_raw_table_integrity_20261202.json` in that same audit directory record the local website-source checks.

The file lengths come from selected stopped-disk listings. Existing source SHA256 values from November17 are labelled **historical**; they are not newly computed remote hashes. Packing must hash the selected current files and fail visibly on missing/changed required policy assets. This manifest does not claim that a new backup has already been made.

The broad recursive listing timed out through Vast's stopped-filesystem command endpoint. Smaller explicit folder listings succeeded, including all four openings, the complete original2×2 dataset, both18-claim studies, the30-claim study, N006/legacy source and the old rotation policies. That metadata retrieval caused the delay; it was not a large model download or new compute rental.

## Next execution, once the transfer is authorized

1. Briefly make61054688 accessible for packing if the stopped-disk API cannot perform it. Start no experiments. Check the live inventory first.
2. Pack **only the explicit list**, hashing each source file. Record dependencies on existing laptop archives and the frozen source version. Measure the archive; retain the6GiB transfer ceiling unless reviewed.
3. Stream one resumable archive to the laptop. Verify its hash and every decompressed member with bounded memory; do not extract a second full copy.
4. On an available GPU, check H074/N006 loading and representative queries from all four C openings using the preserved runtime. Retain source disks until this passes.
5. Separately finish the proposed S6 archive: about183GiB resumable4685 plus42.2GiB playable2580, with restore instructions and verification. No archive volume has been rented by this task.
6. Only after verification, propose retirement of61054688 and the two S6 rentals. No destruction is authorized by this document.

## Live rentals at05:05 UTC

| Instance | Observed activity |
|---|---|
|61054688 | Stopped (`exited`), retaining150GB disk. Storage rate$0.1111/hour, approximately$80 per30days. No GPU computation. |
|63261329 | Running S6-2580/G100 top-up to128 per seat; G50 completed. |
|63415361 | Running S6-4685/G100 top-up to128 per seat; G50 completed. |

No new rental, training job, payload transfer or deletion was started during this audit. The existing evaluation managers retain ownership of their finish/backup/stop sequence.
