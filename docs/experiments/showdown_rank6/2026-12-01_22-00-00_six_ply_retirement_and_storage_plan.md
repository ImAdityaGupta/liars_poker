# S6 preservation and rental retirement plan

**2 December follow-up:** the old research selection is now explicit: **5.354 GiB** of additional file contents, including the missing H074 policy. See [the final proposed retention manifest](2026-12-02_05-15-00_old_research_retention_manifest.md). This supersedes the provisional4.5–5GiB estimate below. Source hashing, compression and transfer verification remain; no source has been deleted and no archive volume rented. The S6 storage split is unchanged.

**1 December 2026. Read-only audit and proposed transfers; no archive volume has been rented and no model data has been moved or deleted by this audit.**

## Recommendation

Keep one complete, resumable S6-4685 checkpoint and one playable S6-2580 average on a **350 GB Vast volume**. Budget **226–230 GiB total**, approximately 243–247 decimal GB. Keep the smaller historical policies, experimental records, source and manifests on the laptop, using the backups already there. Do not copy those large historical policy archives to the volume as well.

This preserves the latest S6 training state, both important S6 reference policies, and the earlier research without retaining several entire GPU disks. The volume is an archive, not the working disk for resumed training: a future training machine will need additional checkpoint/workspace capacity.

## Current machines

Inventory taken around 22:05–22:17 UTC. Status can subsequently change under the existing evaluation managers.

| Instance | Purpose and current state | Allocated disk | Retained-disk cost per 30 days | Rental end |
|---|---|---:|---:|---|
| **63415361** | New S6 machine; source4685. Its four-panel evaluation and G0 match finished; manager verified the results backup and stopped it at22:14, retaining disk. | 1,000 GB | **$133.33** | 23 Dec,23:00 UTC |
| **63261329** | Older S6 machine; source2580. G0 top-up was running; its manager will verify/download results and stop it afterward. | 400 GB | **$160.00** | **4 Dec,16:41 UTC** |
| **61054688** | Original research5090, already stopped. Earlier neural/search experiments and C1–C5 references. | 150 GB | **$80.00** | 25 Mar2027,13:53 UTC |

Together these disks cost **about$373/month even with all compute stopped**. The expiring-on-2-December rental is the separate A4000 project, not either S6 machine. The A4000 and gradient-lens rentals are outside this plan.

The stopped original research disk is accessible through Vast's read-only filesystem command API. It does **not** need a GPU restart just to list files. The installed CLI mishandles a string response from that API; `scripts/inspect_stopped_vast_files.py` handles it and avoids printing temporary signed URLs. Its inventory is a directory-level audit, not yet a complete file/hash manifest.

## Exact destination split

### A. New volume: only the large S6 payloads

| Payload | Source | What to preserve | Budget |
|---|---|---|---:|
| **S6-4685, resumable and playable** | 63415361 | Complete protected checkpoint, required upper trace/topology, original frozen environment/matrices, frozen runtime, launch/resume metadata. | **~183 GiB** |
| **S6-2580, playable only** | 63261329 | Export just the saved average, including latent-choice averages, upper-policy sums, topology/metadata and frozen environment. | **~43 GiB** |
| Archive catalog | Laptop and sources | File sizes/hashes, snapshot identity, recipes and restore instructions. Tiny metadata may be present both locally and with the archive. | Negligible |

**Do not create another S6-4685 playable copy:** the full checkpoint already supports direct average-policy queries. **Do not retain S6-2580 regrets:** the latest4685 checkpoint is the training continuation point.

#### S6-4685 file selection

Source checkpoint:

```
/root/liars_poker/artifacts/pbs_six_closeout_20261201/source_checkpoint/
```

| File | Bytes |
|---|---:|
| `frames.bin` | 190,557,927,037 |
| `solver.pt` | 1,144,465,148 |
| `environment.pt` | 83,762,437 |
| `manifest.json` | 8,322,083 |

The checkpoint totals **178.623 GiB**. Its manifest SHA256 is `50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1`.

Also preserve the required files from:

```
artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/
    upper.trace                 # 3,847,735,059 bytes
    trace.json
    growth_0001.json.zst
    upper_1.pt.zst
    fixed_topology/
    environment.json
    launch.json
    source.json
    execution.json

artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_1tb_20261201/
artifacts/pbs_six_closeout_20261201/resume_training.sh
```

Keep the runtime's required native-extension source/build configuration and record installed package versions/container identity. Construct a self-contained restart pointer to the retained generation, with no dependency on an omitted predecessor. Validate this selected package before declaring the VM disposable.

The protected source and the production generation `restart/update_00004685_1796149835648453442` are hardlinks to the same checkpoint files. **Copy one, not both.** Likewise deduplicate identical frozen environments by hash. The running-machine inventory accounts for inode identity rather than adding both paths' apparent sizes.

This checkpoint retains the current regrets and the average over updates2263–4685. No recreation of historical averages is required.

#### S6-2580 file selection

Source:

```
artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/
    restart/update_00002580_1796081460544674539/
```

Source manifest SHA256: `714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01`.

The saved average frames occupy **45,164,240,872 bytes =42.063 GiB**. The existing `scripts.pbs_checkpoint_policy.freeze` export path can stream just these frames plus the slim solver/environment/manifest. It does not rerun CFR. Allow approximately43GiB for the complete playable package and verify it against direct queries from the original checkpoint.

Both S6 references use the **original frozen2x2 continuation matrices**. The later refitted2680/2780 branches are different experimental policies.

### B. Laptop: already preserved; do not download again

| Existing archive | Contents | Existing compressed size |
|---|---|---:|
| `artifacts/showdown55_references_20261129/` | G0/G50/G100 shared opening,2x2_50 final opening, matrices, recipes, sources and scores;22 files verified. | 6.747 GiB |
| `artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst` | H152 playable policy, resumable state and records; verified archive. | 2.760 GiB |
| `artifacts/gpu_A_backup_20261129/gpu_A_selected.tar.zst` | Selected earlier research models/records,5v3/3v5 references and source;2,485 members verified. | 1.324 GiB |
| `artifacts/pbs_six_frontier_20261201/backup/research_backup_final.tar.zst` | S6 frontier collection,6,411 primary labels, fitted matrix alternatives, validation, records and code. | 0.489 GiB |
| Existing M/mu/R/rho and showdown backups | Earlier retained reference policies and reports. | Already local |

The small final-match report archives and newly completed G0 results also belong on the laptop. They are downloaded/verified by the existing evaluation managers. Keep policy payloads out of these report archives.

### C. Additional laptop preservation from61054688

The remaining task is a **selected incremental backup**, not downloading its139GiB of artifacts:

1. Preserve any missing canonical C1–C5 playable openings from `pbs_sog_learning_lab_20261121/five_search_20261124/openings/`, their original projected matrix, settings and required source. C1/C3 share an opening; store it once.
2. Keep missing small result/trajectory records, manifests and experiment source from the original research machine. Compare against existing local archives first.
3. Check historical matrix participants' selected model weights against local manifests before deciding they are already safe. Avoid copying replay datasets, optimizer states and reconstructed opening caches just to retain a frozen neural policy.

The stopped-disk audit measured these four unique openings:

| Source subdirectory | Policies | Rounded disk size |
|---|---|---:|
| `openings/opening256k` | C1 and C3 |340MiB |
| `openings/opening4ply` | C2 |1.2GiB |
| `openings/opening4ply_plus1m` | C4 |2.2GiB |
| `openings/opening256k_grow16` | C5 |313MiB |

All four total approximately **4.0GiB**, versus4.9GiB for the entire experiment folder. Keep all four once, with their required matrix/settings/source. The laptop had about8.4GiB free during the audit. Budget **4.5GiB of additional downloads** for these and missing compact records/model weights; stream archives directly to disk and verify members without extracting the whole archive. These opening files are already compressed, so do not assume substantial additional compression. Measure the final selected archive before transfer; if it exceeds the budget, revise the selection first. Exact file/hash reconciliation remains to be done, although the payload selection and rounded sizes are now known.

### D. Deliberately excluded from long-term storage

- Duplicate older checkpoint generations and protected hardlink aliases.
- S6-2580 resumable regrets once its playable export is verified.
- The approximately107.5GiB of refitted2680/2780 playable branch exports. Their training data, fitted matrices and results are already preserved; no clear playing-strength improvement was established. This is a proposed omission, not deletion already performed.
- Per-match solved-plan caches, exact-prefix working caches, temporary reconstruction files and smoke-test checkpoints. Preserve scores/raw residual outcomes and recipes instead.
- Duplicate H152/G0/2x2_50 uploads on each source VM.
- Obsolete training buffers and intermediate snapshots from superseded experiments.

## Storage and transfer prices

### Current advertised350GB volume offers

Read-only Vast searches on1December. These are advertisements, not purchased or verified storage contracts; availability and pricing must be rechecked at creation.

| Host / offer | Location |350GB per30days | Reliability field | Assessment |
|---|---|---:|---:|---|
| machine137688 /54046979 | Mexico | $0.93 |99.50% | Extremely cheap; worth a small transfer/read-back check before entrusting the archive. |
| machine38027 /21258623 | Greece | $4.67 |99.87% | Only~352GB advertised free, so availability is tight. |
| machine55912 /31875271 | Germany | **$7.00** |99.94% | Attractive candidate; more than350GB advertised free and a long rental window. |
| machine154499 /58005847 | Canada | $9.33 |99.41% | Within the previously discussed price. |
| machine57427 /62821405 | Finland | **$9.33** |99.89% | Another reasonable candidate with substantial advertised free capacity. |

Recommendation: start with Germany or Finland, subject to a small write/read test and confirming the actual transfer rates. Mexico's low price is not evidence of a problem, but neither is the reliability statistic a durability guarantee.

### Bandwidth charges

Vast documents that cross-host copies incur provider-dependent bandwidth charges; same-host/local-network copies can be free. These are server-to-server copies: there is no need to download S6 through the laptop. [Vast data-movement documentation](https://github.com/vast-ai/docs/blob/main/guides/instances/storage/data-movement.mdx)

| Source | Outbound quoted rate | Approximate charge for proposed payload |
|---|---:|---:|
|63415361,~196GB | $4/TB | **$0.75–0.80** |
|63261329,~46GB | Free | **$0** |
|61054688,selected fewGB | $5.33/TB | A few cents |

Volume search results do not expose ingress/egress rates. GPU advertisements on the **same physical destination hosts** quote:

- Germany: about$2.67/TB inbound and outbound.
- Finland/Canada: about$2.67/TB inbound,$4/TB outbound.
- Mexico: about$5.32/TB each way.
- Greece: near-zero bandwidth prices.

These are **destination-host estimates**, not confirmation of a volume contract's exact billing. At Germany/Finland rates, total initial transfer is approximately **$1.4**:~$0.77 source egress plus~$0.63 destination ingress. Budget **$2–3** to allow for units, metadata and small retries. A subsequent complete retrieval would cost roughly **$1–2** including typical receiving-GPU ingress. Archive plus one full restoration check should therefore be around **$3–5 in bandwidth**, excluding temporary compute rental.

The much larger avoidable cost is retaining the old allocated disks. Moving to a$7–9.33/month volume saves roughly$364–366/month once all three source disks can safely be retired.

### Volume constraints

Vast volumes are host-local and fixed-size. They can be mounted only on that host, but their files can be copied to a new compute host later. This is not a replicated object-storage service. With no duplicate large archive on the laptop, the retained S6 data would depend on that one storage host. Keep the catalog/hashes locally and verify restoration before retiring source copies. [Vast volume documentation](https://github.com/vast-ai/docs/blob/main/guides/instances/storage/volumes.mdx)

## Transfer and verification order

1. Let the already authorized evaluation managers finish and preserve their new results. Do not interfere with scoring to make an archive.
2. Finalize the missing-file manifest for61054688, matching existing laptop hashes. Confirm the selected compressed size fits the laptop budget.
3. Create a350GB volume only after confirming its billing/retention details and a small write/read check. No expensive new compute machine is required merely to store the archive.
4. Stream the4685 package directly from63415361 to the volume, selecting one checkpoint path and the minimal dependencies above. Retain all source data during verification.
5. Export2580's average on its source disk, verify policy parity, then copy that package directly to the volume. Its source rental expires4December, so do this before that deadline.
6. Verify every archived file's size/hash, reopen both policies from the archive, and exercise an isolated4685 resume/save/reload check with the original counters, averages and regret state. Confirm no omitted absolute source paths are needed. Temporary working copies are expected during this check; they are not permanent duplicate archives.
7. Save the final catalog, receipts and restore instructions on the laptop. Only then propose destruction of the old rentals; this audit does not authorize it.

No need to transfer hundreds of GiB through the laptop, retain every experiment, or store an extra playable4685 copy. The selected latest checkpoint is the expensive asset worth keeping intact.

## Audit evidence

- `artifacts/six_retirement_plan_20261201/summary.json`: filtered rental metadata and source prices.
- `artifacts/six_retirement_plan_20261201/{63261329,63415361}/files.jsonl.gz`: streaming file metadata, sizes and inode/link information; no tensor loading.
- `artifacts/six_retirement_plan_20261201/61054688/du.txt`, `lab.txt`, `five_search.txt`, `openings_sizes.txt`: read-only inspection of the stopped original research VM. The earlier `files.txt` is an unsuccessful recursive-listing attempt and must not be treated as a complete manifest.
- Existing verified backup receipts in the laptop archive directories listed above.
- `artifacts/pbs_six_g0_20261201/{instance}/status.json`: live evaluation/backup/stop manager state.

The next actionable deliverable is the final copy manifest and a verified storage destination. The large checkpoint/average sizes are measured; the original research machine's incremental laptop selection and destination volume billing still need final confirmation.

## Follow-up: older research on61054688 must also be preserved selectively

**1 December, approximately22:46UTC.** The user's follow-up correctly identified that the initial selection was too focused on recent S6/C-series work. C1–C5 are not the only potentially valuable files remaining. The following extends the selection; it does not authorize deletion or claim that every old file is already backed up.

### Confirmed already local

- **A011,B005,L030:** independently hashed the three files in `artifacts/pbs_pairwise_plan_20261113/models/` and matched them to the17November migration manifest. L030 is exactly the old GPU-B `round0030.pt`; B005 matches `pbs_strong_B_20261112/model_slot05.pt`. Current stopped-disk listing confirms those three comparison copies still exist remotely. No second download is needed.
- **2v5 meta:** `artifacts/showdown_compact_backup_20261103/meta/meta.tar.zst` is549,502,172bytes. Its verified receipt covers596 files and successful policy-load tests for the baseline, both round7 policies, P1's4k long solve and P2's8k long solve. The remote15GiB experiment directory includes7.9GiB of continuation columns and other working/intermediate data; preserving it wholesale would duplicate selected final policies and retain regenerable data.
- **4v5/5v4:** the separate verified compact forks archive retains the4v5 control at40k and5v4 at37k, with successful policy-load checks.
- **Other showdown policies:** the parked archive and local web-policy source directories contain earlier unequal-card reference policies. Presence of those directories is not enough to discard every remote checkpoint: selected update numbers and recipes still need reconciliation before retirement.
- **M/mu/rho and18e:** their existing named archives remain the preservation source. Do not download duplicated reference copies from this research VM just because they still exist there.

### Additional valuable files to include

| Area | Why preserve it | Proposed selection |
|---|---|---|
| **Original2x2 continuation training data** | Allows retraining/testing the architecture that produced2x2_50; fitted weights alone are insufficient for this. | `pbs_sog_learning_lab_20261121/continuation_games_20261126/data/`, measured **404MiB**, with task/split/teacher metadata and fitting results. Compare hashes against any local data archives before copying. |
| **18-claim PBS testbed** | Exact exploitability makes this valuable for future solver/value-learning diagnostics. | Representative final models, exact evaluation results, configurations and a compact saved-root/target set. For example the block-learning `final`/`final_round16` models are about3MiB each; omit the many repetitive intermediates and reconstruction caches. |
| **30-claim PBS study** | Preserves the earlier scaling/underfitting comparison and a reusable baseline. | Selected final/evaluated models (roughly7MiB each), results and settings; avoid copying every round and the full replay by default. |
| **N006 and other named5v5 references** | These appear in historical matchups and should remain reconstructible as agents. | N006's frozen `pbs_matrix_extension_20261116/model_f0006.pt`, its deployment settings/source, and any other named matrix participant not already hash-verified locally. Exclude regenerated opening banks when a saved model+recipe suffices. |
| **Research records across old experiments** | Explains why earlier approaches succeeded/failed and supports the writeups. | Missing scores, raw evaluation outcomes, fitting diagnostics, selected label/holdout datasets, manifests and source. Deduplicate against existing archives. |

The original2x2 data directory is separate from the **501MiB S6-frontier refitting backup**, which covers the later study. It is also outside the earlier G0/G50/G100/2x2_50 playable-reference backup's22-file manifest. These should not be conflated.

The17November `pbs_migration_20261117/history_verified.json` certifies a **VM-to-VM migration**, not a laptop backup. It cannot justify dropping the old studies. The new `older_backup_reconciliation.json` records this distinction and the positive hash matches; absence at an identical local pathname is only a candidate gap, since files can also be inside archives or under renamed paths.

Allow approximately **another0.5–1GiB** for a selected older-research bundle, pending a file-level manifest and deduplication. Thus the previous4–4.5GiB laptop estimate was provisional; approximately5GiB is a more appropriate planning allowance. Do not download the full old datasets/checkpoints or assume this allowance is a measured compressed total. Keep the source disk until this additional selection is resolved and verified.

### Evaluation state at this follow-up

- S6-4685:H152,2x2_50,D1,minraise2-D1 andG0 are complete; results backed up and the machine stopped with disk retained.
- S6-2580:the additionalG0 top-up is still running. At the22:45 local preview,103 of128 requested P1 residuals had completed; P2 still had its32-path pilot before its128-path top-up. Published pilot intervals must not be mistaken for the complete cohort.
- S6-2580 versus S6-4685 was discussed but has not been queued. No result exists for that direct comparison.
