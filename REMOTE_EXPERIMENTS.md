# Running experiments on rented machines

**2 December: failed volume63635990 deleted with explicit user permission.**
Vast confirms only verified volume **63649536** remains. Its stopped RTX3090
helper63649537 is retained. Other stopped rentals: A4000 62648406 (separate
Bluffy human-exploitation project, ~19GB used) and QuadroP2000 63255691
(Gradient Lens autostop test, ~1.2MB reported use; no project files in /root).
No permission to destroy these three additional instances has been given.

**2 December: user authorized final destruction after a fresh preservation recheck.**
Instances **61054688, 63261329, and 63415361 are destroyed**; Vast confirmed all
three are absent from the active rental inventory. Laptop backup hashes were
rechecked (35 files, 18,859,433,613 bytes), and the archived recovery receipts
and independent volume identity passed. Archive volume **63649536** and stopped
helper **63649537** remain retained, as does the unverified old volume63635990.
Do not restart or connect to the destroyed source IDs. Restore from the archive.
Receipts: `storage_20261202/{destruction_preflight_verified,destruction_confirmed}.json`.
This latest authorization supersedes the historical stop-only notes below.

**2 December: verified archival complete; three5090s and archive helper STOPPED, disks RETAINED. No destruction authorized pending morning review.**
Canonical archive: volume63649536, `/showdown_s6/`; old volume63635990 is NOT verified.
Laptop selected old-research archive and all evaluation records are verified.
See `docs/explainers/six_ply_archive_restore.md` and `storage_20261202/retirement_certificate.json`.


**2 December 07:10 UTC: user changed retirement instruction: STOP only, retain all disks; do NOT destroy any of the three 5090s.**
The destruction-capable controller was stopped and replaced with a stop-only version.
The user authorized an alternative storage route if the opaque Vast volume copy
cannot finish promptly. Temporary helper63649537 was requested on machine25531,
with a new350GB volume at approximately$9.33/month and helper compute about$0.30/hour.
It is solely for direct transfer/hash verification, then must also be stopped.
All original source checkpoints and policies remain retained. No new training.
Automatic read-only15-minute checks: `scripts.monitor_s6_archival_progress`;
latest output: `artifacts/six_retirement_plan_20261201/storage_20261202/quarter_hour_latest.json`.
Earlier notes permitting destruction are superseded by this instruction.

**2 December05:53 UTC: archive volume rented; S6 transfer started; source disks retained.**
New storage-only volume **63635990**,350GB,machine154065, costs$0.012962963/hour
(~$9.33/30days). No GPU was rented for storage. Selected S6 payload:
240,914,042,237bytes/1,702files; source hashes completed in116s; a small volume
round trip passed. Bulk upload destination `V.63635990:/showdown_s6/`.
Local monitor: `scripts.manage_s6_archive_roundtrip`; receipts/status in
`artifacts/six_retirement_plan_20261201/storage_20261202/`.
Do not mark source rentals disposable: full restore hashes and isolated resume
validation remain. Production63415361's evaluations are complete and backed up;
an explicit local archive hold prevents its manager from stopping it during
transfer work. Old63261329 continues2580/G100 evaluation and ordinary retained-stop
management.61054688 remains stopped. Its selected5.354GiB laptop backup is NOT
downloaded yet: selective stopped-host rsync retry awaits the user's explicit
approval requested after automatic review rejected the repository-root endpoint
base. The temporary trial SSH key2225084 was revoked. No laptop private key was
uploaded. See `docs/experiments/showdown_rank6/2026-12-02_05-30-00_archive_execution.md`.

**2 December05:16 UTC: old research retention selection prepared; no transfer/deletion.**
61054688 remains STOPPED,150GB retained disk; current storage charge$0.1111/hour.
The selected additional laptop bundle is5,748,924,837bytes (5.354GiB),46,583files.
Exact copy list: `artifacts/six_retirement_plan_20261201/61054688/copy_files_20261202.txt`;
reasons/evidence: adjacent `copy_manifest_20261202.json`. Includes four unique
C1–C5 openings,H074,original2x2labels,N006 and selected18/30testbed material.
Source hashes from17November are historical; freshly hash/verify during packing.
Study: `2026-12-02_05-15-00_old_research_retention_manifest.md`.
Local archive catalogs and website-source hashes checked without tensor loading.
No big download or new rental. Both63261329 and63415361 are running their G100_128
evaluations; existing managers still own backup/stop. Do not interrupt them.
The proposed separate350GB S6 archive volume has not been created.

**2 December 04:00 UTC: add S6-4685/G100 after G50.**
User authorized the fourth historical-gadget cell. Both GPUs were live and
scoring G50_128; the direct4685/2580 duel is complete at128/seat. On63415361,
a G100-only follow-up waits on the same exclusive queue lock; current scoring
is uninterrupted. Its local observer now requires BOTH G50/G100 at128/seat
before backup/stop. Old63261329 continues its original G50/G100 queue.
No policy, opening, matrix or sampling-method changes; disks retained.

**2 December 02:52 UTC: G50/G100 follow-up authorized for both retained S6 GPUs.**
User requested S6-4685/G50 and old-GPU S6-2580/G50,G100. Old63261329 restarted;
new63415361 finishes its direct duel first. `manage_six_gadgets --instance ID`
now owns each queue, compact backup, and STOP with disk retained. The prior
local `manage_six_duel` observer was stopped deliberately to prevent premature
shutdown; its remote evaluator is unchanged and its backup is still required.
New isolated runtime/output: `artifacts/pbs_six_gadgets_20261202`; local status
under that directory/INSTANCE. No training, new rental, or policy transfer.
Historical G assets already exist on both VMs. 32 then128 residual paths/seat,
exact prefix and fixed controls, persistent caches. Dashboard localhost18115
reads both observers. Study: `2026-12-02_02-50-00_six_ply_vs_g50_g100.md`.
Both original checkpoints and all existing scores are retained. Do not destroy.

**2 December 02:30 UTC: direct matchup RUNNING; old GPU STOPPED.**
S6-4685 vs S6-2580 passed full-file SHA256, identical-game/bank, both-seat
opening-query and real-handoff checks. Exact prefixes are saved; `duel_32`
is scoring on63415361, then extends to128 residual paths/seat. CUDA confirmed
active. The42.15GiB playable2580 export transferred in436.55s with16 verified
compressed range streams. Original checkpoints unchanged. Old63261329 stopped
02:30:17 with disk retained after backup and transferred-policy validation.
`manage_six_duel` owns compact-result backup and final stop63415361; no destroy.

**2 December 01:35 UTC: direct S6-2580 vs S6-4685 requested and being queued.**
Both G0 panels are complete (128 residual paths/seat), with verified laptop
backups. Old63261329 was found idle after the interrupted local observer.
Its average-only2580 export completed22:59 and is verified (42.147GiB; no replay).
`scripts.manage_six_duel` owns the requested direct match on63415361: restart,
transfer the playable2580 export, verify,32 then128 residual paths/seat,
back up and STOP63415361 retaining disk. Stop63261329 after transferred-policy
validation; keep both original checkpoints. No training or destruction.
Read `artifacts/pbs_six_duel_20261201/status.json` before acting.
Runtime/output is isolated under the same remote artifact-directory name.
Study: `docs/experiments/showdown_rank6/2026-12-02_01-35-00_six_ply_2580_vs_4685.md`.
The preservation/storage plan below is still a plan; no storage volume rented.

**1 December22:36 UTC: preservation audit; no transfer/deletion/rental started.**
63415361's existing manager finished the four original panels plusG0, verified
the compact laptop backup and stopped the VM at22:14, disk retained.
63261329's manager was still evaluatingG0_128; leave it to finish/verify/stop.
Read each `artifacts/pbs_six_g0_20261201/{id}/status.json` for current state.
The retirement plan is
`docs/experiments/showdown_rank6/2026-12-01_22-00-00_six_ply_retirement_and_storage_plan.md`:
~183GiB resumable4685 +~43GiB playable2580 to a proposed350GB volume;
existing reference backups stay laptop-only. No volume has been purchased.
Older63261329 expires4December16:41UTC, newer63415361 expires23December.
Do not destroy any source before a verified archive and separate authorization.
Stopped61054688 supports read-only filesystem listing through Vast execute;
`scripts/inspect_stopped_vast_files.py` works around the CLI string-result bug.
Do not parallelize execute requests on that same host: output logs can overlap.
Its four unique C1–C5 openings total~4GiB and are candidates for the incremental
laptop archive, after comparison with existing manifests. Full selected hash
manifest is still pending. Separate A4000/gradient-lens rentals are out of scope.

**1 December 20:23 UTC: G0 extension authorized for both saved averages.**
63415361 continues the original four panels, then S6-4685/G0 (32 then128
residual paths per seat). The original `finish_six_closeout` observer was
stopped; `manage_six_g0 --instance 63415361` now owns backup and shutdown,
including verification of the original four-panel results. Do not start a
second completion guard. Production training remains checkpointed/paused.

63261329 has S6-2580 on its retained disk. Restart is authorized for its G0
match but Vast currently reports resources unavailable. Its local manager
retries every5minutes for up to12h; do not rent a replacement or copy the large
checkpoint. Both snapshots use original frozen2x2 matrices, not refit branches.
Read `artifacts/pbs_six_g0_20261201/{instance}/status.json` before acting.
After each requested evaluation/verified backup, stop that VM and retain disk.
Do not destroy either. New study: `2026-12-01_20-15-00_six_ply_vs_g0.md`.
G0 assets ~3.97GB upload separately; evaluation code has an isolated runtime.

**1 December 18:40 UTC: current production PAUSED at4685; four-panel evaluation running.**
User explicitly authorized checkpointing/pause, evaluation of the current average
against H152,2x2_50,ownD1 and minraise2-D1 on **63415361**, then **STOP63415361,
retain disk** after results are verified/backed up. Do not destroy it or restart
training automatically. Old research63261329 remains stopped and retained.

Graceful checkpoint completed18:32:42 at4685 (126.49s;190,557,927,037bytes).
Average window2263–4685,2423updates; all regrets and average sums preserved.
Protected hard-linked source and exact resume command:
`/root/liars_poker/artifacts/pbs_six_closeout_20261201/source_checkpoint` and
`resume_training.sh`. Complete tensor-hash and direct-policy checks passed.
The frozen production runtime is unchanged. Evaluation runtime is isolated in
`artifacts/pbs_six_closeout_20261201/runtime`; OUT is set byPBS_SIX_FRONTIER_OUT.
Current endpoint113.150.232.222:42208. Do not overlap jobs.

Queue `scripts.queue_six_closeout`:32/seat pilots, then128/seat forH152/2x2_50/N0,
192/seat forN2; exact prefix plus sampled residuals and fixed controls. Laptop
`scripts.finish_six_closeout` verifies all1152records and compact backup, then
stops only63415361. Read `artifacts/pbs_six_closeout_20261201/finish_status.json`
before acting. Opponent upload is ongoing from verified laptop assets; no need
to restart the oldGPU. Dashboard18115 is the new evaluation;18114 retains paused
training history. Study:
`docs/experiments/showdown_rank6/2026-12-01_18-30-00_current_six_ply_closeout_evaluation.md`.

**1 December 15:17 UTC: reference matches COMPLETE; research STOPPED.**
Research **63261329** is confirmed `exited`, intended `stopped`; **disk retained**.
Do not destroy it: source2580 and playable refit2680/2780 remain on its disk.
Production **63415361 remains running, unchanged** (read-only15:04: update4251,
27.45s/update,634.6GiB free). Research dashboard18115 is offline by design.

Both requested fixed opponents scored128 residual trajectories per seat with
exact opening integration and fixed controls. Source2580 balanced win rate:
**H152 51.368% [51.048,51.688]**, **2x2_50 50.077% [49.925,50.228]**.
The source beats H152 here; no clear gain over2x2_50. These are not results for
the newer production checkpoint. The refit branch still has no established
playing-strength gain over source2580.

All512 new records, reports, interval audit and final figure downloaded and
verified before stop. New report archive839,409bytes, SHA256
`a8915b3ce0c60f5466df9f72b30321d6abf10059669bfa1d8b4234cbe2e6a054`.
Earlier501MiB research backup remains verified. Stop/backup receipts:
`artifacts/pbs_six_frontier_20261201/reference_finish_status.json` and
`reference_shutdown_backup_verified.json`. Completion guard finished; no
additional research work is queued. Full report and figure:
`docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md`.

**1 December 14:53 UTC: H152 scored; final2x2_50 top-up running, then STOP.**
Research63261329 only (84.216.160.221:40084), supervisor18913. All17 approved
opponent files (3,980,667,618 bytes) uploaded and SHA256-verified. Policy adapters
passed exact batch/individual parity. H152128/seat complete: source2580 wins
51.368% balanced[51.048,51.688]. 2x2_50 top-up to128/seat is the only remaining
GPU task. Monitor20099, remote18815/laptop18115. About88GiB free.

Laptop `scripts.finish_six_frontier_references` is actively waiting. The user
explicitly chose: finish both matchups, verify the laptop backup, **stop63261329
with disk retained**. That guard checks all512 records, source-manifest hash
and idle GPU before issuing the stop. Read its local
`artifacts/pbs_six_frontier_20261201/reference_finish_status.json` before doing
anything. Do not launch more research work or duplicate the stop observer.
Large source/playable policies remain on the retained research disk; do not
destroy it. Production63415361 remains running and unchanged.

**1 December 13:50 UTC: reference uploads and remaining matches authorized.**
The user approved both uploading H152/2x2_50 to research **63261329** and stopping
that VM with disk retained, then explicitly chose this order: **upload, finish
both matchups, verify/download results, stop**. Upload is in progress to
84.216.160.221:40084; the GPU was confirmed idle and about100GiB free. Prepared
assets total3,980,667,618 bytes. The bounded reference queue checks policy
adapters, integrates opening prefixes, then scores32 and128 residual paths per
seat against each reference. All earlier source/plan caches are reused.
Do not stop before the two panels finish and the new results are backed up.
Do not destroy it: the large source2580 and playable refit branches remain on
its disk. **Production63415361 remains untouched.** The older pending-approval
notes below are historical and superseded by these approvals.

**1 December 13:35 UTC: frontier study finished; final backup VERIFIED.**
Research **63261329**, direct **84.216.160.221:40084**, is now GPU-idle. Main
supervisor5864, follow-up8192, final scorer14730 and bounded benchmark17261 have
finished. Research dashboard PID18139 remains at remote18815 / laptop18115. Source2580
is protected and fully resumable; playable refit averages2680/2780 are saved.
The branch does not have a separate resumable regret checkpoint. About100GiB
free. Do not destroy this VM: large source/playable policies remain there.

Completed:6,411 primary labels, three full fitting arms, independent prediction
checks, a200-update refit branch, ownD1, N2 at192 paths/seat, and direct matchup
at128/seat. Direct balanced refit score50.0679% [49.9443,50.1915]; no established
playing improvement. Selected matrix reduces new-policy test RMSE5.31%.
Two-worker later-search benchmark only1.047x faster; not adopted.

Initial42.6MiB and final501MiB research backups are verified locally, including
all11,942 final archive members. Receipt:
`artifacts/pbs_six_frontier_20261201/backup/verified_final.json`.
Final archive SHA256 `70a80a8de7b2d6c31fb86ffcc0dc99c14ed640fa67d03fecd686674a0f224cf9`.
Permission to stop research63261329 while retaining its disk was requested
after verification and is pending. Do not stop/destroy it without the reply.
H152/2x2_50 panels remain blocked pending explicit asset-upload approval.
**Production63415361 was not changed**; read-only12:43 telemetry showed3956
updates,27.4s/update and636GiB free. Study log:
`docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md`.

**1 December10:33UTC: isolated +200 branch complete; evaluations running.**
Research63261329 at84.216.160.221:40084, supervisor5864, monitor9204
(18815/laptop18115). Saved playable averages2680/2780; protected source2580
unchanged. First refit-vs-source matchup49.978% balanced[49.731,50.225].
Current stage refit200_N2_32, thenN0/top-ups. Follow-up8192 waits onqueue.lock,
then253 independent prediction labels/test and128-path score top-ups, bounded
by13:45UTC. CPU publication/frontier collection8772 completed. About112GiBfree.
Production63415361 remains untouched. Opponent-upload permission remains
pending forH152/2x2_50. Do not upload those assets without the reply.

**1 December 09:05 UTC: isolated refit branch running; production untouched.**
Research63261329 at84.216.160.221:40084, supervisor5864, monitor8077
(18815 / laptop18115). Branch retains source2580 regrets and averages, advances
to2780 with the selected warm-refitted matrix bank, publishes playable policies
at2680/2780. About29s/update; no memory-pressure events. Source2580 protected.
Next: refit vs source2580, ownD1 and minraise2-D1. Follow-up8192 waits on the same
queue lock, then independently tests253 unseen PBSs and tops up evaluations
within the13:45UTC deadline. No overlapping GPU jobs. Pending opponent-upload
permission still blocks H152/2x2_50 panels; do not upload without the reply.
Selected bank, all labels and small metadata are verified on laptop (42.6MiB).

**1 December 08:25 UTC: frontier labels/fits COMPLETE; source evaluation running.**
Research63261329 only, direct84.216.160.221:40084. Supervisor5864 is topping up
source2580 N=2 to64 residual paths/seat, then N=0. All6411 labels audited;
three8k-step fitting arms completed. Selected warm augmented bank reduces
weighted validation RMSE0.252965→0.217840 (13.89%); alternatives essentially tied.
The queue next checks disk/time and launches the isolated200-update branch,
then source2580/N2/N0 evaluation. Production63415361 remains untouched.
Monitor6896, remote18815/laptop18115; about222GiB free. Source2580 is protected.
Selected M and all labels verified in a42.6MiB laptop backup under
`artifacts/pbs_six_frontier_20261201/backup`. H152/2x2_50 upload still awaits
the explicit approval requested after automatic review; do not upload without it.

**1 December 07:43 UTC: isolated frontier study progressing on63261329.**
Research direct84.216.160.221:40084; CUDA needs
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`. Label worker3978 is running
64k-edge/512-update teachers, batch16 with compiled-solver reuse; over4,100 of
6,411 labels saved. Supervisor5864 waits, then audits and fits warm augmented,
fresh-expert augmented, and warm originals-only banks for8k steps each. It tops
up source N2/N0 to64 residual paths/seat, conditionally runs a separate200-update
branch, then scores that branch against source2580, N2 and N0. **Do not overlap
GPU work.** Research dashboard18815 / laptop18115; monitor5929.

Protected source is checkpoint2580, complete averages2263–2580. Superseded2478
was removed under the user's duplicate-data cleanup permission, reclaiming
165.08GiB; about223.5GiB free. Source2580 remains fully resumable and untouched.
The branch uses a verified copy of its frozen runtime, retains regrets and
averages, and exports playable averages at+100/+200. Its queue checks validation,
disk and the13:45UTC research deadline before launching. Main production63415361
is **unchanged**; read-only dashboard check at06:25 found3165updates/~27.4s each.
H152/2x2_50 opponent uploads remain blocked pending the explicitly requested
approval. Do not run `upload_six_frontier_assets.py` without that reply.
Outputs/log: `artifacts/pbs_six_frontier_20261201` and
`docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md`.

**1 December04:12UTC: old63261329 restarted for isolated frontier study.**
Direct84.216.160.221:40084; CUDA requires
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` as in prior production. Source2580
is immutable, complete averages2263-2580. New outputs only in
`artifacts/pbs_six_frontier_20261201`. Collection32,768games/79s complete;
5,395 unique original/augmented PBSs. Fresh64k-edge/512-update labeling running.
Own-D1 pilot complete; opponent policy upload awaiting explicit approval after
automatic review rejected it. **Production63415361 untouched and still designated
main training GPU.** No old checkpoint deletion yet; about61GiB free initially.
Study/log: `docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md`.

**1 December: 1 TB migration COMPLETE; production running at2687.**
RTX5090 **63415361**, direct **113.150.232.222:42208**, PID6920, 1,000GB disk,
about239GiB cgroup RAM, $1.439/hour total. About651.5GiB free with two rolling
images. Source **63261329 is stopped/exited, disk retained**; do not destroy it
without permission. Other rentals untouched. All96 journaled updates after
checkpoint2580 were recovered through2676 and passed saved-state comparisons.
New full checkpoints2676 and2678; checkpoint2678 was independently loaded as a
playable policy and then restored into the normal worker. Training reached2687,
~27s/update, average_start2262/count425. **No regret or average reset.**
Frozen runtime `production_uniform6_1tb_20261201`; same fixed164,617,244-edge tree,
same continuation model, target8192. Average cap70GiB, proactive save/pause guard
for host/pool pressure, synchronous checkpoints every3000s, two rolling images.
Recovery explicitly replays a bounded tail (max128), never silently rolls back.
Dashboard **http://localhost:18114/** and `refresh-six-ply.ps1` use the new endpoint.
Source and destination metadata/historical files hash-verified; every original
checkpoint tensor verified during restore. Local45,783-byte verification archive
in `artifacts/pbs_uniform_six_20261129/migration_1tb_20261201/`; SHA256
`2067179d45941334bdec1f2356bd442e67a797df95680edffe4eaddf362497d6`.
Work log: `docs/experiments/showdown_rank6/2026-12-01_00-45-00_one_tb_production_migration.md`.

**30 November21:02UTC: production resumed with directly playable full averages.**
63261329, direct84.216.160.221:40084, PID25793, frozen runtime
`production_uniform6_online_average_20261130_v2`. Healthy at update2266,
average_start2262/count4, ~27–28s/update. Target8192, same fixed uniform-six
+9,999,998selected edges, same regrets/counters/continuation model. Linear
average weights restarted1,2,… and are preserved across recovery.
Complete checkpoint2264 (`update_00002264_1796072034257831165`) includes all
real and latent average sums; direct CPU reader verified, no CFR replay.
Full checkpoint recovery has completed and training advanced afterward.
Save144.31s/145.97GiB payload; averages23.79GiB currently, ~120.6GiB disk free.
Two rolling images, synchronous saves every3000s. First migration hit delayed
free-space accounting after rotation; fixed with a bounded30s accounting wait,
not a weaker capacity guard. Original2262 remained safe throughout.
Dashboard **http://localhost:18114/**, remote18814, shows averaging window and
average storage; CPU first-response audit refreshed through2266 (parity1.07e-7pp).
No other GPU job is running. Original61054688 remains stopped/retained.
Details: `docs/experiments/showdown_rank6/2026-11-30_19-50-00_full_tree_online_averaging.md`.

**30 November20:45UTC: full-tree averaging migration in progress.**
63261329, direct84.216.160.221:40084, production safely paused at update2262
and restored into new frozen runtime `production_uniform6_online_average_20261130`,
PID25281. Regrets/counters/topology retained; full-tree linear averages restart
with weight1 after2262. A bounded two-update migration will save and pause at2264;
the agent will verify the full checkpoint and then resume to8192. Do not launch
another GPU job. New averages are exact sparse float32, including latent leaves.
Final warmed benchmark27.25s versus23.03s control; small dense/reference and
SIGKILL/restart checks passed. Old runtime and original stopped61054688 unchanged.
Dashboard18114 now explains the average window and stored-average memory.
Work log: `docs/experiments/showdown_rank6/2026-11-30_19-50-00_full_tree_online_averaging.md`.

**30 November19:33UTC: chart refresh and averaging-storage clarification.**
63261329/PID404 remains running unchanged, update2226, ~23.4s/update,
~147GiB free. CPU trace audit3.55s, root average parity1.05e-6pp;
new plotting inputs downloaded and SHA256 verified. Charts in fixed-six
production MD refreshed through2226; publication2048 verified present.
All six-ply and selected-extension regrets are retained. Only the upper/early
first-four-ply strategy sums are retained online; deeper historical averages
require trace replay. Discussed preserving regrets and starting a new fully
stored averaging window, but **no averaging reset, training patch, pause or
GPU workload was performed**. A full online averaging/storage implementation
and recovery tests are still required before adopting that option.

**30 November18:00UTC: read-only dynamics audit and dashboard expanded.**
Production63261329/PID404 continues unchanged around2,000 updates. CPU audit
of1,986 saved trace records took3.17s; reconstructed opening averages match
telemetry within1.32e-6 percentage points. Added live high-card/pair rank charts
and saved P2 first-response chart through1,986 to18114; monitor alone restarted.
Browser interaction checks passed. Publications256/512/1024 verified present.
Deep played averages still require partition materialization on cache miss;
that evaluation cost is separate from direct training recovery. No new eval
or other GPU work launched. Findings appended to fixed-production experiment MD.

**30 November16:00UTC: fixed-six production review, healthy and unchanged.**
63261329/PID404 has completed about1,700/8,192 updates,23.38s/update without
gradual slowdown.14 successful full images; latest protected update1626,
save68.94s.147.75GiB free with both rolling image slots established; no OOM
events. Played-average opening~12.68%high/86.92%pair; current~9.5%high/90.35%pair.
No new strength evaluation yet. CPU-only root inspection and local graphs
added to the fixed-production experiment MD. No settings changed, no average
reset, no new GPU work. Original61054688 still stopped/retained.

**30 November04:36UTC: PRODUCTION RUNNING on replacement5090.**
User approved main training.63261329, direct84.216.160.221:40084, PID404,
tag`production_uniform6_fixed10m_20261130`, frozen runtime of the same name.
Saved uniform-six+9,999,998extra-edge topology loaded at update0;44,553 selected
nodes;164,617,244 total public edges. **No growth selection or selection updates.**
Fresh regrets/averages; target8192updates. Direct CALL and validated settings,
host170GiB/pool192GiB, maxbatch64/target1.2M. Saves after2 then every3000s;
rollback recovery. First production save completed in111s; update6 completed
at04:41:29,23.4s/update, no OOM events. Do not overlap GPU work or change the
frozen runtime. Root checkout monitor changes are separate.
Dashboard remote18814, laptop **http://localhost:18114/** via hidden reconnecting
`scripts/tunnel_uniform_six.ps1` (new endpoint). All six categories including
full houses/quads, current/average selector, zoom, update/time axes and checkpoints.
Run folder contains`launch.json`,`worker.log`,`training.jsonl`,`restart/LATEST.json`.
Exact source archive SHA`a4dbb8817da259a5eb38889c404eb8ffedf121d4ace98441abc53a4aa57abb61`.
Original61054688 remains stopped at577, retained. New log:
`docs/experiments/showdown_rank6/2026-11-30_04-40-00_fixed_six_ply_production.md`.

**30 November04:30UTC: approved test-image cleanup complete.**
On63261329, removed only `checkpoint_cycle_full_v1/restart` and
`checkpoint_cycle_full_v2/restart` after verifying the archived evidence and
that no solver was running. Reclaimed242.8GiB;397.6GiB free. All logs and
reference comparisons retained. Receipt downloaded to the checkpoint-cycle
results folder. Replacement remains running and idle, as requested; original
61054688 remains stopped. Production has not launched. Planned checkpoints
are synchronous (pause updates, save, continue same process), not asynchronous.

**30 November: replacement5090 kept running at user request for production.**
The bounded test stop was reversed with `start instance63261329`; Vast reports
running and SSH confirms idle RTX5090, no solver process. User wants this rental
kept ready for the main run. Original61054688 remains exited, disk retained.
Runner now exposes `--pool-gib192 --host-gib170`, matching the passed full test.
Deletion permission requested for the two disposable full-test checkpoint
directories (~240GiB), required to make room for production's rolling images.
No main training launch yet. Do not stop63261329 as a completed benchmark again.

**30 November04:25UTC: full5090 recovery cycle PASSED; original paused/stopped.**
Original **61054688** paused cleanly at committed update577 (321 final updates),
then was stopped with explicit user permission and verified `exited`. Disk and
saved journal retained; its old recovery still requires replay.
Replacement **63261329** completed `checkpoint_cycle_full_v2`:120.34GiB image,
68.84s save,81.39s restore,42.34s first resumed update, zero difference in
checked values. All upper/early state plus257 decoded samples/frame compared;
small test compares every value. Failure/corruption/immutable-journal gates
also passed.25 small evidence files downloaded/hash-verified under
`artifacts/pbs_uniform_six_20261129/hardware_results/63261329/checkpoint_cycle/`.
The bounded test is complete; replacement stop requested after verification,
disk retained. No production launch. Planned saves every3000s, rollback default.
Before production, account for two test images currently using~240GiB; do not
delete artifacts without permission. Production also needs the validated192GiB
host-pool budget (full test sets it explicitly), not the smaller historical pool.

**30 November: selected5090 recreated with400GB; checkpoint crash test running.**
With explicit user approval, benchmark63232151 was destroyed after re-verifying
its laptop archives. Same physical host101691, replacement **63261329**,
direct **84.216.160.221:40084**, RTX5090,400GB,$1.15556/hour. Original61054688
unchanged. CUDA works with`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.
Small SIGKILL/rollback test passed exactly: checkpoint2, advance/grow to5,
fresh-process rollback2, reproduce3 with zero numerical difference.
Full uniform-six+10M test is now running as
`scripts.check_pbs_checkpoint_cycle --tag checkpoint_cycle_full_v2 --full`.
Logs`/root/checkpoint_remaining_checks.log` and the tag's`prepare.log`/`restore.log`.
V1 saved correctly but its verification sampler used float32 indices and failed;
V2 uses exact integer indices. V2 saved120.34GiB in68.84s and completed the
uninterrupted next update in24.63s; fresh-process restore is in progress.
Do not overlap GPU work. No long production launch yet. The immutable-journal
gate passed with zero numerical difference and preserved published hard links.
The serial queue runs remaining failure guards and archives small results.
Planned production flag:
`--checkpoint-seconds 3000 --checkpoint-recovery rollback --fast-calls`.
Log:`docs/experiments/showdown_rank6/2026-11-30_04-00-00_5090_checkpoint_crash_cycle.md`.

**30 November03:41UTC: second5090 kernel comparison complete.**
On63232151, matched baseline24.592s -> direct CALL23.301s; repeated23.285s.
Two asynchronous write buffers reach23.102s but leave only1.34GiB free versus
4.21GiB; recommend direct CALL with synchronous writes for production initially.
Both numerical gates passed exactly (128 updates x3 real246-hand positions and
14-update recapture/state check).36 evidence files downloaded and hash-verified
under`artifacts/pbs_uniform_six_20261129/hardware_results/63232151/kernel_port/`.
The bounded benchmark ended;63232151 is verified stopped, disk/caches
retained. No production launch yet. User selected this5090; next deployment
needs the approved hourly direct checkpoint/rollback path and larger disk
(current50GB cannot hold122GiB state images). Default image CUDA error804 is
fixed for launches by`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.
H10063250496 destroyed and verified absent; original5090 untouched.

**30 November: second5090 selected; short kernel portability benchmark.**
User chose second5090 **63232151**, direct **84.216.160.221:40007**, and requested
a quick old/new kernel comparison before proceeding. It is restarted; no
production run yet. `scripts.queue_pbs_5090_kernels` runs numerical gates then
the same full uniform-six+10M tree with old/direct CALL indexing and two write
buffers, including repeated controls. Logs `/root/5090_kernel_queue.log` and
`/root/5090_kernel_worker.log`, tag `second5090_kernel_v1`. Use
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`: the image's default CUDA compat
library gives error804 after restart; the host library passed CUDA smoke.
The seven-file patch SHA256 is
`5057fe4d37e9ab49d729dfd43e3cd50a3d529df4a322988ad62d04b90b90d724`.
Host limit~239GiB, GPU31.36GiB,400W. Do not launch overlapping GPU work.
H100 tuning instance **63250496** was explicitly authorised for destruction,
destroyed and verified absent after rechecking the laptop evidence archive.
Older benchmarkH10063234042 remains stopped; unrelated63240003 untouched.
Original5090 untouched. Log:
`docs/experiments/showdown_rank6/2026-11-30_03-30-00_second5090_kernel_port.md`.

**30 November 03:13 UTC: H100 tuning complete, results verified, rental stopped.**
Temporary H100 **63250496** is verified `exited`; disk retained. The final
matched full-tree median improved from19.093s to **15.967s/update** with direct
CALL indexing, resident child pages,20GiB compressed parent residency and two
write buffers. The direct CALL change passed128 alternating updates at each
of three real246-hand positions with zero measured value/regret difference.
Second5090 remains the cost recommendation:24.575s at$0.9611/h gives$6.56 per
1,000 updates; optimizedH100 at$1.7472/h gives$7.75 (18.1%more,1.54x faster).
All143 small evidence files are verified in the laptop archive
`artifacts/pbs_uniform_six_20261129/hardware_results/63250496/h100-optimization-results.tar.gz`
(169,636bytes, SHA256`b33ca3d54a9889593df2618002be2b6ed99d8d4aec3757aac17f0df3e998217c`).
No production launch or change to the original5090. Second5090 still stopped;
discuss production first. Direct CALL optimization is portable but not yet
benchmarked there. GPU-resident state still needs checkpoint flush integration.

**30 November 03:05 UTC: final bounded H100 decision benchmark running.**
Instance **63250496**, direct **66.189.182.26:52633**, worker PID12341,
`scripts.benchmark_pbs_h100 --tag h100_full_tuned_v2 --control`; orchestrator
PID12340, `scripts.queue_pbs_h100_decision`. Logs `/root/h100_decision.log`
and `/root/h100_decision_queue.log`. This replaces the completed transport/
compute sweeps and failed v1 recapture test below. Original1.2M partitioning,
full uniform-six +10M tree. Baseline~19.1s; resident child pages~18.0s.
Final test compares direct CALL gather/scatter kernels with the old path,
then combines resident children and compressed parents. Recapture pool fix
passed exact14-update gate. Do not overlap GPU work. Collect/verify small
results and stop this temporary rental when finished. Second5090 remains
stopped; fresh production still requires discussion.

**30 November: H100 optimization authorised and starting.** Retained H100
63234042 could not start; its pending restart was cancelled. Temporary H100
**63250496**, direct **66.189.182.26:52633**, $1.7472/hour,50GB disk,
~242GiB measured host-RAM limit, runs bounded numerical and whole-update speed
tests. PID1403 is `benchmark_pbs_h100 --tag h100_transport_v1 --transport`, log
`/root/h100_transport.log`. A serial queue waits for it, then runs the compute
sweep (`/root/h100_compute.log`). A second waiting orchestrator runs numerical
gates and the matched1.2M-partition whole-tree tuning afterward
(`/root/h100_finalize.log`, `/root/h100_full_tuned.log`). It is expected for
these queue logs to be empty while waiting. Do not run overlapping GPU tests.
Repo `/root/liars_poker`, Python `/venv/main/bin/python`.
Do not launch duplicate GPU work. Original5090 remains untouched; no second5090
production launch. New log:
`docs/experiments/showdown_rank6/2026-11-30_02-15-00_h100_optimization.md`.

**30 November: user retired the tested replacement PRO 6000.** Instance
**63244164** was destroyed with explicit permission and verified absent.
Its benchmark archive and results remain verified on the laptop. The earlier
empty same-host replacement63243802 is still stopped; it was not the tested
replacement named in this action. The second5090 and benchmark H100 remain
stopped. User is discussing further H100 optimisation; no new benchmark or
production run was launched in this turn. Original5090 remains running.

**User decision following the 30 November restart tests:** use approximately
hourly full-state checkpoints. After a crash, restart at the latest completed
image and accept the loss of later work; do not replay the intervening tail by
default. Solver state and its trace/growth prefix must roll back together. This
is approved for the next deployment, not yet installed in the original frozen
runtime. The experimental direct-recovery code currently implements bounded
tail replay; add/test explicit rollback before using this new default. Starting
a fresh production run on the second5090 still requires discussion.

**30 November 01:51 UTC: full direct restart PASSED; benchmark collected.**
On replacement PRO 6000 **63244164**, the122.42GiB image loaded/verified in
174.79s. First resumed update took53.82s including lazy setup; following updates
21.16s/21.21s. Total272.82s including comparison; upper-state error zero, early
averages pass. This is a fresh Python process with existing compiled caches,
not VM provisioning. Save cost194.48s, added training delay173.02s. Hourly
saves therefore look practical (~5% overhead), but are not yet deployed.
Small results archive7,259,233bytes is downloaded and verified locally:
`artifacts/pbs_uniform_six_20261129/hardware_results/63244164/results.tar.gz`,
SHA256`3d0fc30aa73310dd8f256df2d172303418b4319729ec0b6250968072bec2a826`.
Benchmark is finished and63244164 is verified stopped; disk retained. Original
5090 recovery and second5090 remain unchanged. Discuss fresh production first.

**30 November 01:47 UTC: fresh-process direct checkpoint restart test.**
Replacement PRO 6000 **63244164**, direct **14.136.19.62:20140**, runs
PID10599: `scripts.benchmark_pbs_direct_checkpoint --restore replacement_pro_checkpoint_v1`.
Log `/root/direct_restore_full.log`. The preceding full benchmark completed:
21.354s/update with host state; about20.57s with48GiB resident GPU state.
The122.42GiB direct image took194.48s to write and added173.02s wall time.
Extended small GPU correctness/failure gates passed exactly, including growth
after a checkpoint and arithmetic-configuration rejection. Actual full-size
load plus first continued-update timing is now being measured; do not confuse
the194s write with restart time. User suggested hourly saves, a reasonable
candidate. No new production run or production checkpoint setting is enabled.
Collect and verify small results, then stop this temporary rental after tests.

Original5090 **61054688** / PID74413 remains untouched. At01:46 it was replaying
partition41/165, update416/432, after2h51; still no new training updates.
Second5090 remains stopped; starting it fresh still requires discussion.

**30 November 01:22 UTC: replacement PRO 6000 running storage/throughput tests.**
User explicitly authorised destroying faulty PRO 6000 **63232169**; it is
destroyed, with diagnostics retained locally. Distinct-host replacement
**63244164**, direct **14.136.19.62:20140**, $1.5963/hour, 350GB disk,
600W PRO 6000 WS, about235GiB container RAM, runs PID6172:
`scripts.benchmark_pbs_pipeline_full --tag replacement_pro_checkpoint_v1`.
Log `/root/pro_checkpoint_full.log`. This bounded test measures six full10M
updates, asynchronous direct-state checkpoint overhead, then GPU-resident state.
The new direct-checkpoint small numerical/failure gate passed. Full-size write
and fresh-process restore still need measurement. Do not launch concurrent GPU
work there; stop the temporary rental after the tests and verified collection.

H100 **63234042** is stopped, results downloaded and hash-verified. Full-update
medians17.764s/grown and18.998s/full10M. Its resident-state follow-up did not run.
Accidental replacement **63243802** resolved to the original faulty physical
host and was stopped before benchmarking; its empty disk remains. The retained
second5090 **63232151** is stopped. User requires discussion before any new
production run on it. Its50GB disk is insufficient for direct state checkpoints.

Original5090 **61054688** / PID74413 remains untouched, recovering432 updates
from its frozen runtime. At01:15 it had completed36/165 partitions; no new CFR
updates yet. Dashboard18114. Leave A4000 **62648406** and unrelated H100
**63240003** alone. Current log:
`docs/experiments/showdown_rank6/2026-11-30_01-00-00_direct_restart_checkpoints_and_replacement_gpu.md`.

**30 November 00:42 UTC: H100 full-update benchmark running; original recovery untouched.**
H10063234042/direct66.189.182.26:53613: coordinator1999, child2069,
`scripts.run_uniform_six_hardware_benchmark`, remote log`/root/hardware_benchmark.log`.
Local coordinator`python -m scripts.collect_uniform_six_hardware_benchmark --instances 63234042`
will collect/verify its results and stop this temporary rental. Do not launch
another GPU task there. It runs both matched six-update topologies, then the
opt-in48GiB resident-state probe with a small parity gate and host-state control.
No full-update H100 result yet. The preceding actual-trace recovery test passed
compact batching exactly (last160 updates124.976->67.705s), but its experimental
graph mode failed numerical parity and must not be deployed. Logs/results are
downloaded to`artifacts/pbs_uniform_six_20261129/hardware_results/h100_recovery_p17.*`.
Original61054688/PID74413 remains recovering432; at00:35 it was processing the
26th of165 partitions,97%GPU. No restart, patch or loss of reconstructed RAM.
The second5090 and faulty-clockPRO6000 remain stopped. Other users' GPUs untouched.

**30 November00:33 UTC: recovery still at saved432; H100 now testing with explicit upload approval.**
Original5090 **61054688**, direct154.64.230.67:20579, PID74413 continues
the frozen v4 recovery. It has NOT resumed new CFR updates yet. About24/165
partitions were complete at00:28; local bounded tests have ended and further
tests are on H100. Do not restart or discard the original RAM state without
a measured net recovery benefit. Dashboard remains localhost18114.

H100 **63234042**, direct66.189.182.26:53613, is running a bounded full-size
replay comparison (`/tmp/recovery_full17.log`). The user explicitly approved
uploading solver/benchmark code and required test inputs to this H100 and
PRO6000 **63232169**. That supersedes the earlier pending-upload block below.
Stop temporary benchmarks when finished; no destruction is authorised here.
PRO6000 is stopped: its memory remained at405MHz under98–100% load (max14001),
and the host denied a normal memory-clock reset. Diagnostics are downloaded.
Second5090 **63232151** remains stopped/unavailable. Leave A4000 **62648406**
and the newly listed `gradient-lens-h100-20261130` **63240003** alone; neither
belongs to this task.

Experimental compact replay, composite replay graphs and exact packed GPU
child-state code are in the working tree, NOT the production frozen runtime.
Small parity checks passed; no production speedup has yet been established.
Current findings: `docs/experiments/showdown_rank6/2026-11-30_00-00-00_recovery_rescue_and_gpu_tuning.md`.

**29 November23:36 UTC: production recovering432; dashboard restored; benchmark rentals stopped.**
Original research5090 **61054688**, direct154.64.230.67:20579, remains running.
Production **PID74413**, immutable `production_uniform6_10m_speed_v4`, is
replaying432 saved updates (16 growth stages,176 final-tree averaging updates).
It reached partition12/165 at23:33UTC. Recovery is much slower than the earlier
50–60-minute estimate; do not mistake replay counters for new training updates.
It automatically resumes the same10M-extra /8192-final-update schedule. Do not
launch another writer or the old evaluation queues.

The previous run failed when growing a prefetch buffer while its old buffer
and views were still alive. v4 only fixes this allocation lifetime; small GPU
parity checks passed. Runtime archive3,184,133bytes is downloaded and verified:
`60cb7db50e4bd2eb6b7af68dc0ef5b0b1d78b3488e1d0a300a894df2b74f4d69`.
Local path: `artifacts/pbs_uniform_six_20261129/pipeline_results/`.

Dashboard **http://localhost:18114** -> remote18814. Remote serverPID48844
remained healthy; local tunnel was down. Hidden reconnect helperPID24928 runs
`scripts/tunnel_uniform_six.ps1`. UI now labels partition replay explicitly.

Vast confirmed benchmark instances **63232151**, **63232169**, **63234042**
all `exited` at23:34UTC. Disks retained, no destruction. Leave A4000 **62648406**
alone (another task). Replacement5090 achieved23.46s/24.57s on the two matched
trees versus26.39s/34.65s here, but was more expensive per update. Exact trace,
upper-state and165-policy-page parity passed on both. PRO6000 timed out; its
partial outputs are downloaded and verified. H100 was stopped before testing:
automatic review requires explicit permission for the checked40MB source/game
benchmark bundle upload; the asynchronous question is pending. Do not retry
that upload without the answer. Its last direct endpoint was66.189.182.26:53613;
re-query Vast after a restart. Experimental GPU-resident state code exists
locally but is NOT deployed in production and has no measured gain yet.

Full findings and opening-behaviour graph:
`docs/experiments/showdown_rank6/2026-11-29_22-45-00_gpu_benchmarks_and_uniform_six_opening.md`.
Benchmark receipts: `artifacts/pbs_uniform_six_20261129/hardware_results/`.
About8.4GiB disk free; no experiment artifacts deleted in this task.

**29 November 19:14 UTC: merged-child speed_v3 deployed; recovering saved182 updates.**
Research5090 **61054688**, direct154.64.230.67:20579. Production
`production_uniform6_10m_v1` runs as **PID70658** from immutable runtime
`artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_10m_speed_v3/`.
It preserves182committed updates /11growth stages /6.875M extra edges and is
reconstructing partitions before continuing the same10M /8192final-update run.
Do not launch another writer or old evaluation queue. Monitor remains18114→18814.

Matched fresh-state grown-tree benchmark:43.81→26.39s/update. Separate full10M
capacity tree:34.65s warmed median; passed six updates,123.2GiB peak stored host
state. Sub20s has not been achieved. Enabled: cached exact selected-path
probabilities, coalesced child pages, GPU early averages, fused fixed12 packing,
CF-only traversal and merged global child batches. Future child updates use
`fixed_tf32x3_v1`; the trace records kernel history, preserving legacy arithmetic
for old updates during recovery and policy materialization. All six full trace
records and165early policy pages matched the grouped fixed-kernel reference
exactly; mixed-kernel restart checks passed. Paired parent compression and
prefetch-stream decompression are disabled because whole-update timing worsened
or did not improve. Do not enable unvalidated old global cuBLAS merging.

Source archive3,184,752bytes downloaded and SHA256-verified on laptop:
`a8f6e5f85b47bdcc6afeb0c63a228567121380284cfff332598d932fb793b82b`.
Local receipts/archive: `artifacts/pbs_uniform_six_20261129/pipeline_results/`.
Decision: `docs/data/pbs_uniform_six_pipeline_20261129.json`; full log:
`docs/experiments/showdown_rank6/2026-11-29_16-25-00_uniform_six_pipeline_speed.md`.
About9GiB disk free; no historical artifact deletion, rental or destruction.
Recovery was advancing at19:16UTC. Actual trained-state update timing will
only be available after that replay finishes (historically50–60minutes).

**29 November 16:59 UTC: production paused at committed update182 for further speed work.**
Same research5090 **61054688**, direct154.64.230.67:20579. PID56557 has exited
cleanly; production trace and frozen speed_v2 runtime are preserved. Do not
start another production writer or old evaluation queue. Isolated full-tree
benchmarks use `pipeline_*` tags in `artifacts/pbs_uniform_six_20261129/`.
Current benchmark `pipeline_grown_reference_v1` uses the saved6.875M-edge
extension topology with fresh state, solely for timing/numerical comparison.
New speed log: `docs/experiments/showdown_rank6/2026-11-29_16-25-00_uniform_six_pipeline_speed.md`.
Dashboard remains localhost18114. No historical artifacts deleted.

**29 November 15:09 UTC: faster uniform-six runtime deployed; recovering update160.**
Same research5090 **61054688**, direct154.64.230.67:20579. Production
`production_uniform6_10m_v1` runs as **PID56557**, launched15:06UTC, from frozen
`artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_10m_speed_v2/`.
It is reconstructing the preserved160 updates /9 growth stages /5.625M extra
edges before continuing the same8192-final-update schedule. Recovery had passed
3/165partitions at15:08UTC; it is real replay work, not a fast checkpoint load.
The old runtime and launch receipt remain. No completed update was discarded.
Matched uniform-six updates improved35.91s to25.28s, with identical recorded
strategies and upper state. Enabled: lossless split packing, reused compression
output, shared quantizer scratch, bulk child support, fewer fences, faster
read-only leaf contractions, and raw child packing where the host guard permits.
Separate-stream D2H and direct pinned policy-average storage were slower in full
tests and remain disabled. The grown production update rate is not measured yet.
Use `scripts.control_pbs_six status/pause/resume`; its receipt now points at the
new frozen runtime. Do not launch old matchup queues over production.
Dashboard remains **localhost:18114**. Research record:
`docs/experiments/showdown_rank6/2026-11-29_13-55-00_uniform_six_speed_followup.md`.
Receipt: `docs/data/pbs_uniform_six_speed_20261129.json`. The3,157,200-byte runtime
archive is on the laptop and SHA256-verified (`25031b1f...0666d51`).
No historical artifacts or rental instances were deleted during this follow-up.

**29 November 10:55 UTC: uniform-six production launched and committing updates.**
Existing research RTX5090 **61054688** only; direct154.64.230.67:20579 unchanged.
Production PID **48691**, launched10:51UTC from the verified immutable runtime
`artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_10m_v1/`.
Worker/log/trace: `artifacts/pbs_uniform_six_20261129/production_uniform6_10m_v1/`.
Uniform6 =154,617,246real edges; target10M extra over16growth stages,16selection
updates/stage,8192final updates. Frozen2x2_50 matrix bank,50/25/25 current
reach/deviation selection, full alternating updates, fixed12 stored regrets and
float32 computation. Played averages restart after growth; commit to frontier,
then G50 later solves. Early final-stage publications256/512/1024/2048/4096/8192.

All full-size gates passed:20global updates with10M expansion; complete recovery
of165partitions; both-seat played-policy handoffs; bounded graph cache/padding
and conditional-value/average-policy comparisons. Stress steady updates60–63s
before the final bounded-padding change; production's16growth stages may change
timing. Full8192target is multi-day. First production update169.25s including
initial compilation,116.05GiB stored state,14.64GiB disk free; it is advancing.
**Do not resume the paused old matchup queues over this job.**

Dashboard **http://localhost:18114** → remote18814. Status/pause/resume helper:
`/venv/main/bin/python -m scripts.control_pbs_six status` (or`pause`/`resume`).
It uses the saved recipe/frozen source and refuses a duplicate writer. Restart
reconstructs large state; it is expensive. Do not imply a fast full-state load.
Runtime archive3,139,053bytes copied to laptop and hash-verified:
`060b461cf29889d8d12f6fc7efa6685751e476be697779e92bd6924293d050c5`.
Validation receipt: `docs/data/pbs_uniform_six_engineering_20261129.json`.
Full experiment write-up remains linked below. No historical artifacts deleted,
no new VM rented, and no VM stopped or destroyed during this engineering task.

**29 November 10:33 UTC: uniform-six engineering on current research GPU.**
User authorized autonomous engineering and eventual larger training on the
existing RTX5090 **61054688**, direct **154.64.230.67:20579**, interpreter
`/venv/main/bin/python`, repository `/root/liars_poker`. The old 2x2_50/G0/G50
matchups are paused, with scores retained. Do not resume them over this work.
No historical artifacts or rental instances were deleted during this task.

Full stress solve: **154,617,246 uniform-six real edges + 9,999,998 selected
edges**, frozen 2x2_50 bank, fixed12 storage/float32 arithmetic, 16 committed
global updates. After fixing duplicate restart workspaces, all **165/165
partitions** recovered successfully; four continuation updates and both-seat
handoff gates are now running under `scripts.queue_pbs_six_ready` (owner45926).
`scripts.launch_pbs_six_production --wait` (46337) is gated on their success;
it has not yet launched production at the time of this entry. Check actual
processes/status before changing anything. Earlier failed recovery logs remain.

Dashboard **localhost:18114** forwards remote18814 (`scripts.monitor_pbs_six`).
Research record:
`docs/experiments/showdown_rank6/2026-11-29_04-20-00_uniform_six_ply_engineering.md`.
Run artifacts: `artifacts/pbs_uniform_six_20261129/`. Portable16-update policy
bundle downloaded and independently verified on the laptop:206,472,361 bytes,
172 member hashes; `full_size_playable_smoke.tar.verified.json`. Deep pages use
bounded cached reconstruction, so compact checkpoints do **not** imply a cheap
restart. Production's planned8192final updates will be a multi-day solve.

**29 November 03:42 UTC: GPU A retired after verified laptop backup.**
With explicit user permission, destroyed ONLY instance **55757575**. Live Vast
inventory confirms it is absent. Its selected policies/models and research
records remain in the fully verified laptop backup documented below. Old
unarchived replay buffers, training states and intermediate artifacts were
intentionally relinquished. Receipt:
`artifacts/vast_rental_review_20261129/after_gpu_A_destruction.json`.
Current research **61054688 remains running**; separate A4000 **62648406 remains
stopped**. Neither instance was modified. Do not attempt to restart or SSH into
55757575; it no longer exists.

**29 November 03:32 UTC: GPU A compact backup downloaded and fully verified.**
Temporarily started only 55757575 for the authorized backup. It accepted direct
SSH at 175.155.64.241:19239; no old experiment resumed. Preserved original
5v3@31000 and 3v5@30500/31000 policy exports, 28 selected research models,
1,455 text records (including all five large hybrid training logs), and 990
source/configuration files. Archive contains 2,485 files / 3,212,106,381 raw
bytes, compressed to **1,421,763,266 bytes (1.324 GiB)**. Laptop destination:
`artifacts/gpu_A_backup_20261129/`; see `README.txt`, `manifest.json` and
`verified.json`. Entire archive SHA-256 and every decompressed member hash/size
passed independently on the VM and laptop. SHA-256:
`2a03a39a48a192ac3a2a6bd6b86d6df405340d7eb109a5dbb64f2a9f3eb9ed09`.
Laptop verification completed 03:31:48 UTC, with 20.25 GiB free. Bounded four
SSH read streams improved transfer from about 1 to 5 MiB/s; observed laptop
worker memory was about 54 MiB. Backup utility: `scripts/backup_gpu_a_20261129.py`.
This is a policy/model/record backup, not exact old training resumption; replay
buffers, optimizer states and unselected intermediate artifacts were omitted
as agreed. Existing 3v4/4v3 and H152 backups remain separately documented below.
GPU A's stop is confirmed **actual `exited`, intended `stopped`**, disk retained;
receipt: `artifacts/vast_rental_review_20261129/after_gpu_A_backup.json`.
No source artifacts deleted and no instance destroyed. Current research VM
61054688 was untouched and remains running. Separate A4000 lifecycle untouched.

**29 November: GPU A temporary inspection succeeded after authorized start.**
User approved briefly starting55757575 and stopping it again afterward. It
became running and immediately accepted SSH at the SAME175.155.64.241:19239
endpoint. No old Python experiment resumed. Disk34GiB used/86.54GiB free;
artifact physical allocation32.01GiB. Full filename/size inventory saved locally
as`artifacts/vast_rental_review_20261129/gpu_A_inventory.json`.
All six original3v4@22500/4v3@34000 policy components hash-match the laptop;
receipt`local_34_43_verified.json`. Remaining preservation proposal includes
5v3@31000,3v5@30500/31000,21strong-A models plus selected earlier research
models,1,450small record files and source. Read-only per-file zstd-level3 sizing
measured2,513,772,314raw bytes ->1,295,800,387compressed bytes (~1.207GiB),
excluding archive framing. Manifest/hashes:`gpu_A_proposed_preservation.json`.
No archive was created, no large data transferred, no files deleted. Stop was
confirmed02:57:34UTC (`exited`/`stopped`); final state receipt:
`after_gpu_A_inspection.json`. Lean alternative (one3v5 policy and five selected
research models, same logs/source) measures684,206,481compressed bytes (~0.637GiB).
Current5v5 research61054688 was not changed and remains running. SeparateA4000
62648406 was not changed by this work; final inventory independently shows
`running`/intended`stopped`, whereas the earlier check had intended`running`.
Do not override that other project's stop request.

**29 November02:48UTC: two obsolete rentals retired; GPU A access rechecked.**
Following explicit user authorization, destroyed ONLY61053833 (unused rejected
replacement) and58333403 (old B, fully migrated). Live Vast inventory confirms
both absent. Remaining:55757575 stopped with disk retained,61054688 running
current5v5 research,62648406 running separate A4000 work. Neither running VM's
experiment was changed. Receipt:`artifacts/vast_rental_review_20261129/after_retirement.json`.

GPU A's current direct175.155.64.241:19239 and proxyssh7.vast.ai:39150 both refuse
connections. Rechecked escalated Windows OpenSSH with`-F NUL`/explicitarena_key,
independent Python sockets, AND Linux socket probes from the current VM. All
fail before SSH authentication; Linux returnsECONNREFUSED for both endpoints.
This is not a missing-key/sandbox/local-SSH-configuration issue. No restart or
deletion of A was performed. Its stopped disk remains retained; inventory of
remaining original5v3/3v5 policies and later A models still needs data access.
Probe scripts/JSONL receipts are in the same local audit folder; no probe code
or private keys were copied onto a remote disk.

**29 November: read-only rental/preservation review.**
Five retained instances verified through Vast. Current research61054688 remains
running at100%GPU; no job or rental changes. FormerA55757575 andB58333403 are
stopped, as is unused replacement61053833 (actual `created`, intended `stopped`).
Separate active A4000 **62648406**, label`bluffy18-human-exploitation-20261126`,
runs`frontier_queue.py`/`frontier18.py` in`/root/beating_fixed_data`; do not treat
it as an idle 5v5 research rental. Direct endpoint185.201.68.112:43230 verified.

B's17November full migration verified42,867 files. Today's destination
existence/size audit:42,833 unchanged sizes,32 updated files,2 absent archive
bundles already present in verified laptop backups (parked Showdown and meta).
This was not a new full-content hash pass. Unused61053833 never held research.
A's stopped disk is not SSH-accessible; it was not restarted. H152 plus its
resume checkpoint and A011 are local. Original3v4@22500/4v3@34000 policy
components are also local in`artifacts/showdown_web_20261030/src/`. For5v3@31000
and3v5@30500/31000, only quantized web exports were identified locally; preserve
originals before retiring A, plus selected later A research models/logs. Optional
resume states for A's four asymmetric games total5.467GiB in the12November
inventory, beyond policy exports. Laptop free2.35GiB: do not start bulk copies.
Quoted stopped-storage rates:A$0.031111/h,B$0.027778/h,unused$0.027778/h.
No deletion, restart, stop, destruction or large transfer authorized/performed
in this review. Evidence:`artifacts/vast_rental_review_20261129/`.

**29 November: reference preservation, opening diagnostic and retrospective.**
Same VM61054688/direct154.64.230.67:20579. G0/G50 matchup owner12806/worker12808
was paused for exact frozen-prefix opening-action integration. Diagnostic complete:
`artifacts/pbs_sog_learning_lab_20261121/opening_actions_20261129/`; both per-hand
JSON results copied into docs/data. No new search policy or larger game built.
Existing indefinite G0/G50 matches resumed with owner16268/worker16269; fresh
later-search events and100% GPU verified01:30UTC. Publisher12809 retained.
Reference backup:6.747GiB compressed playable G50/G0/G100 and2x2_50, matrices,
source and scores; no resumable CFR buffers. Local destination
`artifacts/showdown55_references_20261129/`. Transfer/verification status is in
`transfer_status.json` and final `verified.json`. Completed01:59:56UTC:22file
hashes and12decompressed-array hashes passed; restored root rows also match
the GPU diagnostic bit-for-bit. Local2.41GiB free afterward. Full catalog:
docs/data/showdown55_reference_preservation_20261129.json. No VM artifact
deleted and no VM stopped. Detailed method/result
record:docs/experiments/showdown_rank6/2026-11-29_01-00-00_opening_actions_and_reference_preservation.md.
New overview:docs/explainers/showdown_rank6_5v5_research_journey.md. Original
progress_report.txt prefix preserved byte-for-byte; new section attributed to Codex.

**27 November22:59UTC: matchup focus narrowed to G0/G50.**
User's "60" interpreted as G0, stated in chat. Same VM61054688/direct
154.64.230.67:20579. Paused five-opponent owner9330/worker9332 during an
unfinished new A011 opening-pool solve. All completed scores and cached pools
remain; G0/G50 each have264/seat, other fixed opponents264, A011256.
Restart using queue_pbs_continuation_games --launch --matches-only
--opponents G0 G50 --games320. Only those two receive indefinite top-ups;
targets320,384,448,..., eight-index cohorts. Owner12806/worker12808,
publisher12809.18.55GiB free. No policy rebuild or deletion performed.
The pause helper now refreshes verified fork/exec identities before signalling;
the launch guard also waited for the old CUDA context to disappear. Read live
launch/worker/dashboard receipts before operating.

**27 November16:24UTC: indefinite 2x2_50 head-to-head queue active.**
Same VM61054688/direct154.64.230.67:20579. User requested immediate indefinite
matchups; prior final_attack_64 worker8621 and owner8366 were stopped with
all completed trajectories retained. They had been active at100% GPU, not
idle: attacker-first scheduling explained the unchanged matchup scores.
Owner9330/worker9332 now run queue_pbs_continuation_games --matches-only and
pbs_final_matches --games64 --forever. Five opponents G50/H152/G100/G0/A011;
eight-index cohorts, cumulative targets64,128,192,256,320,... with no cap.
One persistent process reuses policy objects and A011 opening pools. No more
attacker stages or training queued. Publisher9333;18113/games and/matrix.
CPU checks/release gates passed;21.23GiB free. Initial launch retried after
the previous owner exited; control helper now waits for that exit explicitly.
Verified16:24UTC: active G0 matchup later solve, GPU100%. Read live receipts
before operating; no automatic VM-reboot recovery implied.

**27 November16:13UTC: 2x2_50 matchup queue extended.**
Same VM61054688/direct154.64.230.67:20579. Supervisor8366/worker8621 continue
final_attack_64. The next existing final_matches_64 child now includes
G100/G0/A011 alongside H152/G50, in eight-index cohorts, then128/256 top-ups.
No supervisor restart or opening rebuild. A011 compact private opening draws
are compressed and reused in128-per-seat pools; its new combination smoke
runs at the matchup boundary, excluded from production scores. Frozen-policy
identity, repeated manifest validation, sparse reporting and release checks
passed.21.24GiB free. Dashboard replaced with publisher9110; both18113/games
and18113/matrix list the five opponents. Read live receipts before operating.

**27 November15:44UTC: final opening complete; fixed-match reporting repaired.**
Same VM61054688/direct154.64.230.67:20579. Supervisor8366/worker8367 resume
final_matches_16 via pbs_final_matches. New3.12M-edge/8192update2x2/G50 policy
is saved; N0/N1/N2 completed16/seat. Gaps0.557/0.432/-6.068pp, still wide.
The15:16 failure was an invalid contiguous-index assertion on out-of-order
batch completion. Three saved match records retained; frozen evaluator source
and opening identity unchanged. New reporter emits complete8-game cohorts.
21.24GiB free. Queue continues64/128/256 panels and reports, then stops.
Monitor now handles empty process command captured during fork/exec by checking
saved start tick and expected module. Read current PID/status receipts before
operating; do not infer failure from stale receipts or empty launch command.

**27 November11:26UTC: final growth-transfer OOM repaired; queue resumed.**
Same VM61054688/direct154.64.230.67:20579. Supervisor7709 resumes final_build
from the saved stage16 checkpoint; no comparison/growth work repeated.
All39,326 labels and expanded128/seat N0/N2 panels completed.2x2 selected
provisionally: paired balanced+0.808pp[-0.166,1.781], validationRMSE.06816 vs
.08622. The08:07 failure was a62MiB regret-transfer temporary at GPU capacity;
transfer now capped4MiB and allocator cache released. Actual saved3.12M tree
passed every retained regret row,32updates, full export/reload;1.177s/update.
23.673GiB free. Dashboard5563 remains live at18113/games. Growth recovery
receipt and updated release hashes in final_checks. Final scores still pending.

**27 November05:21UTC: final continuation/G50 queue released.**
VM61054688/direct154.64.230.67:20579, RTX5090. Supervisor5589/collector5590 resume512-PBS
collection, then both fits/openings/scores, bounded architecture selection,
uniform4+2M extra edges/8192updates, G50 later64k/1024, N0/N1/N2 and G50/H152
through256/seat.46 tasks, single GPU worker; no old queue resumes. Read live
launch/worker/queue JSON under`continuation_games_20261126`. Publisher5563,
dashboard18113/games; browser/zoom check passed. All eight final engineering
gates passed; richer3.12M engine fits29.6GiB via pinned-host latent averages
but takes~3.1h/8192updates.20.285GiB approved obsolete artifacts reclaimed;
26.745GiB free at launch. Historical playable policies and scores preserved.
See2026-11-27_04-40-00 final-candidate MD and`final_checks/ready.json` for
released code hashes, timings and gates. Restart supervisor after VM reboot;
no automatic rental recovery. Do not launch overlapping CUDA work.
Verified05:22:20UTC: claim35 at384/512,26,846 retained labels, GPU100%.

**27 November 04:00 UTC: initial continuation-game policies scored; expansion running.**
Same VM61054688/direct154.64.230.67:20579. Supervisor149, collector2862
is building512-PBS training data. Initial65-claim128-PBS fits/openings and
N0/N2 panels64/seat completed. Ordinary-D1 gap: single M1.228pp[0.022,2.434],
2x2game0.447pp[-0.520,1.415]; promising but not a demonstrated difference.
Independent real-range mean claim RMSE0.15405->0.13639, better60/64claims.
20,318labels saved at review; GPU100%,6.52GiB free. Queue unchanged: expanded
fits/scores followed by128/256 top-ups. Read the whole-policy experiment MD
and docs/data/pbs_continuation_review_20261127.json. Dashboard18113/games.

**27 November 00:53 UTC: dashboard and continuation queue restored after reboot.**
VM61054688/direct154.64.230.67:20579 was reachable but all experiment/service
PIDs had disappeared; host uptime placed the reboot around23:50UTC. No worker
traceback was recorded. Restarted only the authorized continuation-game queue
(supervisor149, collector150) and dashboard146 on18813/local18113/games.
All1,382 completed labels retained; claim10's interrupted batch is recomputed.
Verified fresh128-update event, GPU100%,9.05GiB free and browser live-data/zoom
checks. Other old experiments were not restarted. No deletions or VM changes.

**26 November 23:33 UTC: whole-policy continuation-game study launched.**
Research VM61054688, direct154.64.230.67:20579, one RTX5090. Supervisor364278
and collector364279 started65-claim independent label collection. Read live
`continuation_games_20261126/{queue,worker,status}.json` under
`artifacts/pbs_sog_learning_lab_20261121` for ownership. Full-size solver,
export/reload, fit/resume, actual N0/N2 later solves and precision replay passed.
Queue:128 then512 training PBSs/claim; matched single-M and2x2 games; uniform4
openings8192updates; own-D1/minraise2 through256/seat. No old queue resumes.
Exactly five explicitly approved obsolete Call/M/C2-C4 raw artifacts deleted,
~9.7GiB nominal;9.06GiB free at launch. No further deletion authorized.
Publisher364473 serves18813; hidden local tunnel18552 serves18113/games.
Browser interaction/data checks passed. Plan/results in
`docs/experiments/showdown_rank6/2026-11-26_23-00-00_whole_policy_continuation_games.md`.

**26 November 21:38 UTC: finite PBS/data architecture studies complete.**
Same research VM61054688/direct154.64.230.67:20579. No active compute worker;
GPU reports0%/1MiB. Old production queues remain paused. Publisher362684 serves
18813/local18113/context. Final status `small_game_final_check_complete`;
results in `context_research_20261126/small_game_final_check.json` and the
2026-11-26_18-00-00 systematic architecture MD. Two-by-two continuation game
fresh-real RMSE0.12978 versus equal-size/equal-budget actor-only0.14401;
predictive evidence only, no whole-game candidate promoted. Data, selected
models and compact final resumable fits preserved. Disk559MiB free; no deletion
authorized or performed. Do not launch large opening builds at this margin.
Local report/figures are refreshed explicitly, not by an assumed watcher.

**26 November 20:57 UTC: finite concentrated-data study running.**
Same research VM61054688/direct154.64.230.67:20579. Worker361473
`scripts.probe_pbs_data_density` collects640 distinct PBSs at claim26/P1 on
one fixed17,369-edge teacher tree (32/batch,512updates; two1024 checks).
Then four8k fits compare dense M, conditional experts with128/512 training
PBSs, and a two-sided leaf game. This is within-range-family interpolation,
not a new whole-game candidate. Compact single-claim models and small labels
only; ~0.60GiB disk free, no deletions. Earlier dense-supervision, stronger
local-prefix BR, weighting and near-tie diagnostics completed. Publisher361538
serves18813/local18113/context; it has the latest tables. Read density_launch,
queue/status and density_collection/fit JSON under context_research_20261126.
No production evaluations resume automatically. The experiment MD and local
small JSON/figures are refreshed explicitly; no background local watcher is
assumed. Numerical near-tie audit documented a target-semantic issue, not a
proven stronger policy or a changed production solver.

**26 November 20:29 UTC: matched dense-payoff supervision study running.**
Same VM61054688/direct154.64.230.67:20579. Worker360569
`scripts.run_pbs_dense_supervision` collects512 independently solved PBSs
(128 histories x4ranges), saving full conditional payoff matrices plus vector
targets/action values. Then fits four8k arms: dense/vector,dense/matrix,
row2/matrix,global4/matrix. Finite queue, no full opening build or automatic
old-queue resume. Each batch is retained; only selected model files saved.
Earlier strategy-bank full-tree attacks were poor at held-out ranges; see MD.
Disk~0.9GiB before this study, expected new footprint under300MiB. No deletions.
Status/manifest/results in context_research_20261126, dashboard18113/context.

**26 November 20:15 UTC: dense teacher supervision / real strategy-bank probe.**
Same research VM61054688/direct154.64.230.67:20579. Earlier finite fitting,
decision, fused-kernel and dense-payoff checks completed successfully. Worker
360216 `scripts.probe_pbs_strategy_bank` runs four small local held-out-history
tests, then stops. See context_research_20261126 queue/status/strategy_bank_probe
JSON. Dense payoff extraction agrees with teacher vectors within4.2e-7 and
takes0.05--0.07s per4-PBS batch; no full policy-strength gain established.
No frozen production policy changes, no deletion, no old evaluation resumes.
About0.9GiB free; only small probe matrices/JSON are added.

**26 November: finite two-sided continuation-model diagnostic.**
VM61054688/direct154.64.230.67:20579. Original architecture/data/gradient
screens completed; 1,024 additional independent labels retained. New finite
worker359110 `scripts.probe_pbs_bayesian_leaf` checks and fits a tiny two-sided
fixed-payoff continuation game. Read `context_research_20261126/status.json`,
`queue.json`, and `bayesian_launch.json` for live ownership/results. It stops
after capacity and held-out fits; no old queue resumes. Existing frozen
policies/solvers untouched. Disk~1.19GiB: small models and JSON only, no new
opening exports or deletions. Dashboard18113/context and experiment MD
`2026-11-26_18-00-00_systematic_pbs_continuation_architecture.md`.

**26 November 18:45 UTC: systematic PBS/data research on the same 5090.**
VM61054688, direct154.64.230.67:20579. Output
`pbs_sog_learning_lab_20261121/context_research_20261126`.
Main finite screen357200 completed: 256 fresh PBS targets (64 histories x4
ranges), five matched8k fits. Follow-up357383 runs local decision/engine checks;
next supervisor357726 waits, then audits target feasibility and fits three
models using only independently solved data. Read live owner/status files,
not these launch PIDs. No old evaluations resume, no frozen solver changed,
no deletions. Disk~1.8GiB: small diagnostic/model files only. Dashboard18113/context;
new experiment MD `2026-11-26_18-00-00_systematic_pbs_continuation_architecture.md`.

**26 November 17:41 UTC: M precision screen finished; research queue idle.**
Owner356183 completed dense/rank16/ranges at64/seat on N0 and N2. No failure,
no automatic old-queue resume, and no new job launched during the review.
Own-D1 gap point estimates: dense0.27pp, rank16 3.45pp, ranges1.54pp;
intervals still broad, no demonstrated new-model improvement. Full results
and interpretation in `2026-11-26_15-35-00_uniform_four_ply_m_structure.md`.
Same VM61054688/direct154.64.230.67:20579, dashboard18113/mstudy. Disk~2.43GiB.

**26 November: M screen complete; precision top-up to64/seat launched.**
Same VM61054688/direct154.64.230.67:20579. G0 N2 completed256/seat;
all three M policies completed16/seat on N0/N2 at16:51UTC. New owner356183
`scripts.queue_pbs_m_structure --score-only --games 64` appends evaluations
for dense/rank16/ranges only. No refitting, new opening, or old queue resume.
Models/openings/scorer unchanged. About2.43GiB free; new output is small
game records. Dashboard18113/mstudy and experiment MD mirror stay active.
Initial range model looks better on ownD1, but16/seat intervals are too wide
to establish a ranking. Queue is finite; read live status rather than PIDs.

**26 November 15:55 UTC: queue narrowed to G0 N=2; finite M study running.**
Same VM61054688/direct154.64.230.67:20579. Old top-up supervisor352145 and
worker353510 retired after preserving completed records. New N2-only worker
354307 continues only G0 minimum-raise-twice then D1 to256/seat; its opening
and saved trajectories are retained. First replacement354178 hit a shutdown
flock race; explicit lock-release wait fixed it. Current study owner354997
`scripts.queue_pbs_m_structure` temporarily pauses354307 in memory for finite
M fitting/checks, automatically resumes it, then waits for N2 completion before
building/evaluating three uniform-four M variants. Do not resume old queues.
Initial GPU parity checks passed and full-size timings are .0591s/update fixed
M versus .1325s/update two range experts. Five matched 20k-update fits are in
progress; initial2k versions retained. Additional end-to-end checks and batch
sweep precede builds. Finite evaluations: own D1 and minraise2,16/seat each.
No deletion or instance changes. About5.9GiB free before playable exports.
Publisher354468 serves18813/local18113, new `/mstudy` route; local report
mirror25592 keeps the new MD updated. Read live owner/status files, not just
these launch PIDs. Report: `2026-11-26_15-35-00_uniform_four_ply_m_structure.md`.

**26 November 14:23 UTC: overnight healthy; G0 top-ups advancing.**
Same VM61054688/direct154.64.230.67:20579. Focused worker351161 completed128
at12:51 and supervisor352145 launched top-up worker353510 automatically, zero
retries. All four G0 matchups now192/seat; attackers~150/seat (published128),
continuing256. GPU100%,~4.7GiBused;6.09GiB disk free. Publisher now353965.
Read-only `pbs_frozen_checkpoint_stats.py` fixes dashboard omission of the
predeclared192 checkpoint; scorer/solver hashes and worker unchanged. Existing
means/CI widths reproduced within1e-10. Review and paired own-attacker analysis
recorded in frozen_policy_matchup_matrices.md; frozen numerical review in
docs/data/pbs_frozen_overnight_review_20261126.json. G0 beats H152 and C4,
G0/G50/G100 ordering unresolved head-to-head, but N2 exposes G0 weakness.
No new evaluation/training queue, deletion, or instance change.

**26 November 06:49 UTC: G0 top-ups to 256/seat queued, with recovery supervisor.**
Same VM61054688/direct154.64.230.67:20579. Active GPU worker351161 continues
unchanged. Supervisor352145 (`scripts.topup_pbs_frozen_matrix --supervise`)
adopted it; publisher352146 serves18813/local18113. The supervisor waits for
all focused/G0 panels at128, then launches G0-only top-ups at192 and256/seat:
four fixed opponents plus own D1 N=0/1/2, with exact-opening N=0 replay.
No new openings, policy changes, A011 pools, or C2 games. Original scorer and
focus wrapper remain byte-identical and their manifests passed. Four Linux
queue/recovery tests passed. Receipts: `topup_supervisor.json`,
`topup_validation.json`, eventually `topup_complete.json`, in frozen_matrix_20261126.
Recoverable worker failures get at most two retries per phase using saved games;
recipe/numerical assertions stop visibly. One GPU worker at a time, guarded by
the existing run.lock. Supervisor survives SSH disconnect, not VM reboot.
06:49 health: GPU worker~4.9GiB VRAM/~27GiB host RAM,6.109GiB disk free;
all match records5.7MiB and each event/worker log under2MiB. No deletion needed.
Old paused owners342678/345006 must remain stopped. No older queue resumes.

**26 November 05:52 UTC: focused matrix queue + G0 endpoint queued.**
Same VM61054688/direct154.64.230.67:20579. Worker351161 runs
`scripts.focus_pbs_frozen_matrix --worker`; publisher351140 serves18813/local18113.
Old matrix worker349479 was paused/released after verifying all922 completed
records unchanged. No files deleted. Original frozen matrix/scorer manifest,
pair seed IDs and A011128-index opening pool remain unchanged.
Only G100/G50, C4/G100, C4/G50, C4/H152, G100/A011, G50/A011 continue to128/seat.
No further C2 or other existing-pair sampling. Then G0 (same refit4k opening/M,
alpha0 later handoff,64k/1024 later solves) against C4/G100/G50/H152 plus its own
D1 and minraise1/2 then D1, both seats,16/32/64/128. Ordinary-D1 checkpoints
also use the validated exact-opening precision replay. No old queue resumes.
G0 artifacts:`pbs_sog_learning_lab_20261121/gadget_zero_20261126`, linked inputs;
head-to-head records remain in`frozen_matrix_20261126`. No new opening build/cache.
26 CPU/GPU tests passed including alpha0/0.5/1 fused/reference/graph parity.
Full-size G0 handoffs passed both seats (31.2s/27.8s); cached A011 pool SHA verified.
Receipts:`focus_takeover.json`,`focus_validation.json`,`focus_schedule.json` in
the matrix directory. Latest observed05:53: active G100/G50 target64,6.1GiBfree.
Dashboard and Markdown now include G0, active/retained allocation and attacker
panels. Browser desktop/mobile checks passed. Report remains
`2026-11-26_01-00-00_frozen_policy_matchup_matrices.md`.
Old owners342678/345006 remain paused with released children: never SIGCONT.

**26 November 03:58 UTC: matrix queue recovered from GPU OOM.**
Worker349479 runs `scripts.recover_pbs_frozen_matrix --worker`, continuing the
same frozen matrix manifest and scores. All320 completed games survived and
their record digest was verified unchanged. Ten non-A011 pairs are at16/seat;
recovery goes directly to A011, not back through completed comparisons.
The02:25 failure occurred at A011's full opening: old stopped scorers343927 and
346379 still held4.2GiB GPU RAM. Those two processes have now been released.
Their saved records/openings are unchanged; an unfinished old game would need
replay on any future explicit resume. Old owners342678/345006 remain paused;
do NOT SIGCONT them, because their old children no longer exist. No files or
rented instances were deleted/stopped.
Recovery preloads candidate models/rows before A011's precision context and
checks available GPU capacity; expandable allocator segments enabled. Frozen
policy, solver and scoring source hashes remain unchanged. Actual preflight:
29.70GiB free /30.78GiB effective capacity, versus4.2GiB held by other scorers
before. Receipts: `memory_recovery_20261126.json`, `recovery_runtime.json` in
`pbs_sog_learning_lab_20261121/frozen_matrix_20261126`. Dashboard18113/mirror
unchanged. Verify ongoing production progress before claiming the full A011
phase has completed.

**26 November 01:20 UTC: frozen-policy matchup matrix launched.**
Same VM61054688/direct154.64.230.67:20579. Worker347175 runs
`scripts.run_pbs_frozen_matrix`, output `pbs_sog_learning_lab_20261121/frozen_matrix_20261126`.
Fourteen pairs in both seats: C2/C4/G100/G50 against H152 and A011, plus all
six candidate pairs. G100 means REFITTED M / 4096 opening updates / original
gadget, not original M / 8192. G50 shares its opening but regularizes later handoffs.
G50 owner345006 and scorer346379 are SIGSTOPped; preserve them and do not
resume other queues concurrently. All completed attacker scores remain intact.
GPU checks passed: old/new whole-game scores match, 297 A011 extracted rows
match the archived path, and controls leave actions unchanged. Two statistics/
sampling unit tests pass. Validation's final logging exception was fixed;
it occurred after all checks and their successful receipt had been saved.
Publisher346867 serves18813/local18113 with the new two-matrix dashboard;
old views remain at /gadget, /refit, /large and /history. Local report mirror
launched as2684 writes compact JSON/Markdown every45s. Read worker/status/log
files for current state rather than assuming these launch PIDs remain current.
Queue covers16/32/64/128 then tops up through2048 per seat, with precision
stopping after at least256. Target balanced half-CI0.5pp, seat half-CI0.75pp.
Existing openings reused; A011 private opening extracts are cached in shared
128-index pools. About11.1GiB free at launch; no artifacts deleted.
Report: `2026-11-26_01-00-00_frozen_policy_matchup_matrices.md`.

**25 November 23:42 UTC: G50 gadget regularization evaluation launched.**
Same VM61054688/direct154.64.230.67:20579. New
`scripts.run_pbs_gadget_regularization` queue uses the exact saved refit4k
opening/M, changing only later handoffs to a50/50 gadget/reference-range mix.
Outputs:`pbs_sog_learning_lab_20261121/gadget_regularization_20261125`.
Read its `owner.json`, `worker.json`, `status.json`, `queue.json` for live state.
Initial owner345006 / scorer345007; these PIDs change at evaluation checkpoints.
All16 CPU/CUDA endpoint, averaging, export and graph checks passed; full246-hand
64k/1024 smoke solves passed in both seats, about19.5–21.5s each;2.42GiB peak
worker allocation. Queue16/64/128/256 per seat/prefixN0/1/2, with exact-opening
ordinary-D1 precision at each checkpoint. No new opening build or duplicate
export: links point to the verified refit artifacts; preserve their targets.
Old refit owner342678 and scorer343927 are SIGSTOPped in memory at about228
per panel; `pause.json` records exact identities. Do not blindly resume them
alongside the new queue. Previous original-M owners remain paused as before.
Dashboard345210 serves18813/local18113; local reconnect tunnel19628, new
compact result/MD mirror24852. `/refit`, `/large`, `/history` retain old views.
About11.1GiB free; no artifacts deleted. The new queue is finite through256.
Report:`2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md`,
including the separate proposal for joint expert/gate training and dynamic M.
23:48UTC: scorer345007 completed its first ordinary-D1 game in each seat and
is actively solving an N1 later handoff. The one-time export/control loading
took about six minutes this time; subsequent scoring is verified advancing.

**25 November 20:47 UTC: refitted-policy evaluation RESUMED with exact-opening precision.**
Same VM61054688/direct154.64.230.67:20579. Preserved scorer339718 is running
again (46/64 per seat/panel, GPU100% at check). New owner342678,
`scripts.queue_pbs_m_refit_precision`, retired paused owner339931 and adopted
the existing scorer without discarding its in-flight game/caches. After64,
128 and256 per seat/prefix it runs a cheap saved-game precision pass. Ordinary
D1 uses exact opening + fixed CALL frontier baseline + suffix action controls;
N1/N2 keep the original estimator. No matched control or old scoring queue resumes.
Live validation:19 CPU/CUDA/statistics tests passed;43 refit games/seat replayed,
inside-opening scores exactly reproduced;35s including loading. P1/P2 exact
terminal mass39.79%/92.94%. Initial P2 tail count only3, so scores are provisional.
Precision summaries: `matrix_refit_20261125/precision/{refit,historical_4096,historical_8192}`;
historical rescoring is queued once after64, no new historical games/search.
Dashboard342679 serves18813/local18113, labels methods and tail counts. Around
11GiB free; no artifacts deleted. Frozen solver/manifest files are unchanged.
Report: `2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md`.

**25 November 19:21 UTC: exact-opening precision study COMPLETE; refit stays PAUSED.**
All finite study workers finished. Refit owner339931 and scorer339718 are still
SIGSTOPped in memory; resume those same processes explicitly when authorized.
No production policy/score was changed. Six-panel exact integration6.4s plus
loading; cheap saved-control replay and baseline integrals completed. Historical
8k ordinary D1, same320 saved games/seat: exact opening + integrated CALL
baseline + suffix control residual gives half-widths P1 .501pp, P2 .110pp,
gap .513pp versus old .745/.469/.880. Sixteen CPU/CUDA checks passed; complete
inside-opening controlled scores replayed exactly. Benefits vary for N=1/2;
official dashboard rows remain on original estimator. Results/report:
`opening_precision_20261125/{summary,controlled_summary,baseline_summary}.json`,
`docs/experiments/showdown_rank6/2026-11-25_19-00-00_exact_opening_precision.md`.

**25 November 19:02 UTC: refit evaluation PAUSED in memory for precision study.**
Same VM61054688/direct154.64.230.67:20579. Refit owner339931 and scorer339718
both SIGSTOPped; preserve them for explicit resume. Receipt in
`pbs_sog_learning_lab_20261121/opening_precision_20261125/pause.json`.
Finite worker340450 completed six panels in6.4s integration plus81s loading.
Worker340919 now replays saved opening controls to retain suffix variance
reduction, using `scripts.replay_pbs_opening_controls`; no CFR training,
policy builds or new games. Historical8k safe-prefix integration covers91.8%
of P2 ordinary-D1 mass,39.6% of P1. All14 CPU/CUDA correctness checks passed.
Source policies/M and existing scores unchanged.
Dashboard18113 reports production paused. Study status/run.log in the directory
above; report `2026-11-25_19-00-00_exact_opening_precision.md`.

**25 November 18:38 UTC: matched-original M arm CANCELLED at user request.**
Only refitted M is now evaluated, against own D1 and N=1/2 then D1 in both seats,
finishing 64 then 128/256 trajectories per seat/panel. New scheduler339931 is
`scripts.queue_pbs_m_refit_only`; it retired338733 and adopted live scorer339718
without interrupting it. Frozen solver code, policy identity and scored games
are unchanged. Do NOT restart the old mixed-arm scheduler.
Deleted only `matrix_refit_20261125/control/opening_4096` (~3.7GiB); its small
completed scores/metadata remain archived, excluded from dashboard/report.
About12GiB free. Source M, its preserved copy, refit policy and historical
4k/8k openings/results remain. Dashboard339932 serves18813/local18113.
Takeover/deletion receipt: `matrix_refit_20261125/refit_only_takeover.json`.
Historical original scores are the requested comparison, not a matched control.

**25 November 17:46 UTC: M refit complete; new policy evaluation started.**
Same VM/owner 338733. Internal dataset 32,768; actual-frontier teacher dataset
256 (166 ply-4, 90 ply-6), collection 21.9min. Historical audit retained
71,049/71,725, excluded 675 incompatible PBSs and one inconsistent target.
4k projected fit took 25s: internal held-out posterior RMSE .274479→.199996;
frontier .211149→.187860; historical .230619→.230845. Original source unchanged.
`matrix_refit_20261125/refit/opening_4096` is saved/verified. Scorer has begun
the four/seat/prefix integration check and reached real later resolving. Next
is matched original-M cold 4k build, then both arms 16/64/128/256 per seat/prefix.
About 11.6GiB free after first new export. No large new resume checkpoint stored.
Publisher now 338967; local mirror 28460 writes compact results/figures/report.
Use /api/refit or /refit at local18113. Original /large still available.
Old scoring owner331279 remains stopped; no automatic old-queue resume.

**25 November 17:07 UTC: original scoring PAUSED; single-M refit queue running.**
Same VM 61054688/direct 154.64.230.67:20579. Original owner 331279 is stopped;
its reloadable scorer 338066 was released, preserving all scored games and both
openings. Do not blindly SIGCONT that owner. New owner 338733 runs
`scripts.run_pbs_m_refit` in `pbs_sog_learning_lab_20261121/matrix_refit_20261125`.
Original M is copied and hash-verified; source/checkpoint/openings remain intact.
32,768 internal teacher PBSs extracted from the 8k checkpoint in 94s; average
policy arrays exactly match saved export hashes, target zero sum < 8.4e-7.
Coverage review found only 2,146 internal ply-4 and 109 ply-6 rows, so 256 actual
frontier PBSs now receive new local teacher solves (frozen original M, 64k extra
edges, 1,024 updates, four growth stages; same-claim batches up to 16).
The first fit stopped at a replay compatibility assertion; completed dataset
is retained. Refit v2 normalizes positive ranges and rejects empty/incompatible,
unbounded or inconsistent historical records explicitly. Eight CPU/CUDA tests
passed before restart. Next: projected copy fit, refit policy 4,096 updates on
the same 3.12M-edge tree, then matched cold old-M control and own-D1/N1/N2 eval
in both seats, 16/64/128/256 trajectories per seat/panel. No old queue auto-resume.
Dashboard publisher 338457 serves 18813/local 18113; /refit is current, /large
retains original results, /history earlier ones. About 15.3 GiB free before
new policy exports; preserve all prior artifacts, no deletion authorized here.
Report: docs/experiments/showdown_rank6/2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md.

**25 November 14:30 UTC: large-opening build complete; precision evaluation healthy.**
Same VM61054688/direct154.64.230.67:20579. Owner331279 and dashboard331213
remain active; scorer336158 is extending8192 to256/seat/prefix, then4096 follows.
Both opening_4096 and opening_8192 have verified complete.json; corrected build
finished08:07:47UTC. Saved rolling8192 checkpoint retained. Frozen review has
192/seat/prefix for4096 and218 for8192,2,460 total public trajectories.
About15.5GiB free. No training, code, queue or instance changes during review;
old evaluation owners remain paused. Do not resume them alongside this owner.
Report now includes scores/CIs, paired comparisons and opening-behaviour plots:
docs/experiments/showdown_rank6/2026-11-25_07-30-00_large_opening_overnight.md.

**25 November 07:36 UTC: optimized large-opening build + evaluation queue launched.**
VM61054688/direct154.64.230.67:20579 unchanged. Owner331279 launches
`scripts.run_pbs_large_overnight`; dashboard331213 serves18813/local18113.
Artifacts:`pbs_sog_learning_lab_20261121/large_opening_20261125`.
Full4+2,097,152edges=3,121,385;16x16 opening growth already completed and reused.
Continue32-update checkpoint to4096 and8192, save both; later64k/1024/4stages.
Opening50/25/25 allocation; later ordinary entering reach without1%floor;
CALL/M frozen, root gadget, commit to frontier. Then freshD1 and minraise1/2
in both seats:16 per panel/checkpoint,64,then+64 indefinitely. Old evaluations
stay paused; no learner/old-owner automatic resume. Never blindly SIGCONT them.
Twenty-two solver checks and actual full-size handoff/game smoke passed.
First launch hit a reporting-only categories/counts mix-up; old owner330752 and
its retries stopped, receipts retained, corrected telemetry and all integration
checks rerun successfully(136.94s). `manifest_before_telemetry_fix.json` records
the failed initial adapter. No old score/opening/checkpoint deleted.
Opening GPU benchmark0.163s/update,27.4GiB; worker331280 verified advancing at
update160, first128 production updates0.17177s/update; telemetry now succeeds.
About29GiB disk free at launch; rolling compressed checkpoint and two verified
playable exports. Watch worker.json/status.json/build.log before diagnosing stalls.
Dashboard original history remains at`/history`; new page has labelled interactive
plots, behaviour curves and explicit score/CIs. Browser/zoom checks passed.
Report:docs/experiments/showdown_rank6/2026-11-25_07-30-00_large_opening_overnight.md.

**25 November 06:33 UTC: evaluations PAUSED; finite large-solver optimization.**
VM61054688/direct154.64.230.67:20579 unchanged. Coordinator320699 stopped;
current and historical stopped scoring workers terminated to release CUDA RAM.
All completed scores and saved openings preserved. Do not blindly SIGCONT old
owners whose workers were released. Receipt/scores snapshot in
`pbs_sog_learning_lab_20261121/large_solver_20261125`. Only finite benchmarks
and correctness/growth smokes run now; no new production policy/evaluation queue.
Isolated `pbs_large_choice.py` reaches3.12M edges at0.327s/update,27.4GiB peak;
full16-stage growth/export/reload gate is underway. Frozen solver files and
their cache signatures remain unchanged. Report:
`docs/experiments/showdown_rank6/2026-11-25_05-50-00_large_tree_solver_optimization.md`.

**25 November 02:42 UTC: C3 added to the minimum-raise queue.** New owner320699
adopts the unchanged live C4 worker320478; only scheduler320477 was retired.
Order is now C4,C2,C1,C3 at32/seat/prefix, then the same to128. C3 reuses C1's
opening but retains its original65536 later edges/512 updates; its saved-D1
parity check runs before its first panel. No current trajectory/cache discarded.
Dashboard and local report/plot include C3; local mirror20116 replaces34084.
Receipt: minraise_d1_20261125/adopt_320477.json; queue.json contains the schedule.

**25 November 02:32 UTC: minimum-raise attacker comparison RUNNING.**
VM61054688 / direct154.64.230.67:20579 unchanged. `scripts.run_pbs_minraise_d1`
scores C4, C2, C1 against one or two forced minimum raises on the attacker's
own decisions, then StableActualD1; both defender seats. Eleven tests passed;
N=0 reproduced all six saved first-trajectory raw/controlled scores exactly.
Four-per-panel smoke complete; production first extends every panel to32/seat,
then128/seat, finite. Frozen openings are loaded/hashed, never rebuilt.
Production owner320477 / initial C4 worker320478 verified scoring32/seat.
Artifacts: `pbs_sog_learning_lab_20261121/minraise_d1_20261125`; launch.json
identifies current owner, run.log/status.json/summary.json show progress.
Existing original/H152/C2-adaptive workers and owners remain paused; no resume
chain or new learning. Dashboard remote18813/local18113 has a prefix panel.
Local `scripts.watch_pbs_minraise_results` mirrors only compact JSON/report/plot,
stopping after128/seat completion. No policy download/deletion/VM change.
About37GiB disk free; new outputs are small score files.
Report: docs/experiments/showdown_rank6/2026-11-25_02-00-00_minraise_prefix_attackers.md.

**25 November 01:18 UTC: 18-claim frontier-selection study COMPLETE.**
VM 61054688 / direct 154.64.230.67:20579. Forty selection configurations and
34 individual expansion trials; timed finite runners total 744.5s. No new job
remains active. Existing C2/adaptive owner 314395/worker 314396 remain SIGSTOPped.
All saved policies/scores preserved; no rental or artifact deletion. About 37GiB
free. Artifacts: pbs18_selection_20261125/{main_v2,sweep4,sweep64,middle16,
exposure16,history16,explore16,explore64,mix4,mix_history16,probes_reach,probes_damage}.
Warm/cold solver checkpoints and growth schedules remain on VM; compact results
and figures downloaded locally. Fresh-selection reach at 4k edges: 43.05% exact
gap; historical-selection reach with fresh played average: 7.99%; damage with
four selection updates: 5.60%. Results vary by budget; no universally best rule.
Report: docs/experiments/18_claim/2026-11-25_01-00-00_frontier_selection_study.md.

**25 November 00:32 UTC: persistent-average follow-up COMPLETE.** Same VM 61054688.
Cold 512 updates on saved 45,710-edge tree: 0.022921% exact gap, 2.53s CFR time.
Continued the 3,072-update persistent checkpoint with one solver and two reporting
averages. After 16,384 more updates: historical 0.0002326%, fresh average 0.0000481%
(float64 normalized confirmation). Entire finite comparison 93.72s; ten CPU/CUDA
tests passed. No tree growth. Artifacts: pbs18_persistent_20261124/averaging_continuation;
continued.pt contains resumable state at 19,456 updates; fresh_average.pt preserves
separate reporting sums. C2/adaptive owner 314395/worker 314396 remain SIGSTOPped.
No long run, deletion or VM change. Same 18-claim report below includes the graph.

**25 November: 18-claim persistent growing-tree study COMPLETE.** User approved pausing
the C2/adaptive precision evaluation and using the GPU for a small persistent
CFR+ testbed. VM61054688/direct154.64.230.67:20579 unchanged. Owner314395 and
worker314396 are SIGSTOPped, preserving their in-memory policies and scores.
Receipt:artifacts/pbs18_persistent_20261124/pause.json. Do not resume the old
queues without checking current work. All finite study workers have finished;
GPU is idle apart from memory retained by stopped historical scorers. Eight
CPU/CUDA checks passed, plus float64 whole-game score validation. Finite runner:
python -m scripts.run_pbs18_persistent; artifacts in
pbs18_persistent_20261124/main, exact whole-game scoring, 206->5714 edges,
8 growth stages x16 updates then64/256/1024 updates. Follow-up reloads the saved
checkpoint and grows through11428/22856/45712-edge budgets. Final45,710-edge
reset-average/retained-regret policy has0.002041% EXACT whole-game gap;
historical-average variant0.3224%. Equal-compute unchanged small tree5.2017%.
Full artifact folder36MiB; best resumable:extend/reset_average.pt. Original
C2/adaptive evaluation remains paused. No deletion or VM changes.
Report:docs/experiments/18_claim/2026-11-25_00-00-00_persistent_growing_cfr.md.

**24 November 22:37 UTC: precision queue narrowed to C2 and adaptive equal-edge only.**
User requested focusing exclusively on these two evaluations. Same VM61054688,
direct154.64.230.67:20579. Owner314395/worker314396 now run
queue_pbs_allocation_precision.py with order c2_uniform4, adaptive_equal_c2.
Both had512 saved trajectories/seat; C2 verified advancing528/576. Continue
adding64/seat to the less-scored candidate indefinitely. The deviation and
deviation_cost variants are excluded; all their completed records remain.
Five local schedule/teardown tests and remote frozen-manifest checks passed.
Dashboard18813 API shows the two-candidate order. Existing openings were
reused, with no new construction, training, or artifact deletion. Previous
original/H152 jobs remain paused and the optimized attacker remains cancelled.
No small-game persistent-training experiment has been launched; that is under
discussion. Report:2026-11-24_18-08-00_equal_edge_adaptive_opening.md.

**24 November 21:42 UTC: C2 added to indefinite precision rotation.**
Same VM61054688/direct154.64.230.67:20579. Owner313471/worker313571 run
queue_pbs_allocation_precision.py. User authorized extending saved C2 scores:
priority catch-up192->512/seat, then C2, adaptive_equal_c2, deviation,
deviation_cost rotate +64/seat indefinitely. C2 opening unchanged/reused;
old frozen192-sample reference no longer supplies the dashboard's score row.
Verified C2 advancing199/512perseat; all previous samples preserved (other
counts at restart: adaptive448/448, deviation502/501, cost448/448).
One initial worker lock retry recovered automatically during old CUDA process
teardown; helper now waits for actual process exit rather than empty cmdline.
Four schedule/teardown tests pass. All frozen manifests/hashes checked. No
policy construction or data deletion. Older H152/five-search jobs stay paused.
Dashboard18813 includes live C2 score and common-seed difference. Initial
192 matched samples give adaptive-minus-C2 gap +0.118pp CI[-1.674,1.909].
Report remains2026-11-24_18-08-00_equal_edge_adaptive_opening.md.

**24 November 18:25 UTC: allocation evaluation made INDEFINITE.**
VM61054688/direct154.64.230.67:20579. New owner311519 runs
`queue_pbs_allocation_precision.py`; it adopted live opening worker311262
without restarting its solve (verified640/4096, GPU100%). Old finite owners
311027 and309360 were retired; no worker, opening or scored trajectory lost.
Finish adaptive_equal_c2 at192/seat, then resume suspended scorer309646 to
finish deviation_cost174->192. Afterwards one persistent scorer rotates
deviation, deviation_cost, adaptive_equal_c2, adding64/seat each visit forever.
C2 remains its saved192/seat reference, never rebuilt/rescored. Older H152 and
five-search jobs remain paused; cancelled C2/C4 attacker remains cancelled.
Do NOT invoke the old pause receipts' resume helpers: their finite resume chain
was superseded. Takeover receipt and schedule are in equal_edge_allocation_20261124.
Dashboard18813 shows indefinite order/targets. Two schedule/resume tests and
frozen metadata checks passed locally/remotely. No artifacts deleted.

**24 November 18:14 UTC: equal-edge adaptive opening RUNNING.**
VM61054688/direct154.64.230.67:20579. User requested pausing current scoring
and comparing adaptive2ply with saved uniform4ply C2 at equal total edges.
Owner311027/worker311262 run queue_pbs_equal_edge_allocation.py / its runner.
Exact budget:2552base+1021683added=1024235edges. 50/25/25ordinary/P1BR/P2BR,
16growth stages x16updates,4096final updates,unchanged CALL/M and later play.
C2 is read-only: no rebuild/no rescore. Same M/solver/averaging hashes verified.
24CPU/CUDA checks passed; full-budget8-update smoke passed exact save/reload,
240.96s construction,28.72s selection; frontierdepths2/4/6/8. Production
observed growth7/16, GPU100%. Score only new policy64,128,192perseat.
Prior allocation owner309360/scorer309646 SIGSTOPped in memory at18:06.
Pause receipt:equal_edge_allocation_20261124/pause.json. New owner resumes
them on completion; older H152/five-search jobs remain under prior pause chain.
Cancelled C2/C4 optimized attacker stays cancelled. No files deleted.
Dashboard18813 new equal-edge panel passed browser/zoom/control checks.
Report:2026-11-24_18-08-00_equal_edge_adaptive_opening.md.
Artifacts:pbs_sog_learning_lab_20261121/equal_edge_allocation_20261124.
Read-only checker:scripts/read_pbs_equal_edge_status.py.

**24 November 16:31 UTC: deviation-allocation comparison RUNNING.**
User cancelled the remaining C2/C4 continuation-attacker evaluation. Owner306576
and worker307823 stopped; all artifacts retained. C4/P1,C4/P2,C2/P1 each512
scored continuations; C2/P2 stopped at322. Cancellation receipt in
five_search_20261124/continuation_attack/queue.json, stage cancelled_by_user.
Do not resume that attacker. New owner309360/worker309646 on VM61054688,
direct154.64.230.67:20579, run queue_pbs_deviation_allocation.py.
24 CPU/CUDA tests and both full-size smoke checks passed. Each new opening:
full2ply +262144 extra edges,16 growth stages x16 updates,4096 final updates;
50/25/25 ordinary/P1-BR/P2-BR edge allocation, with and without sqrt-cost ranking.
Reuse C5 control. Opening behavior logged every128 final updates; whole-game
own-D1 scoring64,128,192 per seat. Frozen projected M and old solver unchanged.
Report:2026-11-24_16-15-00_deviation_allocation_comparison.md. Dashboard18813:
new allocation/behavior section, preserved historical panels; browser passed.
Artifacts:pbs_sog_learning_lab_20261121/deviation_allocation_20261124.
Old H152 match303093/303094 and original evaluator299034 remain SIGSTOPped;
new finite owner resumes the former after its comparison, which later resumes
the original evaluator. No rented instance stopped; no artifact deletion.

**24 November 13:16 UTC: C4/C2 continuation-attacker evaluation RUNNING.**
VM61054688/direct154.64.230.67:20579. Owner306576 runs
`queue_pbs_continuation_attack.py`, two workers: C4-P1 306577 and C4-P2 306651;
C2 both seats follow. Each panel: two passes x32 new D1 handoffs x32 rollouts,
then512 independent frontier continuations. Saved defender openings reused.
33 checks passed; full-size handoff/concurrency smokes passed. GPU100%,13.3GiB
allocated across jobs at verification;44GiB disk free. New report:
2026-11-24_12-40-00_c4_c2_continuation_attacker.md. Dashboard18813 has a
separate construction/scoring panel; browser passed with old results retained.
Current C4/H152 owner303093/scorer303094 and original own-D1 worker299034
are all SIGSTOPped in memory. DO NOT resume them early: user explicitly wants
this new evaluation to finish first. New owner resumes303093/303094 only after
all four panels reach512; their existing owner subsequently resumes299034.
Failures retain the pause. New artifacts under five_search_20261124/
continuation_attack. No rented instance stopped and no old artifacts deleted.
The attacker is a sparse approximate opening optimizer with actual D1 tails,
not a full-game exact BR. Both construction and scoring integrate private hands;
scoring integrates saved-opening terminals exactly and samples only handoffs.

**24 November 12:27 UTC: attacker diagnostics complete; C4/H152 RESUMED.**
Same VM61054688/direct154.64.230.67:20579. Owner303093/scorer303094
were SIGSTOPped11:53-12:27 for the requested finite attacker investigation,
then resumed in place. Original own-D1 worker299034 remains T under that
owner and resumes automatically when the512/seat H152 match finishes.
No opening was rebuilt or deleted. Publisher302929/18813 remains live;
paused display and retained results passed the browser check.
New report:2026-11-24_12-00-00_cached_opening_attacker.md.
17 CPU/CUDA checks, full-C4 float64 check,65536-edge batch sweep passed.
Exact restricted opening BR ~0.2s/seat;32-trajectory P1-attacker/C4-P2
actual-D1-tail pilot finished84.69s; remains inconclusive. Exact-prefix
control reduced pilot variance2.79x. No new full continuation table.
New native mmap scratch arrays are under five_search_20261124/opening_attacker;
original compressed openings unchanged. Compact results/logs downloaded to
artifacts/cached_attacker_results_20261124.tar.gz. A per-game walltime that
straddles the SIGSTOP includes that pause; do not infer compute rate from it.

**24 November 11:36 UTC: requested C4 versus hybrid152k matches RUNNING.**
VM61054688/direct154.64.230.67:20579. Finite owner303093/scorer303094
(`run_pbs_c4_hybrid.py --games512`) temporarily SIGSTOPped five-search
worker299034, retaining every opening/cache in memory. Owner resumes the same
worker automatically on completion or failure; do not launch another scorer.
First real trajectory per seat saved. C4 reuses its exact 4096-update opening,
same committed suffix and projected M; H152 is published152000, not154k.
Artifact subfolder: five_search_20261124/c4_vs_hybrid152. Native zstd loading
passed every existing SHA256 and avoided very slow Python decompression.
Initial slow-loader process was retired; no scores or policy files deleted.
Dashboard publisher302929/18813 has a separate fixed-opponent match panel;
five-policy own-D1 tables remain visible. Loader/runner changes are confined
to the new match script; frozen five-search solver/scorer hashes are unchanged.

**24 November 05:16 UTC: five-candidate overnight queue RUNNING.**
VM61054688/direct154.64.230.67:20579. Supervisor298944 owns production
worker299034 (`run_pbs_five_search.py`). All17 validation tests passed and
all5 full-size smoke receipts exist. C1 observed1024/4096updates,14updates/s,
with verified rolling construction checkpoint written (761MiB). No learning
or old evaluators run concurrently. Do not launch duplicate jobs.
Order C1,C2,C3,C4,C5;64trajectories/seat first pass, then +64/seat per pass
indefinitely. Four lossless opening caches; C1/C3 share their opening.
Dashboard http://localhost:18813 publisher296477: five-candidate panel,
active row, CFR/growth progress, opening ETA, per-seat CIs/zoomable graphs.
Browser checks passed desktop/mobile, axes/zoom/history, no JS errors.
Study folder: artifacts/pbs_sog_learning_lab_20261121/five_search_20261124.
Current settings/report: docs/experiments/showdown_rank6/
2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md.

**24 November 04:38 UTC: C4 full-size smoke PASSED.**
Chunked independent updates plus eager CUDA at >=2M edges resolved memory.
C4:2072809edges,28.293GiB peak,0.592updates/s, exact compressed save/reload.
Smaller trees retain CUDA graphs; budgets/precision unchanged. C5 already
passed. All17 tests passed, including the added graph/eager parity check.
Production NOT launched. Current C4 log:
pbs_sog_learning_lab_20261121/five_search_20261124/c4_large_eager_smoke.log.

**24 November 04:24 UTC: requested C4/C5 full-size smoke tests finished.**
C5 PASSED:264695edges,16growthstages,8finalupdates,4.465GiB solve peak,
compressed save/reload exact. C4 still OOM at final expanded tree in frontier
regret arithmetic (1.55GiB requested,1.36GiB free). Graph-pool release before
selection and CPU staging of prior regrets are deployed; all16 correctness
tests passed again. No reduced edge budget. GPU idle; overnight production
NOT launched. Logs: five_search_20261124/c5_smoke.log and
c4_pool_release_smoke.log under the learning lab. No C4 success receipt.

**24 November cleanup completed with explicit user approval.**
Removed the four listed smoke-cache folders (23.8GiB) and abandoned CALL/M
own-D1 opening checkpoint plus particle bank. Total freed43.72GiB;
53.11GiB now free. All352 retained result/state/query files verified by SHA256
before/after. Preserved84 scored records and183 terminal outcomes (overlapping),
including opening-only terminals; all trajectory states remain. Compact results
backup: artifacts/call_m_results_retained_20261124.tar.gz on laptop.
VM receipt: pbs_sog_learning_lab_20261121/cleanup_20261124/completed.json.
The abandoned CALL/M own-D1 cannot resume without rebuilding the deleted
opening/particle bank. No other old training/table artifacts deleted.

**24 November: five-candidate validation passed; production NOT launched.**
VM61054688/direct154.64.230.67:20579. Old own-D1 evaluator/supervisor were
retired and learner277538 checkpointed then stopped; saved progress remains.
Five-search supervisor296365 failed the initial bitwise numerical test and
is no longer running. User approved tiny numerical tolerances; all16 tests
in tests/test_pbs_five_search.py now pass on CUDA. Full-size C4 memory check
still pending after the memory optimization. Disk has9.4GiB free. User
requested cleanup candidates ONLY: do not delete anything, including smoke
caches, pending approval. No production queue or real-size smokes launched
during this review. Dashboard publisher296477/port18813. Current report:
docs/experiments/showdown_rank6/2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md.
Earlier process/status entries below are historical.

**24 November 02:36 UTC: own-D1 progress display clarified; evaluator unchanged.**
Same VM61054688/direct154.64.230.67:20579. Dashboard publisher is now294595,
port18813; old publisher292855 was replaced. Evaluator293551 and coordinator
293247 continue, learner277538 remains preserved. The display distinguishes
all saved terminal outcomes (P1 54/128, P2 104/128 at this check) from the
ordered score samples (15/seat). Do not insert only fast-finishing trajectories
into provisional win estimates. A CPU-only prefix index is saved as
`matrix_block_d1_20261124/block_M_ownD1/saved_progress.json`; the monitor unions
its indices with later records. No scorer, policy, seed, or manifest changed.
Four monitor checks and the desktop/mobile browser check passed. New files:
`snapshot_pbs_matrix_d1_progress.py` and dashboard/monitor changes only.
The proposed committed-tree/opening-growth comparisons have NOT been launched.

**24 November 01:51 UTC: production CALL/M block own-D1 is RUNNING.**
Coordinator293247 advanced automatically after six CUDA checks, real512-update
bitwise batch-parity check, and successful four-game integration smoke. Worker
293551 is `run_pbs_matrix_block_d1.py --games128 --batch8`, constructing the
4,096-update opening for128 trajectories/seat. Verified1/4096 with1,024,235
edges;13.804GiB peak allocated. Learner277538 is SIGSTOPped, preserved in memory
at human cycle33 labels2745/4096; coordinator resumes SAME process in finally.
GPU memory at check: learner9.8GB, evaluator17.8GB reserved;32GiB disk free
before the production particle bank/checkpoint. The extra artifacts should
use about21GiB. No files deleted; failed smoke artifacts retained. Do not
modify frozen runner/adapter/engine files during scoring: manifests hash them.
New dashboard own-D1 panel18813 is live and clearly separate from fixed-H152.
Experiment report23Nov20:00 has full methods plus launch entry; runner appends
score tables every8 completed paired trajectories. See prior entry for paths.

**24 November 01:50 UTC: CALL/M block own-D1 queue in validation.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Coordinator293247
owns finite `queue_pbs_matrix_block_d1.py`; do not launch another evaluator
or resume learner277538 manually while this coordinator is active. It waits
for16GiB GPU headroom, SIGSTOPs the SAME learner, runs GPU gates and a
32-update two-games/seat integration smoke, then production128/seat own-D1.
It resumes that learner in finally on completion/failure. Source policy is
the frozen23Nov CALL/M block policy, with original4-ply opening and budgets.
All current iterates integrated; eight independent past-state particles;
scoring private draws are independent. Opening mean comes from retained
H152 checkpoint; a new stream saves attacker draws/scoring prefixes.
Fixed physical batch8 for later solves passed real512-update bitwise parity;
varying batch shape had near-tie numerical differences. Opening staysbatch1.
Study folder `artifacts/pbs_sog_learning_lab_20261121/matrix_block_d1_20261124`.
Dashboard18813/publisher292855 now has a separate own-D1 chart with numerical
scores/CIs, preserving H152 and historical panels; browser check passed.
Failed preflights safely resumed the learner (batch-shape parity, memory
headroom and a logging-context collision; addressed). No production strength samples
yet, no existing artifacts deleted or VM lifecycle change. Read queue.json
and status.json for the CURRENT child/stage. Latest experiment MD remains
23Nov20:00 call-matrix-block-resolver; it has a24Nov own-D1 methods section.
Earlier entries below are historical.

**23 November 23:07 UTC: CALL/M block comparison complete; learner running.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Finite queue289555
finished21:21UTC and resumed SAME learner277538; verified running,100%GPU,
human cycle32 collecting. Do not launch a duplicate learner. Dashboard18813
is live. CALL/M blocks versus H152:256/seat, P1 50.466%[49.626,51.306],
P2 50.401%[49.650,51.152], mean50.434%[49.870,50.997]. Fixed-opponent
metric, NOT own-D1. Opening25.83min; full panel34.5min. No clear overall
improvement over historicalA011, with weaker P1 and stronger P2 scores.
Report23Nov20:00 call-matrix-block-resolver MD updated; final result saved
locally in artifacts/matrix_blocks_review_20261123/final_result.json.
Opening checkpoint and indexed states/matches retained on VM. Cycle30 of
original learning has own-D1 gap4.612pp[2.831,6.392]. No run changes/deletions
or instance lifecycle action during this results review. Earlier entries
below are historical.

**23 November 20:45 UTC: finite A011-style CALL/M block experiment.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Original learner277538
has SAVED human cycle30 and is now SIGSTOPped during its pending evaluation;
keep it preserved. New `queue_pbs_matrix_blocks.py` owns the GPU and resumes
that same process after its finite stages, removing only its STOP_AFTER_CYCLE
marker. Do not launch another learner or resume277538 during the study.
Ownership/queue/status files: learning-lab `matrix_blocks_20261123`.
Dashboard18813 has a separate fixed-H152 panel and retains own-D1 history.
15 CUDA checks and browser checks passed. Full4-ply opening:1,024,235 edges,
12.9GiB,0.346s/update (~24min for4096, before scoring overhead), fits beside
the learner's2.2GiB. Queue:64-update4/seat smoke, then4096-update256/seat
H152 comparison, independent hidden linear iterates per whole block,
batched later roots, integrated hands and hybrid rollout controls. No root
gadget or neural leaf; frozen projected cycle21M. Opening checkpoints and
trajectory states saved. Report23Nov20:00 call-matrix-block-resolver MD.
No deletion or rented-instance lifecycle change. Earlier entries historical.

**23 November 19:10 UTC: CALL/M diagnostics complete; original learner resumed.**
Same VM61054688, direct154.64.230.67:20579, arena_key. All14 finite stages
finished19:07:25 with no worker failure. Same learner277538 resumed19:07:58,
unchanged indefinite recipe/replay/Adam/current cycle; verified CUDA100% and
19.5GiB used,~59GiB disk free. Do not launch a duplicate learner. Dashboard18813
publisher287627 and existing tunnel are live; historical study panels remain.
Old range watchdog282565, owner283681 and scorer283780 were retired after their
user-requested pause. Their files, saved opening and88/seat scores remain; no
artifacts deleted. Range ownership is marked retired/resumed to prevent a
stale watchdog restart. No rented-instance lifecycle change.

Study `matrix_structure_20261123` has completed queue/score/audit/handoff JSON.
Compact final evidence202KiB downloaded and SHA256 verified; large diagnostic
model/opening tensors remain on VM. Report23Nov17:23 matrix-call-hypotheses MD
and `docs/explainers/learned_continuation_matrix_and_call.md` include findings.
Greedy requery is5.22pp worse than explicit frontier CFR on the paired64/seat
panel[1.97,8.47]; mandatory refits and prior-fixed choice also fail to match the
reference. No new neural experiment or training-recipe change was made.
Current cycle's wall time includes long pauses; it is not active GPU time.
Earlier status entries below are historical.

**23 November 18:38 UTC: finite CALL/M mechanism study owns the GPU.**
Same VM61054688, direct154.64.230.67:20579, explicit arena_key. User requested
pausing range scoring and approximately two hours of hypothesis tests, starting
17:23UTC. Old range watchdog282565, supervisor283681 and scorer283780 are all
SIGSTOPped. Learner277538 remains preserved in memory. Do NOT resume the old
range watchdog: its wall-clock deadline may have expired while paused.
Coordinator285744 runs `queue_pbs_matrix_structure.py`; current child286692
scores mandatory-continuation refitting. New study folder is
`artifacts/pbs_sog_learning_lab_20261121/matrix_structure_20261123`, with
`ownership.json`, editable`jobs.json`, `queue.json`, `status.json` and indexed
scores/saved openings. Coordinator has a19:09UTC safety deadline; it preserves
progress but does not automatically resume the learner. Confirm final handoff
before leaving. Dashboard18813 publisher286593 shows this study and earlier
results. Reference opening and64 duplicate trajectories matched bit-for-bit,
so the saved256/seat projected4k control is reusable. No artifact deletion or
VM lifecycle change. Report23Nov17:23 matrix-call-hypotheses MD; explanation
`docs/explainers/learned_continuation_matrix_and_call.md`.

**23 November 15:02 UTC: range-evaluation speed audit complete; same scorer running.**
Instance61054688/direct154.64.230.67:20579/arena_key unchanged. Scorer283780,
supervisor283681 and paused learner277538 retain their original state. Short
bounded probes SIGSTOPped and resumed the scorer in memory; opening, anchor
caches and scores preserved. Last check P1 panel8, P2 panel3, GPU100%.
99.8% of the first six trajectories' time was new policy construction.
GPU value/occupancy DP dominates; launch batching did not help. Exact prefix
skipping tested80 matrices bit-for-bit in both seats,1.02–1.23x throughput.
`pbs_last_claim_live_suffix.py` and updated iterative service are staged for
FUTURE launches; current scorer retains its loaded original implementation
to avoid losing expensive caches for a modest speed gain. Do not mistake
staged code for the active worker's execution. More aggressive cropping and
thread-layout changes were NOT adopted due changed full M values. Evidence
`range_iterative_20261123/speed_audit_*.json`, copied locally; report23Nov14:00
MD has the full audit/algorithm explanation. No settings, deadlines, VM
lifecycle or artifacts changed/deleted. Original learner auto-resume remains.

**23 November14:22 UTC: finite iterative-range study owns the GPU.**
Same61054688/direct154.64.230.67:20579/arena_key. Original learner277538 is
SIGSTOPped in memory during human cycle29; do not resume or restart it manually.
Supervisor283681 runs scorer283780, recovery watchdog282565. New directory
`artifacts/pbs_sog_learning_lab_20261121/range_iterative_20261123` holds
`queue.json`, `ownership.json`, `production.log`, convergence/validation files.
Plan:128 refreshed-belief compact updates at each frontier,4096 opening/512
later outer updates,4096 growth edges,128 own-D1 trajectories per seat. Saved
openings and append-only indexed scores; original learner resumes automatically
after completion/failure. Six-hour safety ceiling, no indefinite new study.
GPU arithmetic/conditional-gradient checks, exact suffix-indexed payoff and
reset checks passed;7 local tests passed. Opening constructing at review,
100%GPU,~8GiB headroom beside paused learner;58GiB disk free. No deletion.
Dashboard18813 publisher283865, same tunnel, updated to show this study and
retains earlier comparisons. Report23Nov14:00 iterative-range-continuations MD.
Older status entries below are historical.

**23 November13:30UTC: overnight queue complete; original learning running.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Range scorer finished
06:17:16 on first attempt; projected64k reached512/seat07:02:50, projected256k
07:50:33. The SAME learner277538 resumed07:50:33 and has completed human
cycles25-28; cycle29 collecting at review. GPU100% at check,58.9GiB disk free.
Do not restart the completed overnight coordinators or launch competing work.
Dashboard18813/publisher281507 remains live. Laptop report mirror30216 retains
individual results/CIs; compact overnight evidence416KiB downloaded+SHA checked.
Range one-pass candidate gap17.107pp[13.646,20.568] failed; projected64k/256k
gaps2.637pp[1.721,3.553]/1.884pp[1.012,2.756]. Continued learner cycle28 gap
3.407pp[1.898,4.916]. Detailed analysis in23Nov05:45 range-continuation MD;
opening figure refreshed. No training/code/schedule changes during review,
no artifacts deleted or VM lifecycle changes. Prior entries are historical.

**23 November 06:00 UTC: independent-range study running; overnight handoff verified.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Coordinator281347,
scorer281349, recovery guard281348. Original learner277538 remains SIGSTOPped
in memory, preserving its replay/optimizer/current cycle. Do not resume it or
launch competing CUDA work. Retired old raw-control scorer278791, owner277857
and guard277970; their scores and openings are retained.

New study `range_leaf_20261123`: each frontier has its OWN PBS and compact
continuation matrix; no belief pooling. One frozen-reference-occupancy backward
improvement pass, exact fixed-policy payoff, then fresh outer CFR+. Approximate
continuation policy, not a compact-game equilibrium. Batch4 selected by sweep.
Production opening completed:6647edges,4096updates,92.29s;5641 distinct M
matrices cost10.90s. Both seats are scoring; no errors, about60GiB disk free.

Overnight: new candidate128 trajectories/seat, then saved projected64k/256k
to512/seat, then SAME indefinite learner automatically. Raw4k extension stays
stopped. Saved-opening/seed-prefix preflight passed05:57. New supervisor retries
once from saved scores, has a progress watchdog, and releases the scorer before
handoff. Recovery has a4h study limit; precision has its existing guard/finally.
Inspect `overnight_queue.json`, `ownership.json`, `production.log` in the study.
Dashboard18813 shows individual CIs and retains historical panels; tiny smoke
is excluded from strength comparisons. Report:23Nov05:45 range-conditioned
continuation MD. No deletion or VM lifecycle change. Earlier entries are history.

**23 November05:15 UTC: exact-leaf study complete; precision queue resumed; dashboard fixed.**
Worker279023 finished the finite study and restored the original precision
stack automatically. Coordinator277857 and scorer278791 continue raw4k toward
256/seat, then larger openings toward512/seat. Learner277538 is still preserved
in memory pending that queue. Same61054688/direct154.64.230.67:20579.
Only publisher276162 was restarted for a dashboard fix; new publisher279285
on18813. It now retains historical opening/fitting comparisons across study
switches and displays partial per-seat scores/CIs from append-only match logs.
Browser checks passed: saved64k/256k rows, live/pending seats, refresh, zoom,
mobile, no JS errors. Experiment code and running scorer were not changed.
Nov10 exact leaf128/seat: P1 42.500%, P2 49.841%, gap7.660pp[5.088,10.232];
12.38min scoring plus95.34s opening. Local result JSON and the23Nov04:23:29
experiment MD are updated. No deletions or VM lifecycle changes.

**23 November04:58 UTC: bounded exact-leaf study; precision queue paused in memory.**
User explicitly authorized pausing evaluations for the November10 exact continuation
matrix and a quick supplied-range compact-game pilot. Same VM61054688/direct
154.64.230.67:20579/arena_key. Study worker279023 owns GPU; learner277538,
precision coordinator277857, original watchdog277970 and scorer278791 are
SIGSTOPped. Do not resume any of them manually while the study runs.
Study dir21Nov lab`last_claim_leaf_20261123`; `job.json`, `pause.json`,
`status.json`, `worker.log`. New recovery watchdog278914 restores ONLY the
precision stack after completion/failure or 90min from04:50:43; original
precision coordinator later restores the learner. No progress discarded.
Dashboard18813 uses this finite study; no server restart. Exact Nov10 backup
already verified (0.0297s, zero difference from saved weighted payoff).
Four2,048-update range pilots followed by frozen-leaf own-D1,128/seat,
4,096 opening and512 later updates,4,096 growth edges. All saved atomically.
See23Nov04:23:29 last-claim-game-plan MD execution log. No deletions/lifecycle.

**23 November04:05 UTC review: precision queue healthy, no schedule changes.**
Coordinator277857 is on job6/10, projected256k extending128 to256/seat (P1
243/256 at04:04:59). Projected64k completed256/seat: gap2.821%[1.542,4.100].
Other completed panels128/seat: projected256k0.958%, projected4k4.088%,
raw4k5.159%. Sample counts differ; paired comparison uses common128 seeds.
Same VM61054688/direct154.64.230.67:20579; learner277538 remains intentionally
SIGSTOPped, watchdog277970 and coordinator alive. Do not launch competing work.
Same final targets512/seat for larger openings,256 for controls; automatic
resume remains scheduled. Local evidence/report/figure refreshed.

**23 November02:26 UTC: saved-opening precision extension running.**
Same VM61054688/direct154.64.230.67:20579/arena_key. Coordinator277857 owns
the GPU; learner277538 is SIGSTOPped in memory during human cycle25 labeling.
Do not resume/restart another learner while the scorer is active. Finite plan:
projected64k and256k to512 public trajectories/seat, projected4k and raw4k
controls to256/seat. All reuse their exact saved openings, model and seed
prefix; first complete128 and256 panels before extending larger arms to512.
Study directory21Nov lab`opening_idea_study_20261122`; read`precision_queue.json`
and`status.json`. Scoring verified beyond original64 samples at02:26.
Coordinator resumes the SAME learner in finally. Recovery watchdog277970
replaces277858, handling transient empty proc cmdline; max9h safety window.
No solver code/settings changed. Expected5–6h scoring, results on18813;
publisher276162 and tunnel unchanged. Per-block summaries in`precision_results.md`
and`.json`, original64 results preserved. Main MD22Nov22:59:05 explains the
behavior changes and extension plan. ~60GiB free. No deletions/lifecycle action.

**23 November02:00 UTC: opening study complete; original learner resumed.**
Both finite coordinators completed normally. All four64/seat actual-D1 screens
are saved: existing4k gap5.419%, projected4k3.757%, projected64k1.273%,
projected256k2.637%, with wide CIs. Uniform full-four-ply128-update probe
SUCCEEDED (1,024,235edges,22.55GiB allocated,93s); no OOM. Do not mistake its
older `memory_gate.json` for the final full-GPU outcome.
Same VM61054688/direct154.64.230.67:20579/arena_key. Learner277538 resumed
at01:36:22 from its own checkpoint/Adam/replay, unchanged indefinite recipe.
Human cycle24 saved/evaluated; cycle25 collecting/labeling (verified01:53).
Full-GPU coordinator removed its owned STOP_AFTER_CYCLE. Do not launch another
learner. Dashboard18813/publisher276162; ~60GiB free. Completed study report
22Nov22:59:05 now includes score/paired-CI tables and refreshed figure. Compact
study evidence and latest learner score log are downloaded locally. No deletion.

**22 November23:00 UTC: finite opening/fitting study; learner preserved in memory.**
23:12 update: follow-up coordinator276764 has requested STOP_AFTER_CYCLE.
After supervisor276159 finishes its finite screens and resumes the preserved
worker, human cycle24 finishes/saves/evaluates.276764 then runs larger isolated
full-GPU opening probes and restores the SAME indefinite learner with--resume.
Read`full_gpu_followup.json` and`full_gpu_resume.json` in the study folder;
do not manually clear its owned boundary marker or launch another job.
Same61054688/direct154.64.230.67:20579/arena_key. Coordinator276159 owns the GPU,
temporarily SIGSTOPping learner274864 in cycle24. Watchdog and `finally` resume
the same process automatically after the study. Do not restart another learner.
Outputs in21Nov lab`opening_idea_study_20261122`: check`queue.json`,`status.json`
and the pause/resume receipts. Frozen human21 raw/projected fitting candidates;
64k/256k opening expansions and full-four-ply memory/time probe; normalized own-D1.
CPU compact-opening parity passed; exhaustive relevant-row CUDA gate passed.
No learner source or artifacts changed/deleted. Dashboard publisher276162 on18813,
same local tunnel. Report:22Nov22:59:05 opening-scale-and-fitting-idea-study MD.

**22 November20:25 UTC: fitting review complete; learner resumed unchanged.**
Same VM61054688/direct154.64.230.67:20579, worker274864. Human cycles18–21
completed; cycle22 labeling. A read-only saved-model audit and two short GPU
fits found a raw-payoff versus clipped-search fitting mismatch. Projected
fitting improves held-out errors but has no new D1 result and is NOT adopted.
Diagnostic models/results:21Nov lab`matrix_fit_review_20261122/`.
The worker was preserved in memory20:24:11–20:25:07 and resumed automatically;
verified advancing afterward. No labels/checkpoints were lost, no deletions.
Report:22Nov20:22:37 coherent-continuation-fitting-review MD. Production
settings and indefinite schedule below remain current. Dashboard18813's
fitting view now separates fresh before/after pairs from the fixed test.

**22 November14:32 UTC: richer-teacher indefinite learning is running.**
Verified14:35: human cycle18 has advanced to6/48 collection games,5986 queries;
CUDA active, no failure. Live dashboard browser/zoom checks passed.
VM61054688/direct154.64.230.67:20579, explicit arena_key, unchanged5090.
Detached worker274864: `scripts/run_pbs_sog_matrix_cycles.py`, tag
`matrix_cycles_richer_20261122`, source`matrix_cycles_repeat/checkpoint.pt`
(completed human cycle17). `--cycles 0`: no scheduled stop.48 games/cycle,
4096 labels,4000 Adam steps, relative-reach teachers with16384 growth edges,
128 adaptive256 teacher updates, batch24/mixed-span8. Played search remains
4096 opening/512 later updates and4096 growth edges; no payoff smoothing.
Own normalized actual-policy D1,128 trajectories/seat, at human cycles18,20,22…
Every cycle saves its policy and rolling model/replay/optimizer checkpoint.
Source SHA256 and module hashes are in the new tag's`worker.json`.

Finite screens found no convincing strength benefit from larger early search
or four-model payoff mixing. CPU/CUDA parity gates passed; memory repair kept
policies/values bit-exact. Richer-teacher batch48/64 exhausted memory in isolated
tests; batch32 and24 passed,24 selected for headroom. Three-cycle real-GPU
learning/save/skipped-eval/resume smoke passed. All study artifacts retained in
`matrix_recipe_screen_20261122` under the21Nov learning lab. No deletions.
Dashboard publisher274483, port18813; local tunnel11344 remains in place.
`dashboard_active.json` selects the new tag; charts retain historical scores.
About60GiB free. Report:22Nov12:35 coherent-continuation-recipe-screen MD.
Old run's STOP_AFTER_CYCLE remains set; do not restart it or launch competing
CUDA work. Prior status entries below are historical.

**22 November13:40 UTC: cycle17 paused cleanly; finite recipe studies active.**
Same VM61054688/direct154.64.230.67:20579. Learner271674 completed cycle17
and its128/seat D1 at13:14; `matrix_cycles_repeat/checkpoint.pt` is preserved.
Coordinator272505 now owns the GPU. GPU gates and192-input matched teacher
probes passed. Fresh baseline scoring is complete; `early16k` is running,
then `mean4`. Inspect `matrix_recipe_screen_20261122/queue.json` and
`status.json` under the21Nov learning lab. Dashboard publisher272676 on18813
shows the studies. No production learning resumes until recipe selection;
the authorized task must finish by launching and verifying an indefinite run.
The scoped follow-up bundle is staged but NOT applied. It contains additional
timing/resume checks and fitting-cache changes; inspect local latest source
before applying, because further local updates are being prepared. About60GiB
free. No deletion or instance lifecycle action.

**22 November 12:48 UTC: recipe studies authorized; boundary pause queued.**
On VM61054688/direct154.64.230.67:20579, learner271674 finishes cycle17 and
its own-D1 evaluation, then honors `matrix_cycles_repeat/STOP_AFTER_CYCLE`.
Coordinator272505 waits for normal completion, verifies the staged bundle,
preserves previous source, then runs GPU correctness gates, matched teacher
probes, and fresh-seed D1 screens of the frozen model, larger early search and
four-model payoff smoothing. Study folder is
`artifacts/pbs_sog_learning_lab_20261121/matrix_recipe_screen_20261122`;
inspect `queue.json`, `status.json` and candidate logs. No competing CUDA work.
Dashboard18813 will show studies after the coordinator restarts its publisher.
The user authorizes testing the proposed changes and then ending with another
indefinite learner, whose selected recipe is still pending study evidence.
Report:22Nov12:35 coherent-continuation-recipe-screen MD. About60.5GiB free.
No deletion or VM lifecycle change. The staged source applies only after the
old worker has completed; further local fitting-cache edits are not yet synced.

**22 November 03:56 UTC: indefinite learning authorized and queued.** The user
explicitly removed the cycle8 endpoint. On61054688/direct154.64.230.67:20579,
worker271219 is completing human cycle8 with48 collection games. New coordinator
271594 waits for this cycle and its evaluation, then resumes the same tag,
checkpoint, optimizer and replay with `--cycles 0`: an unbounded cycle iterator.
48 games,4096 labels,4000 fitting steps and128 own-D1 trajectories per seat
after every cycle remain unchanged. No new depth or solver settings. Inspect
`matrix_cycles_repeat/collection_transition.json` for the eventual new worker
PID; no competing CUDA job. Current free space about61GiB. Dashboard18813 now
shows ongoing learning without a final-cycle denominator. Four scheduler tests
passed, including indefinite handoff and rejection of an unevaluated checkpoint.
Earlier finite-stop instructions below are superseded by this authorization.

**22 November 01:57 UTC: approved cleanup complete; 48-game transition queued.**
On VM61054688 (154.64.230.67:20579), removed only the 14 approved files,
55.94 GiB allocated, leaving about61.1 GiB free after delayed reclamation.
Fresh SHA256 verified the two laptop archive copies before their VM copies
were deleted. Keep all mean opening policies, metadata, scores and model
checkpoints; the extra2v5 continuation columns were not deleted. Receipt:
`artifacts/pbs_storage_cleanup_20261122/receipt.json` (also downloaded locally).
Retired obsolete SIGSTOP workers82989 and220711 before deleting their caches;
retirement markers explain the necessary rebuild before old evaluations resume.

Learner270482 continues cycle6 and its evaluation, then honors STOP_AFTER_CYCLE.
Coordinator271106 (`scripts/queue_pbs_matrix_games48.py`) waits for normal exit,
then resumes the SAME checkpoint/replay/Adam and tag for cycles7–8 with48 games,
4096 labels and the other settings unchanged. Its live receipt is
`matrix_cycles_repeat/collection_transition.json`; do not launch a competing job.
The authorized endpoint remains human cycle8. Dashboard271159 on18813 now
shows both the current recipe and queued transition. No VM lifecycle change.

**21 November23:55 UTC: five further coherent-model cycles running.** User
authorized continuing the unchanged larger-data recipe; this new finite run
extends beyond the preceding midnight research window. VM61054688, direct
154.64.230.67:20579/arena_key. Worker270482 resumes cycle3's model/Adam/replay
and runs cycles4–8,128 own-D1 trajectories/seat after each. Artifact folder
`artifacts/pbs_sog_learning_lab_20261121/matrix_cycles_repeat`; exact command and
source hashes inworker.json. Dashboard270575 is on18813; hidden laptop tunnel
11344 via`scripts/tunnel_pbs_sog_matrix.ps1`. Browser interaction/score checks
passed. At23:55 collection completed12/12 games with12,244 queries.5.4GiB free;
expected incremental storage below1GiB. No deletion or VM lifecycle change.
Depth/richer-frontier proposals are discussion only; old production learners
remain paused. Stop after cycle8 for review; do not launch a competing CUDA job.

**21 November 23:10 UTC: finite laboratory queue complete.** VM61054688,
direct154.64.230.67:20579/arena_key. `matrix_scale` finished22:55:41 without
failure. `matrix_cycles_mixed_large` cycle2 (third learning update) produced4096
labels and scores47.883%P1,50.061%P2 on128/seat, own-D1 gap2.056pp. Normalized-D1
initial-model confirmation256/seat gives46.094%P1,48.783%P2, gap5.123pp.
Hybrid152 same-scorer gap4.892pp. Compact results downloaded to the laptop and
reported in21Nov13:10:49 small-learning-studies MD. No new learner was started;
old production processes remain paused.5.5GiB free. No deletions or VM lifecycle
changes. Inspect live processes before any launch; earlier queue notes are historical.

**21 November21:23 UTC: larger-data finite study queued.** SameVM61054688,
direct154.64.230.67:20579/arena_key. Mixed-claim teacher benchmarks and repaired
CALL-floor GPU parity passed. Queue269383 finishes full mixed-learning/resume
smokes. Coordinator269962 (`matrix_scale`) waits for it, then an adaptive-teacher
smoke, one4096-label learning cycle (128–256 teacher updates,batch64),128/seat
own-D1, and256/seat confirmation of the initial explicit-choice candidate.
Hybrid152 calibration completed256/seat:46.099%P1,49.008%P2. Previous production
learners remain paused. About5.9GiB free; no deletions or VM lifecycle changes.
The finite research authorization ends00:00UTC22Nov. Inspect live status;
earlier queue descriptions below are historical.

**21 November20:26 UTC: finite studies restarted after an assertion.** All previous
follow-up coordinators exited when the message-model inference gate failed at
20:12. Queue268447 now runs independent `choice_speed` timing/budget studies.
Cause identified: the experimental actor-CALL-floor constraint divided an
ulp-sized mean adjustment by zero remaining utility room, flipping off-support
counterfactual values. Local four-test regression passes; GPU parity is next.
The explicit matrix-continuation model does not use that constraint. Historical
floor scores must retain pre-fix provenance. Same VM61054688/direct endpoint
154.64.230.67:20579, no production restart/deletion/lifecycle changes.

**21 November19:38 UTC: numerical audit finished; learning resumed.** Priority
guardian265755/child265756 completed19:32 and SIGCONT'd matrix-cycle worker263304.
No VM pause. Audit found one changed exact-tie hand across16 tested contexts,
no skipped certain CALLs; whole-game confirmation still required. Future lab
evaluators use normalized float64 rows and1e-12 earliest-action ties, with
`stableD1` tags; historical scores and the already-running matrix cycles retain
legacy provenance. Same sequential queue/VM below; inspect before new work.

**21 November19:18 UTC: finite research continues until midnight.** Same61054688,
direct154.64.230.67:20579/arena_key.262526 runs the second explicit-continuation
learning cycle; first cycle own-D1 gap2.93pp on32/seat, not a significant gain
over its matched starting panel. Starting model confirmed5.29pp on128/seat,
versus CALL11.97pp; paired reduction6.68pp[3.61,9.75]. Old learners stay paused.
Sequential coordinators:262820 compact_recovery;262836 coherent_followup;
264145 interior_audit (including matched hybrid calibration);264726 choice_speed;
264743 bayesian_capacity (10min fitting cap);265355 mixed_teachers.
Inspect live state before any additional job. Each coordinator waits for its
predecessor; none should compete for CUDA. Results/logbook remain in the
21Nov13:10:49 small-learning-studies MD. About6.9GiB free; no deletions/rentals.

**21 November 18:10 UTC: finite laboratory queue updated.** VM61054688 stays
at154.64.230.67:20579. Coordinator262526 is tightening the CALL reference to128
own-D1 trajectories/seat, then runs the explicit learned-continuation batch gate,
full smoke, and two learning cycles. Coordinator262820 waits for it, then reruns
the compact-policy pilot with corrected tiny-mass normalization and proceeds to
range-summary/message-model tests. Coordinator262836 then runs simple analytic
continuations, compact matrix fitting and terminal-tail timing. Inspect live
state: earlier259042/259689/260218/261940 queues ended after the compact pilot's
assertion. No old production learner resumed. The explicit-choice candidate is
confirmed at5.29pp own-D1 gap on128/seat and backed up locally with matching SHA256.
User authorization remains adaptive finite research until00:00 UTC22 November;
no deletions, rental or VM lifecycle changes.

**21 November: laboratory confirmation takes priority.** On VM61054688,
finite structural queue258102 is finishing the 16,384-extra-edge CALL control.
New queue260888 waits for it, then extends the promising explicit-choice
candidate from32 to128 own-D1 trajectories/seat and scores its instantaneous-
choice ablation. Waiting coordinator259042 (`last_claim`) is intentionally
SIGSTOP;260888 resumes it only after successful confirmation. Queues259689
(`range_summary`) and260218 (`messages`) follow. These are laboratory jobs;
the old production learners remain paused. Inspect live state before changes.
Candidate screen: explicit CALL-or-learned-payoff frontier, gap3.48pp on32/seat;
confirmation is required. No deletions or VM lifecycle changes authorized.

**21 November16:07 UTC: laboratory extended until midnight UTC.** User explicitly
authorized more ambitious adaptive experiments until00:00 UTC22 November unless
interrupted. SameVM61054688/direct endpoint154.64.230.67:20579/arena_key. Old
learners remain paused. Finite coordinator256923 currently runs two fresh-data,
CALL-constrained learning cycles (`cycles_floor`, worker257433), with own-D1
after each; inspect live state before any new GPU job. Lab report remains
`docs/experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md`.
No rental, deletion or VM lifecycle changes authorized by this extension.

**21 November 14:08 UTC: bounded learning laboratory, not an indefinite restart.**
User authorized about four hours of adaptive studies from13:10 UTC.
VM61054688 remains at154.64.230.67:20579 with arena_key. Both old SoG learners
remain paused; suspended82989/220711 remain untouched. Current finite queue250112
is running expanded CALL-target collection, then cold output-model screens and
neural-teacher checks. First six fits and two actual-policy D1 screens are done.
Artifacts `artifacts/pbs_sog_learning_lab_20261121`; report
`docs/experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md`.
Follow-ups depend on findings. No artifact deletions or VM changes. Inspect live
state before scheduling anything; the original18812 dashboard describes the paused
cold learner, not these finite laboratory jobs.

**21 November 13:06 UTC: cold SoG run paused at user request.**
`artifacts/pbs_sog_cold_20261121/PAUSE` caused learner246759 to save its
checkpoint and exit normally. Round0 collection stopped after18/32 trajectories:
6268 distinct pending PBSs,3354 early/2894 middle/20 late; no production labels
or fitting yet. Round-1 H152 and own-D1 evaluations completed and are retained.
Dashboard18812 remains available. Discuss bounded small learning experiments
before launching replacement work; no new experiment launched during this pause.

**21 November 12:51 UTC: cold SoG learning restart.** Old learner237136 is paused
at `pbs_sog_20261120/PAUSE`; round18 checkpoint retained. New learner246759 runs
`scripts/run_pbs_sog_v2.py` indefinitely on VM61054688, current direct SSH
154.64.230.67:20579 with arena_key. Output `artifacts/pbs_sog_cold_20261121`;
dashboard246842 on18812; local persistent tunnel `scripts/tunnel_pbs_sog_cold.ps1`.
Fresh network, no A011/replay seed;32 self-play trajectories, up to4096 distinct
teacher labels, actual intermediate-CFR-input capture, history-grouped holdout,
65,536 replay,2000 fit steps. Same growing/gadget policy:4096 opening/512 later;
512 teacher updates before claim40,256 after, refresh1. Batch32 before claim16,
64 elsewhere; persistent occupancy-aware queue. H15216/seat eachround, ownD132/seat
every2; both evaluated before learning. Numerical/bit-exact capture gates and
complete two-round cold smoke with fresh-process resume passed.7.4GiB free;
compact checkpoints,2GiB disk guard,no deletions. Historical suspended82989 and
220711 untouched. Report:
`docs/experiments/showdown_rank6/2026-11-21_12-23-23_sog_cold_batched_learning.md`.
Always inspect live state; the launch receipt alone does not establish progress.

**21 November: dashboard-only benchmark correction.** SoG dashboard PID238327
replaces236536 on18811. Split throughput lines by CFR update count, refresh and
inference chunk: previous chart mixed32/64-update sweeps. Learner237136 remains
running, unchanged. Previous monitor source retained in
`artifacts/pbs_sog_20261120/monitor_before_budget_chart_fix.py`.
Local interactive explanation: `docs/explainers/sog_growing_resolver.html`.

**21 November 00:28 UTC: SoG-inspired learning launched; old evaluation paused.**
VM61054688, ssh7.vast.ai:25136, RTX5090. New worker237136 runs
`scripts/run_pbs_sog.py`, output `artifacts/pbs_sog_20261120`; dashboard236536
on18811 (local tunnel18811). Twelve correctness tests, real-model float64 parity,
batch sweeps through128, production-budget scoring, complete learning smoke and
fresh-process resume passed. New deterministic average-policy resolver; it does
not approximate a historical private-iterate agent. Initial actual D1 is weak
(about12.88pp gap on8 trajectories/seat); learning has to improve it.
4,096 opening /512 later /512 teacher updates; two16-update growth passes,
4,096 extra edges; batch64 cap; refresh1;16 self-play trajectories, up to1,024
labels,1,000 fitting steps/round. H15216/seat every2 rounds; own-D132/seat every4.
Indefinite, atomically resumable, source/recipe pinned;2GiB disk guard. About7.7GiB
free at launch. Source archive and numerical/throughput evidence saved beside run.
Old coordinator220711 remains SIGSTOP; worker230195 finished its current game
and exited on PAUSE. Old scores/openings/prefixes retained and report updated.
Old82989 remains suspended and untouched. Do not resume it or terminate it.
No artifact deletion or VM lifecycle change. New experiment:
`docs/experiments/showdown_rank6/2026-11-20_23-40-00_sog_growing_resolver.md`.
Read live state before further operations; launch is not evidence of progress.

**20 November 17:42 UTC: full-path tensor-lifetime repair; queue resumed.**
VM61054688, ssh7.vast.ai:25136. Coordinator220711 / child220712 continue
`learned_gsg_o4096_m2048_v2`; dashboard220777 on18810. The 15:27 failure was
another OOM, at the start of the fresh-attacker opening replay. All64 completed
first-stage scores survived. Previous isolated-root tests missed the opening's
full transient memory peak. Reach/leaf gathering, backup products, averaging
and normalization now use bounded temporaries; unused tensors are released at
last use. Opening callbacks release newly created attacker query engines while
preserving cached answers. Policies, budgets, frozen A011, sampling and precision
are unchanged.40 CPU/CUDA tests pass; archived-engine policy/belief/regret/average
comparisons are bit-exact in both float32 and float64. Production-size regression:
2,048,470 edges,246x246 hands,16,384 neural batch, real fresh-attacker callbacks,
prefix save/load, checkpoint restore and full moment export; peak allocated
19.89GiB, peak reserved21.41GiB. Temporary checkpoint decompression uses /dev/shm
only with ample free shm and host RAM; no artifact deletion. Source/receipt
backups, saved-score hashes and evidence: `pbs_repair_20261120/lifetime_fix`.
Small evidence archive and updated experiment report are verified on the laptop.
Old82989 remains SIGSTOP and owns6.12GiB GPU memory; do not resume or terminate.
Release17:41:26; production fresh-opening setup17:42:25. Verified advancement
to64/4096 at17:45:44,158.9s elapsed,19.62GiB peak allocated and3.62GiB free.
This is about2.35s/update after startup; the full fresh opening is still running.
All64 saved scores retained; browser shows Evaluation running with working zoom.
Read live status.

**20 November 14:56 UTC: repair queue resumed with bounded GPU memory.**
VM61054688, ssh7.vast.ai:25136. Coordinator209409 / child209410 resume
`learned_gsg_o4096_m2048_v2`, same4096/2048/512 budgets, frozen A011 and seeds.
14:09 failed in frontier ranking; a14:48 restart exposed graph-setup OOM.
Release graph pools before eager ranking/export; offload unused frontier state;
large solves use GPU eager arithmetic with lossless host residual caches and
30% graph-memory headroom. Smaller solves keep CUDA graphs. Uniform initialization
avoids unnecessary large normalization arrays.29 CPU/CUDA tests pass, including
bit-exact float32/float64 graph-versus-host-cache policy and belief parity.
Largest saved root: peak reserved17.93GiB,91.21s probe; previous24.11GiB.
107 unfinished saved prefixes inventoried.55 completed scores retained at
restart. Source receipts/backups: `pbs_repair_20261120/frontier_fix` and
`memory_plan`. Old82989 remains SIGSTOP; do not resume or terminate it.
Dashboard210059 on18810 is rewritten with labelled interactive charts,
whole-game counts, queue, explicit attack scope, and actual child errors.
Local browser verified zoom persists through refresh and resets both axes.
Experiment MD now begins with a plain-language overview. About8GiB disk free;
The saved checkpoint expands to6.93GiB and fits the7.96GiB free temporary space.
At15:02:51, child209410 was at320/1658 selected updates onH152_p2_0013,
past the earlier setup failures. Large-root eager timing is about0.9s/update;
the resumed full game is not yet complete.55 finished scores remain intact.
No artifact deletion, VM lifecycle changes or learning restart. Read live status.

**20 November 13:43 UTC: GSG runtime memory fix validated; queue resumed.**
VM61054688, ssh7.vast.ai:25136. Coordinator203973 / child203974 resumed the
unchanged repair queue at13:41:54. A second failure at13:23 was a reproduced
CUDA OOM: sampled-policy copies overlapped an unused final update and retained
attacker workspaces. Export now stops at its pre-update boundary, idle query
engines are released, graph cleanup synchronizes, and warm-up streams are reused.
25 CPU/CUDA gates, exact saved-score replay and32 native stress cycles passed.
Original08:51 SIGSEGV cause remains unconfirmed. Native traceback logging and
one fresh-process retry per phase are enabled; Python/OOM errors still stop.
Original manifest/source backups and runtime validation are under
`pbs_repair_20261120/runtime_fix`; no model/recipe/seed or opening changes.
Old82989 remains SIGSTOP. About8GiB free. No deletion or VM lifecycle changes.
Dashboard18810 remains live; check current status before operations.

**20 November 13:16 UTC: GSG repair evaluation resumed after native crash.**
VM61054688, ssh7.vast.ai:25136. Previous child exited -11 at08:51UTC; no
Python traceback identified the cause. Coordinator201077 / child201078 resumed
the identical `learned_gsg_o4096_m2048_v2` queue at13:11 with
`PYTHONFAULTHANDLER=1`, passed the failed record and continued CUDA scoring.
Opening mean, rolling checkpoint, all sampled prefixes and completed scores
were retained.42 scores at review:11/seat versus the old GSG short attacker,
10/seat versus hybrid152k; fresh-attacker and new A011 confirmation still pending.
GPU observed at100% utilization; about8GiB disk free. No policy/source changes,
deletion or VM lifecycle changes. Original82989 remains SIGSTOP. Native-crash
cause remains unconfirmed; read live status before operations. Results review
is in `2026-11-20_04-20-00_gsg_handoff_repair.md`. Dashboard18810 is live.

**20 November 06:11 UTC: overnight GSG repair evaluation relaunched.**
VM61054688, ssh7.vast.ai:25136. Coordinator175145 runs
`queue_pbs_repair_overnight.py`; first child175146 builds/scores the complete
`learned_gsg_o4096_m2048_v2` policy. Frozen A011 learned leaves, modified CFR-AVG,
4096 opening /2048 middle /512 late updates, refresh4, inference chunk16384,
original1e-4 hand compression, four-ply base with staged GSG expansion.
All12 initial correctness tests and the complete workflow smoke passed. Two
additional CPU/CUDA tests verify memory-bounded frontier selection and state
restoration. Full-size opening timing:4 updates in5.85s; peak23.02GiB.
Chunk65536 failed memory gate. Initial production launch failed during branch
selection, before scoring: fixed by releasing unused backup arrays and
temporarily offloading unused second-phase state. Full-size frontier gate passed.
Queue:16 scores/seat/opponent, A01156-trajectory refined8 confirmation,
candidate32, then conditional64. Attacks are restricted, not full own-D1.
Dashboard174067 serves18810; local small-report sync38376 runs every120s.
Original82989 remains SIGSTOP with its state retained; do not resume it.
Artifacts `artifacts/pbs_repair_20261120`; about16GiB free at launch. Rolling
opening checkpoints are losslessly compressed and defer if scratch space is
insufficient; no old artifacts were deleted. Read live status before changes.
Log: `2026-11-20_04-20-00_gsg_handoff_repair.md`.

**20 November 04:31 UTC: approved GSG handoff-repair study running.**
VM61054688, ssh7.vast.ai:25136. Worker166272 runs the six-root matched diagnostic;
dashboard166337 serves18810 with `monitor_pbs_repair.py`. Original82989 remains
SIGSTOP with its state intact; do not resume it. New artifacts are isolated in
`artifacts/pbs_repair_20261120`. CPU/CUDA solver parity gates passed. Compare
HALF0/learned A011 leaves, 512/2048 updates, modified CFR-AVG and opponent support.
No complete candidate has launched yet; choose after the bounded diagnostic.
Log:20November04:20 GSG handoff-repair MD. No artifact deletion or VM changes.

**20 November 03:56 UTC: affordable-attacker study complete; own-D1 remains paused.**
Finite workers completed. Dashboard163802 serves18810 via
`monitor_pbs_affordable.py`. Worker82989 remains SIGSTOP with live state intact;
do not auto-resume. GSG/HALF0's large vulnerabilities are confirmed by legal
cheap attacks; A011's32-score target-specific confirmation remains inconclusive
around a5.9% restricted-attack gap. Canonical-budget query batching is promising;
64/256-update replacements failed difficult-case checks. No next GPU job queued.
Artifacts `pbs_surrogate_20261120`; dated20November01:47 MD contains results,
handoff-range diagnostics, timings and next steps. No deletions or VM changes.

**20 November 01:48 UTC: original own-D1 paused; affordable-attacker study.**
User authorized about two hours of autonomous evaluation work. Worker82989 is
SIGSTOP-suspended with its in-flight state intact; verified opening banks remain
in `pbs_own_d1_20261119/preserved_openings`. Do not automatically resume it.
New finite studies use `artifacts/pbs_surrogate_20261120` and separate scripts.
Dashboard18810 now uses `monitor_pbs_affordable.py`, separating new restricted
attacks from old own-D1 scores. GSG/HALF0/A011 scored32 independent P1 trajectories
with unchanged canonical defender search. New target-query belief refinement
is being calibrated; check live PIDs/logs before launching another GPU job.
VM61054688, ssh7.vast.ai:25136, explicit arena_key. No deletions or VM changes.
Log: `2026-11-20_01-47-00_affordable_attacker_study.md`.

**19 November 15:24 UTC: own-D1 optimization validated; safe migration armed.**
Do not terminate worker82989: its opening banks are still live in RAM until
`artifacts/pbs_own_d1_20261119/preserved_openings/manifest.json` reports `passed`.
The backed-up GSG `states/p2_0007.pt` contains a one-shot preservation hook. At
that normal load boundary it compresses/verifies all three opening banks, then
upgrades the live query scheduler if `optimization/fast_query_gate.json` passes
its source checks. `optimization/deployment.json` records activation. A failure
stops the worker with RAM retained. The runner can load the verified banks on
future restarts. Finished scores/SQLite caches/states are retained. No artifacts
deleted. New log: `2026-11-19_14-36-00_own_d1_evaluator_optimization.md`.
Full-budget repeated-query tests show roughly1.9-2.4x speedup with exact output
parity, not yet a whole-campaign speedup. A011 uses separate batch1 workspaces;
HALF0 retains existing batches; GSG adds exact leaf reuse and row prefetch.
Concurrent GSG and altered-reduction kernels were rejected. Dashboard18810
now distinguishes optimization pauses and preservation from scoring.

**19 November: terminal-budget helper prepared but execution blocked.**
`scripts/run_pbs_terminal_budget_20261119.py` was uploaded and syntax checked,
but automatic approval review rejected its execution as deferred work outside
the authorized overnight scope. It did not pause82989 or run a GPU study.
Do not auto-launch it; seek scope confirmation at the next review. Own-D1 is
the only active overnight task. Dashboard refreshed to84292 at04:58 UTC.

**19 November, full-budget batch validation added before overnight scoring.**
The own-D1 worker82989 remains active; brief numerical checks preserved and
resumed its in-memory opening solve. A011 batch8 queries changed averaged root
action probabilities appreciably, so its learned queries now use batch1, verified
bit-identical to its separate archived deployment API at full budgets. Raw timing
results are retained in `benchmarks_all_measured.json`; accepted scheduling cases
are in `benchmarks.json`, with reasons in `batch_selection.json`. Do not restore
the faster rejected A011 batch choices. The launcher requires this gate on restart.
Local report sync30292 copies only small MD/figure/JSON files every three minutes.
Dashboard can be refreshed without touching the worker using
`scripts/launch_pbs_general_d1.py --dashboard-only`. Read current launch receipt/PIDs.

**19 November 04:39 UTC: own-D1 campaign launched on 61054688.**
Worker82989 runs `scripts/run_pbs_general_d1.py --games 64`; dashboard83053
serves18810. HALF0, GSG and archived A011 rotate after complete4/8/16/32/64
public-trajectory cohorts per seat. Current-block iterate moments are exact;
eight weighted earlier private-draw particles approximate past hidden states.
Canonical search budgets and whole-block commitment are retained. No learning
resume or terminal-depth policy experiment is queued. New log:
`docs/experiments/showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md`.
Thirteen CPU/CUDA tests, archived/deployed solver parity,38 GPU timing cases,
and the full-size three-policy workflow gate passed. A GSG export allocation
failure in the first smoke was fixed with bounded chunks before production.
Opening banks stay in RAM; finished scores, prefix states and query caches are
saved. About47GiB free at launch. Proxyssh7.vast.ai:25136, explicitarena_key.
Local hidden tunnel27460 restoreslocalhost18810. Read live PIDs/status before
any operation; these are launch receipts. No VM or experiment artifacts deleted.

**19 November: GSG comparison complete; research GPU idle.**
VM 61054688 worker finished all 256 scheduled scores at 03:27:25 UTC.
Read-only inspection found 0% GPU utilization, 1 MiB allocated and only dashboard
61307 running. No next experiment has been queued by the results review.
Completed results and interpretation are in the 18 November 16:40 GSG MD.
Runtime 10.22h, including 8.27h in frozen D1(N006) block queries. These are not
GSG own-D1 scores. Preserve all existing artifacts; no deletion authorized.
Current working SSH proxy remains ssh7.vast.ai:25136 with arena_key.

**18 November 17:14 UTC: all-root grow-solve-grow comparison launched.**
On61054688 (proxyssh7.vast.ai:25136), worker57127 runs
`scripts/run_pbs_gsg.py --games 64`; dashboard61307 on18810 and report57191.
Artifacts `pbs_gsg_20261118`. Full4-ply base at opening and every later block,
three32-update growth passes, approximately2x base edges,25% deviation allocation,
then fresh512-update linearly sampled private iterate; HALF0 leaves, whole-block
commitment, terminal tails<=12. Opening2,048,468edges; saved topology reused.
64 trajectories/seat against hybrid152k and frozenD1(N006), not fresh own-D1.
All8 gameplay smoke cases and full-size streamed-scoring memory gate passed.
Old compact comparison completed384records; four suspended workers11478/11611/
30932/31200 were terminated under user authorization, with disk artifacts retained.
No old-job resume after this finite comparison. New MD18November16:40.
Local hidden sync17668 downloads only the small MD/figure/JSON report every3min.
Read live status/PIDs before launches; this receipt is not a current health claim.

**18 November 14:39 UTC: compact comparison resumed after validation fix.**
Worker49885 on61054688 resumes the same64-stream/seat comparison, retaining
100 new scores and110 reused scheduled records. The13:47 stop was caused by
a raw score1.0000000000000002 failing a strict<=1 check; replay confirmed
float64 roundoff. Validator now permits1e-12 boundary tolerance without clipping.
17 regression tests passed locally and remotely. Original manifest and source
revision receipt retained; policy, scoring and attacker unchanged. DirectSSH
154.64.230.67:20579 began closing connections; proxyssh7.vast.ai:25136 works.
Use that proxy for now. Old jobs remain suspended. Read live status before launch.

**18 November 13:36 UTC: compact recursive whole-game comparison running.**
On61054688,154.64.230.67:20579, worker46927 runs
`scripts/run_pbs_recursive_matches.py --games 64`.
Artifacts pbs_recursive_matches_20261118. Same frozen N006 opening and D1(N006),
CG246/CG46 suffixes,512 canonical updates,16 selection updates,0.01% omitted mass.
Reused55 N006 records/seat; missing baseline records and64 new streams/seat/arm
run automatically. Dashboard18810 PID47057. Results after each trajectory;
MD/figure every4 indices. Earlier11478/11611/30932/31200 stay SIGSTOP-suspended.
No old-job resume on completion; no fresh own-D1 claim. Read live status before
any launch. Eight bookkeeping/handoff tests and live dashboard check passed.

**18 November 11:40 UTC: compact recursive screen complete; prior jobs still paused.**
On61054688,154.64.230.67:20579, finite queues41533/42235 finished124 GPU cases,
19 CPU/CUDA tests and4 whole-game adapter checks. No new learning run launched.
Read artifacts/pbs_recursive_20261118/{status,queue,followup}.json. Previous
30932/31200 and11478/11611 remain SIGSTOP-suspended; do not automatically resume.
Dashboard18810 has the screen results. The11:00 experiment MD contains conclusions
and figures. Whole-game strength and own-D1 for variable-depth blocks are not
established by these tests. No instances stopped or artifacts deleted.

**18 November 11:02 UTC: comparison paused; compact recursive search validation.**
User requested pausing the comparison to use the GPU now. On61054688,
154.64.230.67:20579, coordinator30932 and worker31200 are SIGSTOP-suspended;
original precision11478/11611 remain suspended too. Do not auto-resume these
while the new isolated `run_pbs_recursive_screen.py` workers run. Artifacts:
`pbs_recursive_20261118`; log:18November11:00 compact recursive HALF search MD.
CPU/CUDA gates passed; read live worker_pid/status rather than assuming health.
No rented instance was stopped. All prior progress is retained.

**18 November 06:16 UTC: handoff/branch diagnostics complete; longer confirmation running.**
On61054688 (154.64.230.67:20579), research coordinator30932 launched
worker31200 for64 matched streams/seat: frozen N006 opening plus
N006/HALF2/HALF4/GROW suffixes, all against the unchanged D1(N006).
GROW uses four64-update growth passes,10% added-edge budget, then512 updates;
actual whole-game smoke passed. Fresh streams16-63 are separated from pilot0-15.
Dashboard18810 includes both. All finite selection, numerical, complete-tail,
and belief-sensitivity studies completed; see the18November04:15 experiment MD.
Original precision11611 and coordinator11478 remain SIGSTOP-suspended until
the research completes. The new coordinator then merges only missing,
identically fingerprinted attacker-cache rows (or safely skips on conflict/lock)
and SIGCONTs the preserved processes. Do not launch duplicates or resume them
manually while research runs. Local hidden sync5108 copies the small report
and figures every5minutes and exits after precision resumes. About48GiB free.
Always inspect live PIDs/status; these are launch receipts, not a health claim.

**18 November 04:20 UTC: authorized handoff/depth research; precision suspended.**
On61054688 (154.64.230.67:20579), precision worker11611 and coordinator11478
are SIGSTOP-suspended in RAM, preserving progress and preventing automatic
learning resume. Do not SIGCONT them while research uses the GPU. New isolated
study `scripts/run_pbs_handoff_study.py`, artifacts/pbs_handoff_20261118, starts
with four streams per seat and checks N006 replay against saved scores. Same
N006 opening, N006/HALF2/HALF4 suffixes, fixed D1(N006); consistent SQLite
snapshots have separate writers. Read live status/PID before launching anything.
Log: docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md.

**17 November: finite opening/variance/numerical study complete; N006 precision continues.**
Instance61054688, direct154.64.230.67:20579. Precision worker11611 and coordinator11478
remain the authorized campaign; bounded CALL/HALF/batch probes temporarily held
worker11611 in RAM and automatically resumed it (last GPU probe ended22:30UTC).
New exact restricted-opening attacks and CPU joint-value consistency checks are
isolated diagnostic modules; production policy/attacker/scoring rules unchanged.
About48GiB free at22:37UTC. Read live status; no duplicate worker or new long run.
Report: docs/experiments/showdown_rank6/2026-11-17_21-40-00_exact_opening_attack_diagnostic.md.

**17 November: precision-save error repaired; resume coordinator11478.**
The first precision attempt saved its opening bank and all4,180 scoring prefixes,
then failed at19:32 when the records directory was missing. Learning resumed
automatically. `result_path` now creates its parent; a production-path regression
test passes. A learner checkpoint-pause was requested and coordinator11478
launched to rerun gates and resume the same N006 campaign, reusing saved work.
Read live queue/status before assuming scoring has restarted. No policy change.

**17 November 18:29 UTC: N006 precision campaign running on61054688.**
Fit14 versus hybrid152k completed (equal-seat50.399%,95%CI49.817-50.981);
dense learner checkpoint-paused. `scripts/run_pbs_d1_precision.py` coordinator6552,
worker6752 runs `artifacts/pbs_n006_precision_20261117`. All18 CPU/CUDA gates
passed. Shared opening is128/512; persisted eight-draw bank, streamed scoring
prefixes, separate-seat variance pilot then fixed independent confirmation
target approximately+/-1pp balanced win-rateCI. Same8 past-state particles;
no stronger-attacker claim. Dashboard18810 includes precision progress.
Queue resumes the unchanged dense learner afterward. Do not launch duplicates.
Direct154.64.230.67:20579, Python/venv/main/bin/python.66GiB free at launch.
All42,867 migration files verified; old58333403 stopped with disk retained at17:11.
Report: docs/experiments/showdown_rank6/2026-11-17_18-10-00_n006_d1_precision_and_research_direction.md.

**17 November 10:47 UTC: research resumed on cheaper replacement61054688.**
Direct154.64.230.67:20579; dashboardlocalhost18810 restored.20CPU tests and
actual matrix/D1 GPU gates passed. Checkpoint reload preserved56,927 new labels,
67,386 replay rows,7fits and Adam. CALL4/A011 is running, then N006D1 is queued,
then automatic dense-learner resume. No policy/training recipe changed.
Full historical preservation continues in parallel:40,026 older files, with
original source retained. The 2,841 active files already passed exact hashes.
Source58333403 stays reachable for copying; local watcher10112 stops it only
after remaining_verified.json plus active verification cover all42,867 files.
Source disk remains retained. Do not mistake historical copying for completed
preservation: read `/root/pbs_full_migration_20261117/history_status.json` on
source, `remaining_verified.json` on destination and local
`artifacts/pbs_migration_20261117/watcher.json`.

**17 November: replacement research 5090 active bundle verified; historical transfer in progress.**
New instance61054688, machine141010, direct154.64.230.67:20579,
proxyssh7.vast.ai:25136, imagevastai/pytorch:cuda-13.0.3-auto,150GB,
$0.6444/hour. Real CUDA allocation/matmul/synchronize passed; PyTorch2.14.1+cu130.
Live cgroup memory limit171GiB (offer advertised64GB); check actual headroom
before the D1 opening bank. OldB58333403 remains reachable solely for transfer.
User authorized stopping it with disk retained, after verified preservation.
The rejected$0.7611 replacement61053833 is stopped, with no research on it.
Do not destroy any instance. A55757575 remains stopped.

Preservation expanded from an active-only2GiB bundle to the complete research
workspace, about83GiB physical/95GiB logical:42,867 files plus symlinks.
Source/destination receipts: `/root/pbs_full_migration_20261117`.
`transfer_pbs_workspace_20261117.py` preserves hardlinks, hashes every file,
and verifies the destination. No experiment artifacts deleted. Source rsync
was a zero-byte executable; package reinstalled to restore copying.
The 2,841-file active archive has passed SHA-256 and extracted-file verification.
40,026 remaining historical files are copying over16 parallel proxy streams;
source manifest plus active-file manifest must match exactly.20CPU tests,
matrix GPU checks (raw scores unchanged), and neuralD1 GPU observer checks
(max error2.4e-7, sampled strategies/beliefs exactly equal) passed on the new VM.
`recover_pbs_workspace_20261117.py` validates the checkpoint with its selected
32updates (not the CLI default16), then launches matrix -> N006 D1 -> dense learner.
`preserve_pbs_history_20261117.py` handles older files without overwriting live
experiment files. `watch_pbs_migration_20261117.py` runs locally, saves receipts
and performs the authorized oldB stop only after both preservation checks pass.
Do not assume running until recovery.json says queue_resumed and live processes
are checked. Report: docs/experiments/showdown_rank6/2026-11-17_10-15-00_research_gpu_migration.md.

**17 November 09:57 UTC: GPU B rebooted; CUDA still unavailable.**
User-authorized Vast reboot of58333403 completed; container PID1 now starts
09:56:21UTC. Disk and saved results retained. Real CUDA allocation still fails
and nvidia-smi reports no devices. No experiment restarted. Separate permission
requested to stop the unusable VM and retain its disk; no stop or destruction
performed. The authorized matrix -> D1 -> learner sequence remains blocked.

**17 November 09:29 UTC: overnight matrix 9/10 complete; GPU B currently unusable.**
B58333403 reachable at179.255.127.236:41237 but nvidia-smi reports no devices
and an actual CUDA allocation failed. Container PID1 started09:19:58; last
experiment event05:11:36. Original interruption cause is not established.
All experiment processes were gone. Vast reports running at$0.6011/hour;
restart permission requested because user prohibits unapproved VM stops.
No restart/stop/destruction performed. A55757575 remains stopped.
Completed all6 hybrid matchups plusN006/HALF0,N006/A011,HALF0/A011:9cells,
128 trajectories/seat each. CALL4/A011 interrupted after opening pass,0scored.
N006 D1 never started; learner still paused at56,927 labels,7 fits.67GiB free.
Completed matrix/figure and review retrieved locally. Read-only dashboard593
on18810 restored and explicitly shows blocked CUDA; no GPU worker launched.
`artifacts/pbs_overnight_review_20261117/review.json` preserves pre-review state.
Remaining authorized order: final matrix cell -> N006 D1 -> resume learner,
once CUDA is restored. Clear/refresh runtime.json blockage on successful recovery.
Full analysis appended to the existing matrix MD and D1 MD.

**16 November 21:56 UTC: N006 hidden-iteration D1 follow-up queued and verified.**
GPU B58333403 remains at179.255.127.236:41237; matrix remains running.
Coordinator53960 (`scripts/run_pbs_n006_d1.py`) waits for matrix completion, validates
the refresh4 neural observer on CUDA, runs16 trajectories/seat with8 past-state
particles and512 updates, then resumes the saved dense-data learner. Two-hour
soft budget plus20-minute hard grace. No private scoring draw enters attacker
construction.14 local tests pass; CUDA gate is queued, not yet passed.
Read `artifacts/pbs_n006_d1_20261116/launch.json`, `queue.json`, `status.json`
and `gates.json` to distinguish waiting/running/passed. Learner resume retains
its checkpoint and clears only its PAUSE marker. A011/B005 are not queued for
D1 because their odd/uneven trees need further adaptation. No instance changes
or artifact deletion. Report:
`docs/experiments/showdown_rank6/2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md`.
Dashboard54089 on18810 shows the follow-up queue. Matrix worker52741 remains
active. Local small-report mirror31016 includes the D1 report; no large arrays
are downloaded. CPU tests14/14 and live dashboard checks pass.

**16 November 20:44 UTC: training checkpoint-paused for frozen policy matrix.**
Same healthy GPU B58333403 at179.255.127.236:41237; A remains stopped.
Dense learner41993 exited cleanly20:35:41 with57k new labels,7 fits; PAUSE
marker retained. Latest evaluated policy is fit6, frozen/hash-checked into
`artifacts/pbs_matrix_extension_20261116/model_f0006.pt`.
Finite queue50183: GPU gates, then CALL4/HALF0/N006 each vsH074+H152
(shared opening), N006 vsHALF0, and each candidate vsA011.128 trajectories
per seat/cell, exact hand integration, fixed unit4096-rollout action controls.
Candidate budgets512; A011 retains original4096/2048/512 with archived solver
modules isolated from new code. Seven CPU scorer checks and all GPU gates
passed (all three raw scores unchanged exactly with controls; both pair
paths passed). Production N006 vs both hybrids started20:46:50UTC; read
`status.json` for live progress. Small report/figure mirror30988 runs36h.
Dashboard50376 on18810 now includes the matrix. Training stays paused after
this finite queue. No VM changes/deletions. Report:
`docs/experiments/showdown_rank6/2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md`.

**16 November 16:34 UTC: larger-data cheap dense learner replaces the current-half worker.**
Same healthy GPU B58333403, direct179.255.127.236:41237. A remains stopped.
Old coordinator16174/worker17364 stopped; completed round5 checkpoint retained
in `artifacts/pbs_current_half_20261116`, PAUSE marker set. Unfinished round6
was not retained. New branch `artifacts/pbs_dense_data_20261116`:65,536
trajectories/cycle,512 shared opening,32 ordinary updates,128 terminal,
2% same-PBS refinements512, independent student fits every8192 labels.
Finite quality/batch screen selected32 rather than16; batches2:20=4,
2:36=16,4:49=64. Eight local tests and full GPU collect/fit/score/reload
smoke pass; teacher parameters unchanged during fitting. Supervisor41864,
dashboard48043 on18810 (display-only restart19:45UTC); learner41993 remains
running. The dashboard now includes in-progress opening time/ETA; zero new
labels during the shared opening is expected. Actual learner PID in `worker_pid.json`.
First new evaluation began19:26:36UTC, fit6,43,882 new labels; the monitor
now distinguishes evaluation opening from collection and includes live eval time.
The schedule checks after fits: at least2h training, then at least6x last eval
cost. Cycle1 ended at1h52m, so the first eval was delayed to2h49m training.
Evaluation remains512 updates,64 trajectories/seat versus hybrid152k with
rollout controls. No deadline; bounded retries and8GiB disk guard.67GiB free.
New report: `docs/experiments/showdown_rank6/2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md`.
Before taking further action read its live status: the former run is intentionally paused.

**16 November 05:56 UTC: indefinite half-mixture correction worker verified on B.**
B58333403 healthy at179.255.127.236:41237; A remains stopped. Controlled D1
pilot finished16/16 trajectories after two scorer-only fixes (depth frontier
handoff; lazy cached reach diagnostics), both covered by regression tests.
Controlled P1/P2 wins33.619% [21.433,45.806] /48.759% [46.275,51.244]; eight
trajectories/seat, normal intervals, finite past-state attacker approximation.
Sample variance reductions3.2x/70.3x; successful pass21.29min, shared opening
12.67min, action controls1.11s. Earlier valid attacker queries were reused.
18 local tests; GPU numerical parity, checkpoint reload and18 batch cases pass.
Chosen batches:2:20=4,2:36=16,4:49=64. Production learner17364 is active on CUDA,
advancing96/128/160 of512 opening updates in its INITIAL BASELINE EVALUATION.
Self-play collection/fitting follows automatically in this same indefinite
process:4096 episodes, protected frontier labels, persistent Adam,200k replay,
periodic controlled scores vs hybrid152k. Current-belief backups; no old value
finite difference. Zero correction differs from the average-exact D1 target.
Coordinator16174, monitor16173, local dashboard http://localhost:18810.
Local small MD/figure mirror12704; no model/cache downloads. Checkpoint9.1MiB,
67.3GiB free. Durable verification:artifacts/pbs_current_half_20261116/launch_verified.json.
Report:docs/experiments/showdown_rank6/2026-11-16_04-50-00_5v5_current_half_correction_overnight.md.
No instance changes, rentals or artifact deletions. Read live status for progress.

**16 November 04:55 UTC: controlled D1 pilot followed by indefinite correction learner.**
B58333403 healthy at179.255.127.236:41237; A remains stopped. Pilot12580
builds one shared opening then8 independent trajectories/seat, exact hand
integration and1024/4096-rollout action controls. Construction limit45min.
Large opening arrays remain in VM RAM. Queue12910 waits, then runs learner
smoke/resume/numerical/batch gates before cold indefinite current-belief
half-mixture correction learning. This avoids the failed modified-CFR-AVG
finite difference; zero correction differs from the average-exact reference.
14 local tests pass. Dashboard12909 on18810 now shows the queue, pilot and new
learning run. Small local report mirror852 runs24h. Outputs:
artifacts/pbs_block_d1_pilot_20261116 and artifacts/pbs_current_half_20261116.
Learner has NOT started at this timestamp; verify live stage and GPU process.
New report16Nov04:50:00. No rentals, VM stops or artifact deletions.

**16 November 04:34 UTC: block-aware D1 finite GPU benchmarks.**
B58333403 at179.255.127.236:41237; A remains stopped. Four-ply match completed
04:02 in64.36min: P1/P2 50.565%/50.594% vs hybrid152k, no clear depth gain.
Six local checks pass; GPU sampled-current and belief rows are bit-identical,
mean moments within2.4e-7 after preserving input order through deduplication.
Initial64-update all-raise boundary panels: two-ply17.68s, four-ply56.68s.
Full512-update boundary panels (4 past states, then16 for two-ply) now launched
by scripts/launch_pbs_block_d1.py --production-boundary. Read
artifacts/pbs_block_d1_20261116/status.json and launch.json. No full-game D1
score yet; finite prior-state support is measured explicitly. Dashboard18810
retains completed match scores and adds the D1 status card; Chromium verified.
68GiB free. No rentals, instance stops, artifact deletions or learning resumes.

**16 November 03:52 UTC: four-ply dashboard repaired; evaluation uninterrupted.**
The deployed page had an unescaped JavaScript newline and remained at Loading,
although its API and GPU worker were healthy. Dashboard alone restarted as10717;
worker7508 and publisher8903 unchanged. Chromium now verifies both plotted
series and numeric scores, with no JavaScript errors. Added explicit per-seat
trajectory progress. 48/64 per seat scored: P1 50.632% [49.687,51.577],
P2 50.580% [49.708,51.452], preliminary vs hybrid152k. Fourth cohort running.
Endpoint and output directory unchanged; local report mirror30536 active.

**16 November 03:05 UTC: four-ply middle-block evaluation running on GPU B.**
B58333403 healthy at179.255.127.236:41237,68GiB free; A stays stopped.
`scripts/run_pbs_half_four.py` checks graph parity, sweeps1..128 batches as memory
and throughput allow, then full512-update timing and64 trajectories/seat vsH152.
Exact half-mixture leaves, four-ply whole blocks, complete tails<=12 raises;
no intermediate resolving or neural training. Two local tests pass, including
whole-block evaluator scheduling; GPU graph-sharing parity bit-identical in
both seats and sparse ranges. A result-path serialization error stopped the
first probe after the gate; fixed before evaluation, worker restarted.
Output `artifacts/pbs_half_four_20261116/`; dashboard18810 now shows this study.
Worker7508, dashboard7507, final report/figure publisher8903. Local MD/figure
mirror30536 runs8h. Report16Nov02:43:27. Sweep complete: batch caps2/8/128
at zero-based claims20/35/49. Full512-update single-PBS solves96.00/21.93/5.98s
respectively. Shared opening is advancing; expected hour-scale evaluation,
not a measured completion ETA. Automatic final report and figure publication.
No rentals, VM stops or artifact deletion.

**16 November 00:55 UTC: finite study complete; B idle, learners still paused.**
Exact-reweighting half-mixture policy scored50.674% P1 [49.911,51.438] and
50.404% P2 [49.748,51.060] against hybrid152k,64 public trajectories/seat,
512 updates,13.83min. Old matched-half control49.050%/39.538%; no NN in new test.
Exact-hand integration and independent4096-rollout action controls used.
Queue3976 and finalizer4308 exited successfully; no GPU jobs queued afterward.
Dashboard refreshed to5143 on18810, local tunnel/mirror live. B58333403 healthy
at179.255.127.236:41237; A stays stopped. Final491KiB archive downloaded and
SHA256 verified (ec9d5223cc2e63dfa923707c058f0ec3850d77567974e12de60544f670c70f8e),
in addition to the4.0MiB diagnostic archive. Report and both figures on laptop.
Reason for holding learning: fix/oracle-test neural update semantics before
adding another long correction-training run. See15Nov23:21:58 experiment MD.
No deletion, rentals or instance stops.

**16 November 00:51 UTC: oracle audit complete; matched whole-game check running.**
B58333403 remains healthy at179.255.127.236:41237; A stays stopped. Old learners
remain paused. Teacher preparation completed:516 targets,99 nonterminal ply4
across49 public groups. Exact restricted-game audit reveals a large failure of
the modified half-mixture CFR-AVG shortcut; exact average/current reweighting
greatly improves opponent-prefix security. See the report for suffix-averaging
caveats: this is not a whole-game exploitability claim.
Coordinator3976 runs `run_pbs_half_exact_eval.py`:64 trajectories/seat,512 updates,
same4/2/4/terminal horizon as old half control,hybrid152k only for evaluation.
Opening completed; batched play now running. Fixed-policy GPU gates passed in
both seats. A historical failed.json is retained; read current status/processes.
Dashboard3497 on18810; finalizer4308 publishes final scores/figure automatically.
Local MD-only mirror25992 remains live. No learner is queued after this test.
Compact4.0MiB diagnostic archive downloaded and SHA256 verified; no large model
downloads. Report: `2026-11-15_23-21-58_5v5_call_teacher_learning.md`.
No instance changes, rentals or deletion.68GiB free at latest check.

**16 November 00:18 UTC: CALL-teacher preparation + oracle solver audit.**
GPU B58333403 remains healthy at179.255.127.236:41237,68GiB free.
The action diagnosis1247 completed. Explicit comparison stopped on a per-hand
parity gate (0.000330 versus0.0001); completed rows also reveal large modified
CFR-AVG restricted-game gaps. Original failed results are preserved.
Independent ordinary-CFR+ CALL teacher preparation PID2400 is running.
Coordinator2619 (`queue_pbs_call_teacher_audit.py`) waits, then compares exact
current/average-belief oracle modes with the modified shortcut; no learner is
automatically started. Read `artifacts/pbs_call_teacher_20261115/queue.json`.
Dashboard2957 on18810 serves the study; local MD-only mirror25992 remains live.
Eight local tests pass, including two- and four-ply exact-game parity checks.
New report:15November23:21:58 CALL-teacher learning. Old learners stay paused;
A stays stopped. No rentals, instance stops, deletion or large downloads.

**15 November late evening: finite CALL-teacher study running on GPU B.**
B58333403 is healthy at179.255.127.236:41237 (explicit arena_key). Old learners
remain paused; GPU A stays stopped. Action diagnostic PID1247,
`scripts/diagnose_pbs_half_actions.py`; coordinator1676 waits for it, then runs
the explicit half-mixture game check and protected deeper-CALL labels/fits.
Output `artifacts/pbs_call_teacher_20261115/`; read `queue.json` and each stage's
`status.json`, `results.json`, `failed.json`. A preparation-only waiter1472 was
replaced before acquiring the GPU lock; no data or running solve was discarded.
No new learning rounds launched yet; review the diagnostic/fitting gate first.
Dashboard1923 on18810 now serves `monitor_pbs_call_teacher.py` and works through
the existing tunnel. Laptop report mirror25992 copies only the new experiment
MD every60s for8h. Report:15November23:21:58 CALL-teacher learning. Five local
checks pass; GPU action/formula checks are progressing.68GiB free at launch.
No rentals, VM stops or deletions.

**15 November 23:02 UTC check: finite follow-up finished15:36; B idle.**
B58333403 remains healthy/running at179.255.127.236:41237; no GPU compute
processes,68GiB free,~$19 credit. Worker242 completed all tests in97.8min;
old learner remains paused. Round4 P1/P2 wins vs hybrid152k49.603%/40.040%;
matched zero correction49.050%/39.538%,128/seat,controlled scores. Breadth8
teacher covers17 opening groups versus1 at similar actual runtime; no new
sampler has yet been used for training. Full CIs/interpretation in15November
12:14:35 MD.97KiB compact result archive downloaded and SHA256 verified.
Dashboard18810 reachable and reports complete. Local mirror stale after14:06;
refreshed manually. Added SCP keepalives to prevent indefinite network stalls.
No new job, rental, deletion or VM stop.

**15 November 13:58 UTC: GPU B restored; matched follow-up running.**
B58333403 is running and healthy. CURRENT direct endpoint179.255.127.236:41237;
proxyssh3.vast.ai:29368 also works. `vastai ssh-url` still returned stale
179.255.115.6, so use live public_ipaddr plus ports['22/tcp'] from API.
Worker242 runs `run_pbs_half_followup.py`; dashboard308 on18810. GPU policy
parity passes exactly at both tested roots; round4 correction evaluation
started at13:58:34,128 trajectories/seat,512 updates,hybrid152k action controls.
Then matched zero correction and three teacher-sampler pilots run sequentially.
Latest saved overnight model is R4 (09:59), not R3. Both old learner PAUSE
markers retained. ~68GiB free; observed53% GPU /24.4GB allocated during opening.
Local corrected monitor-only watcher25620 and tunnel9876; localhost18810
verified reachable. Windows SSH greeting on stderr must not imply failure;
watcher now checks process exit status separately. No rentals or deletions.
Results/report: `pbs_half_followup_20261115`,15November12:14:35 experiment MD.

**15 November 12:58 UTC: credit-field error corrected; hardware still unavailable.**
Vast `show user --raw` reports `credit=24.8275` while `balance=0`.
The earlier watcher incorrectly gated restart on `balance`; prepaid funding
must be read from `credit`. Consequently the earlier zero-balance observations
do NOT establish that there was no usable funding. Corrected watcher PID18556
replaces29532, with another8h window and180s polling. Explicit start request
for B58333403 returns "Required resources are currently unavailable, state
change queued"; API still shows exited/stopped. No diagnostic has run yet.
Do not infer live GPU work from the local watcher. A remains untouched/stopped.

**15 November 12:20 UTC: finite follow-up prepared; GPU access blocked.**
B58333403 is stopped; latest API balance remains $0. A start request reported
resources unavailable. No new research has run on the GPU. Local hidden watcher
PID29532, `scripts/watch_pbs_half_followup.ps1`, checks every180s for up to8h.
It may start only existing B, checks idle GPU/processes before syncing the15KiB
bundle, verifies SHA256, sets old half-learner PAUSE, then launches the finite
`run_pbs_half_followup.py`. No new rentals/deletions or old training resume.
First: latest completed model vs zero correction, identical search,128/seat,
hybrid152k controlled scores. Then three equal-budget teacher-sampler pilots.
Local status/results mirror: `artifacts/pbs_half_followup_watch_20261115/`.
Remote output: `artifacts/pbs_half_followup_20261115/`. Four local tests pass;
GPU parity gate still pending. Follow-up report:15November12:14:35 MD.
A55757575 remains stopped. A running watcher is NOT a running GPU experiment.

**15 November late morning: GPU B stopped; overnight review from verified mirror.**
Vast currently reports58333403 `exited`, intended `stopped`, account balance$0
(A55757575 also remains `exited`). This is consistent with a credit-related stop.
SSH proxy ssh3.vast.ai:29368 and attempted direct endpoint refuse connections.
Last successful laptop mirror09:29 UTC: three completed half-mixture rounds,
round4 collection in progress then; do not treat saved supervisor `learning`
as live status. Only R1 scored:48.417% P1 /40.264% P2 vs hybrid152k.
No instance restart, deletion or new GPU work performed for this review.
Analysis/figure:15November11:50 half-mixture overnight review MD. Main report
has a local review note; reconcile it with the remote report before restarting
the automatic report mirror after connectivity returns.

**15 November 04:48 UTC: half-mixture residual learning running on GPU B.**
B58333403 at ssh3.vast.ai:29368 (RTX5090): supervisor54890, learner54955.
`scripts/queue_pbs_baseline_learning.py --out artifacts/pbs_half_learning_20261115`
continues indefinitely; stage checkpoints, two worker retries, 5GiB disk guard.
Cold zero residual,4096 episodes/round,512 updates/shared four-ply opening,
1024-update protected query teachers, complete terminal tails at<=12 raises,
200k replay,persistentAdam. Hybrid152k only for controlled evaluation:128/seat,
first fitted round then at least4x prior eval time in training (minimum1h).
GPU smoke/resume and512-update eager/graph parity pass; batch numerical
sensitivity remains documented. No competing GPU worker; B12 PAUSE retained.
Dashboard18810 now serves this experiment; monitor51744, existing laptop tunnel.
Laptop report mirror PID10416 runs24h, small Markdown/figure/JSON only.
New report: `2026-11-15_04-00-00_5v5_baseline_search_and_residual_learning.md`.
Deterministic adaptive CALL study complete:49.391%/49.387% P1/P2 vs hybrid152k,
no established gain over uniform four-ply CALL. Full timings/results in report.
About68GiB free at launch. GPU A55757575 remains stopped with disk retained.
No rentals, instance changes or artifact deletions in this task.

**15 November 03:36 UTC: controlled CALL-leaf comparison complete; B idle.**
B58333403, ssh3.vast.ai:29368 finished both depths at512 updates,256/seat.
Against hybrid152k, controlled P1/P2 wins: two-ply45.860% [44.863,46.857] /
50.166% [49.468,50.864]; four-ply49.236% [48.923,49.548] /
49.439% [48.994,49.885]. Four-ply raw replay is bit-identical; action controls
reduce P1/P2 variance34.45x/25.93x. Output pbs_call_controls_20261115;
283KiB result archive downloaded and SHA256 verified locally. Main experiment
MD and individual-seat figure updated. B12 PAUSE retained, A55757575 stopped.
No further jobs queued; no instance changes or deletions.

**15 November 02:59 UTC: action-control precision replay running on B.**
B58333403, ssh3.vast.ai:29368, PID50877 after the replay check/logger fix (was50232):
`scripts/run_pbs_call_control_eval.py --out artifacts/pbs_call_controls_20261115`.
Finite two/four-ply CALL-leaf comparison against hybrid152k, 512 updates.
64/seat independent calibration per depth, then controlled replay of original
256/seat seed141949 trajectories. Cheap hybrid rollout action controls at
1024/4096 samples; no resolver policy change.17 local tests pass; GPU gates
have exactly unchanged raw scores for both depths. Read status/events/results
in output folder. No trajectory expansion or training resume queued. B12 PAUSE
retained; A55757575 stays stopped. ~68GiB free; no deletions or instance changes.
Details appended to15November02:14:15 CALL-leaf depth experiment MD.
Two-ply confirmation complete: balanced48.013% [47.404,48.621],10.13x lower
variance than raw. Initial historical-score gate stopped on numerical cohort
differences; control-on/off samecohort64 is bit-identical, rawcohort256 exactly
matches historical. Saved replay_parity.json proves both. Four-ply phase resumed;
auto report/figure/compact result archive at finish. No training resume queued.

**15 November 02:38 UTC: CALL-leaf depth comparison complete; GPU B idle.**
B58333403 (ssh3.vast.ai:29368) finished the finite512-update,256/seat comparison
against hybrid152k. Four-ply P1/P2 wins50.236%/50.486%; paired gain vs matching
two-ply prefix +3.978pp [1.109,6.847] / +0.025pp [-3.233,3.283]. Balanced
gain+2.001pp [-0.169,4.172]; not an exploitability result. Results and figure
in15November02:14:15 experiment MD. Six CPU tests; deterministic GPU layer
optimization is bit-identical in checks and1.50x faster. Final solver default
uses per-player contiguous layers.112KiB result archive downloaded and SHA256
verified locally. No further jobs queued; B12 PAUSE retained, A55757575 remains
stopped with its disk. No deletions, rentals, or instance changes.

**15 November 02:28 UTC: faster no-network CALL-leaf comparison resumed.**
B58333403, ssh3.vast.ai:29368, RTX5090: PID49784 at relaunch (was49416),
`scripts/run_pbs_call_depth_eval.py --out artifacts/pbs_call_depth_eval_20261115`.
Four free plies / forced-CALL leaves, 512 alternating CFR+ updates, 256 public
trajectories per seat versus hybrid152k. Reuses matching seed141949 two-ply
scores from `pbs_call_precision_20261114/games_call_512.json`. No value net or
rollouts in the resolver. Shared opening, collapsed leaf layer, split CUDA
graphs and state-dependent microbatches. Four CPU tests and deterministic GPU
graph parity pass. Opening measured ~71s including gameplay callbacks;
first later solve confirmed100% GPU utilization. Finite worker, no production
resume queued. B12 PAUSE retained; A55757575 remains stopped with disk retained.
Live: output `status.json`, `events.jsonl`, `partial_depth4.json`, `runner.log`.
Report: 15November02:14:15 CALL-leaf depth comparison MD. ~68GiB free; no deletions.
Update: per-player contiguous layer updates give another1.50x speedup with
bit-identical GPU strategy/belief checks. Six CPU tests now pass. First128
trajectories/seat preserved in `partial_before_fast.json`; `--resume-partial`
skips their later solves. Initial balanced score50.687% CI[48.529,52.844],
not yet a conclusion. Remaining128 run with the faster implementation. The
27.1s timing-probe pause and shared-opening rebuild are recorded in the report.

**14 November approximately22:00 UTC: deterministic-baseline research complete.**
B58333403 at ssh3.vast.ai:29368 is healthy and idle after all finite jobs;
last GPU check had no compute processes, ~68GiB free. Production B12 PAUSE
remains. A55757575 stays stopped with disk retained. No production resume,
rentals, deletions or instance changes. Completed curriculum, prototype menu
and CALL-floor audit in addition to the earlier feature/shallow/gameplay work.
Final validated CALL-inclusive menu: `pbs_prototype_callmenu_v2_20261114/`;
the first `pbs_prototype_callmenu_20261114/` repeated the control because its
detached wrapper dropped optional arguments, now corrected. Check results flags.
Compact results/logs downloaded and archive SHA256 verified; models and caches
remain on B. Full results, four figures and recommended next steps are in the
14November19:57:11 deterministic leaf/action-feature experiment MD. No jobs queued.

**14 November 21:01 UTC: finite deterministic-baseline research continues on B.**
B58333403 is healthy at proxy ssh3.vast.ai:29368; GPU A55757575 stays stopped.
B12 production PAUSE stays in place. Completed: action-feature screen, 128- and
16-update shallow baseline caches and matched fits, frozen single-policy bank.
Current: `run_pbs_call_precision.py` (PID45894 at launch), output
`artifacts/pbs_call_precision_20261114/`: 1024 trajectories/seat, CALL-only
leaves at512/2048 updates, then fixed-policy leaves at512. Waiting:
`run_pbs_curriculum_followup.py` PID46173 -> four40k matched pretraining fits;
then `run_pbs_prototype_baseline.py` PID46350 -> training-only range prototypes,
with a calibration-gated fit. These finite jobs hold the exclusive GPU lock.
Read each output's status.json/results.json/runner.log/failed.json.
No production resume, rentals, deletions or VM changes. ~74GiB free last check.
Results/figures appended to the 14November19:57:11 experiment MD.

**14 November 20:18 UTC: deterministic-baseline follow-up on GPU B.**
Production B12 remains paused; A55757575 remains stopped. B58333403 completed
`pbs_action_features_20261114` (extra action envelopes improve fresh RMSE 5.9%)
and `pbs_simple_leaf_screen_20261114` (joint shallow baseline RMSE .0889;
small no-network/learned gameplay checks completed). Current finite worker:
`build_pbs_shallow_fit_cache.py`, PID43996 at launch, output
`artifacts/pbs_shallow_offset_fit_20261114/`. It builds 128-update restricted
values for 119,616 saved PBSs, then launches matched correction fits.
`run_pbs_deterministic_followup.py`, PID44271, waits for that entire job to
finish before fixed-opponent gameplay and full four-ply opening timing.
Read each folder's status.json, results.json, runner.log and failed.json.
All GPU phases use the existing exclusive lock; no automatic production resume.
No rentals, deletions or instance changes. Report: 14November19:57:11
deterministic leaf/action-feature screen MD; compact first-screen results local.

**14 November19:26UTC: matched half-CALL fits complete; B idle/paused.**
All four20k cold fits completed in509.5s. Fixed0.5 mixture offset improves fresh
ply4 test RMSE0.09628 to0.08106 relative to matched CALL offset, both seeds;
historical ply4/6/8 improve too. No playing-strength claim or production swap.
Artifacts:`artifacts/pbs_half_baseline_fit_20261114/`. Compact1.1MiB result
archive verified locally; selected/final models retained on B. Both-seat
payoff/cached-inference checks passed. B12 PAUSE retained, A55757575 stopped.
No automatic learner resume. Report14November19:17:24 includes final figure.

**14 November19:17UTC: finite matched baseline fitting on GPU B.**
`scripts/run_pbs_half_baseline_fit.py` (PID42767 at launch) runs four cold fits:
CALL versus fixed-half one-action-then-CALL offset, identical inputs/minibatches,
two seeds,20k updates each. Output:`artifacts/pbs_half_baseline_fit_20261114/`.
Read status.json,results.json,runner.log. Correctness tests pass on laptop/VM.
No whole-game evaluations or production resume; B12 PAUSE retained, A stopped.
Report:14November19:17:24 half-CALL baseline matched fitting MD.

**14 November: finite ply-4 study complete; production remains paused.**
B58333403 completed fresh opening-frontier collection (953 labels), 22 warm
refits (all selected unchanged B12), stronger early teachers, inference parity
checks, and a cheap one-action-then-CALL baseline screen. Results/report:
`artifacts/pbs_ply4_study_20261114/` and 14November18:06:11 experiment MD.
No learner resume scheduled; A55757575 stays stopped with disk retained.
GPU B confirmed idle after the finite jobs. Compact 56KiB final-results archive
downloaded to laptop and SHA256 verified; datasets/models remain on B.
No deletions or production baseline/representation changes. The earlier long
neural-solve numerical sensitivity remains unresolved.

**14 November 18:09 UTC: finite ply-4 supervision study on GPU B.**
B58333403 runs `scripts/study_pbs_ply4_supervision.py`, output
`artifacts/pbs_ply4_study_20261114/`: fresh 1,024-update four-ply opening,
protected actual frontier queries, bounded teacher labelling and 4x-update
checks. A finite waiting refit job compares historical replay, matched ply-4
reweighting and fresh ply-4 targets, two seeds. Original B12 stays paused;
A55757575 stays stopped with disk retained. No long learner resume or deletion.
Read status.json, data_results.json, fit_status.json and fit_results.json.
Report: 14November18:06:11 ply-4 supervision study. Initial GPU healthy,75GiB free.

**14 November: protected-query pilot complete, corrected terminal precision.**
B58333403 completed the finite collection/teacher/fit pilot in
`artifacts/pbs_query_revamp_20261114`. Original B12 remains paused and unchanged;
A55757575 remains stopped with disk retained. Final corrected artifacts are
`repair/refined/{targets.pt,fitted.pt,results.json,audit.json,precision_checks.json}`;
`teacher_paths.json` records the real-PBS broad teacher and frozen-policy scoring
regression. Eight tests pass. Terminal engine now enforces `highest` float32
matmul during graph creation, solving and scoring, restoring caller settings.
Identical frozen-policy scoring at batch87 reproduced invalid -0.01704% under
`high` versus +0.000682% under `highest` and float64. All631 terminal labels
recomputed; median/max local gaps0.001204%/0.018433%. Overall held-out RMSE
improves10.6%, opening-frontier RMSE does not; no playing-strength claim.
No indefinite learner or automatic resume scheduled. See16:14:14 experiment MD.

**14 November 16:14 UTC: protected-query pilot running on GPU B.**
B58333403 is healthy, proxy ssh3.vast.ai:29368; GPU A55757575 remains stopped
with disk retained. Original B12 learner PAUSE remains in place. Detached finite
runner `scripts/run_pbs_supervision_pilot.py`, artifacts
`artifacts/pbs_query_revamp_20261114/`, passed six correctness tests then started
512 episodes/128-update collection, 512-update query teachers and a short fit.
Protects early source queries and preserves provenance; complete terminal
teachers when <=12 raises remain. No automatic production resume. 75 GiB free
before launch. Read runner_status.json and smoke/status.json for current stage.
Prior source files retained in previous_sources.tar.gz; no artifacts deleted.
Neural numerical sensitivity is still unresolved; this pilot holds B12 neural
arithmetic fixed and tests the supervision change separately.

**14 November 15:31 UTC: numerical/terminal follow-up complete; learners stay paused.**
B58333403 (proxy ssh3.vast.ai:29368) completed finite numerical probes and terminal
batch sweeps; CUDA idle, PAUSE retained atB12. A55757575 remains stopped with disk
retained atA21. No long learner or automatic resume scheduled. Terminal solver
added with exact local BR checks, grouped CALL contractions and CUDA graphs;
8/12/14-raise tails cost approximately35ms/0.63s/2.55s per PBS at512 updates when
batched. Numerical fixes are opt-in; historical search defaults remain unchanged.
Long neural-backed solves still fail the batching/implementation stability gate,
even after float64/CALL-decomposition experiments. Exact CALL-only control is
stable to under1e-6 conditional value difference. Do not promote the candidate
on the basis of the20 passing unit tests alone. Supervision and restricted-game
baseline changes are proposals awaiting discussion, not enabled in training.
Report:14November14:56 numerical audit/terminal solving MD, with figure.
Remote results:`artifacts/pbs_numerical_review_20261114`; original code preserved
in`before_sources.tar.gz`. Compact final result archive44,111 bytes, SHA256
`e4b86806fa4a39e90dcbf2711c97c77778d0bd8f7e896c391b9b45c630a28a0e`.
Downloaded and verified locally as`results_final.tar.gz` in the same artifact
folder; extracted JSONs include the final512-update failure and CALL-only control.
No deletions, new rentals, CPU fallback, or changes to saved models/checkpoints.

**14 November 14:02 UTC: finite plateau diagnostics complete; GPU A stopped.**
Both strong learners remain paused at A21/B12 with their checkpoints/replays
retained. No new long run or automatic resume was scheduled. A instance55757575
developed a real CUDA/device fault after most diagnostics completed; following
explicit user approval it is now stopped (`actual_status=exited`,
`intended_status=stopped`), with its disk intact. Do not interpret its unavailable
dashboard/SSH as a new fault or restart it automatically. B58333403 remains
healthy via ssh3.vast.ai:29368, CUDA idle after the final short numerical check.
Findings: skewed early-query supervision, limited gains from warm refitting,
CFR-AVG cancellation sensitivity, and tiny-regret tie sensitivity between
generic and specialized solvers. No production solver changes yet. Report and
figure:14November11:35 PBS plateau diagnostic plan, Sections12-13. Compact
results/source archives under`artifacts/pbs_plateau_20261114/{A,B}`; full models
remain on their disks. Both small diagnostic archives verified locally; no data
deletions, replacement rental or CPU training fallback.

**14 November 00:35UTC: cheap opening-behaviour reporting queued on A/B.**
Latest completed evaluations A15/B9 saved scores but no opening policy tables;
their opening category changes cannot be recovered from those scores. Added a
read-only observer to save the exact linear opening mixture during already
scheduled searches:246x69 float probabilities (~66KiB before compression),
deal-weighted categories/claims and entropy. No new games or search updates.
Source hashes verified; CPU trace parity and unchanged-RNG checks passed.
Separate tmux `pbs_opening_telemetry_A/B` requests a checkpoint-safe pause after
current A17/B10, then automatically restarts the same learner to load reporting.
No current-round work is discarded. Both dashboards now have an Opening moves
table and show the queued reporting reload; normal evaluation ETAs stay visible.
Outputs:`pbs_strong_{A,B}_20261112/opening_behaviour/rNNNN_{collection,evaluation}`.
The round identifies the frozen network (collection uses the previous fit).
Dedicated old-style32min opening reconstructions were not launched.

**13 November 18:35UTC: next-evaluation forecasts added to both dashboards.**
Ports18805/18810 now show the estimated next graph point, evaluation start,
local clock time, expected round, and an approximate timing window. Forecasts
follow the actual round-boundary gate (at least4x the last evaluation duration
in training, minimum1h), using recent round components and evaluation timings.
Active evaluations count down from their logged start; paused/stale/diagnostic
states suppress ordinary forecasts. VM clock skew is handled with relative
durations. Only monitor services restarted; learner PIDs24412/20115 untouched.
Source archive SHA256 verified on both machines; original monitors preserved
as `monitor_before_eta_20261113.py`. Six scheduler/clock/reader checks passed.
B's direct SSH timed out during deployment; its documented proxy worked.

**13 November 17:27UTC: opening comparison complete; both learners active.**
All H074/H152/L030/A011/B005 first-action tables and figures verified locally
in `artifacts/pbs_opening_comparison_20261113` (2.01MiB compressed transfer).
A011 high/pair54.64%/45.01%; B00565.83%/33.61%; H15260.47%/36.40%.
Both search policies shift away from high pairs/two pair/trips toward lower
ranks, with large hand-specific differences. Full interpretation in the
13November15:15 opening-policy MD. A011/B005 solves took32.03/32.01min.
Finite supervisor completed successfully and automatically resumed A.
Live verification: A collecting round14, opening4032/4096 at80%GPU;
B labeling round8 queries at100%GPU. Laptop report-fetch helper finished.

**13 November ~15:30UTC: opening behaviour comparison queued on GPU A.**
`queue_pbs_opening_analysis.py` / tmux `pbs_opening_analysis` waits for the
round13 evaluation to save, then stops only the next just-started collection,
acquires the shared GPU lock, and extracts exact opening averages for frozen
L030/A011/B005 at4096 updates. H074/H152 rows already extracted on CPU;
opening high-card rates59.19%/60.47%. Compact hand/action arrays retained in
`artifacts/pbs_opening_comparison_20261113`; report13November15:15 MD.
Verified CPU linear-mixture test. No sampled games; source hash verified.
Original A learner resumes afterward using exact tmux session matching.
B continues training uninterrupted. No policy/recipe changes or deletions.
Update~15:53UTC: round13 evaluation saved and handoff succeeded. L030 opening
finished in5.14s:72.104% high card,25.257% pairs,1.946% two pair,0.469% trips.
A011 four-ply extraction is running at~0.47s/update; B005 follows. The laptop
helper `fetch_pbs_opening_report.py` (started hidden) retrieves each completed
report with SHA-256 verification, including figures. First3-policy bundle
verified locally,1.16MiB. It updates the experiment index after final success.

**13 November ~13:30UTC: full frozen comparison finished; both learners recovered.**
All ten pairwise cells now available (nine new, one retained historical).
A11/H15250.701% [50.473,50.930]; B5/H15250.252% [49.970,50.533];
A11/L03050.104% [49.803,50.405]; A11/B550.400% [50.055,50.745], balanced
win rates, not exploitability. Full report/figure:13November00:44 experiment MD.
Both queues finished successfully but auto-resume failed because tmux prefix
matching confused `pbs_strong_A_dashboard` with the exited `pbs_strong_A`
learner (and likewise B). Fixed exact `=name` matching, visible resume errors,
and guarded `--resume-only`; two regression tests passed. Synced only the queue
supervisor and recovered both. A is collecting round13 from saved12; B is
evaluating saved7 before continuing. Both workers verified with live GPU activity.
No training/eval recipe change, no data deletion. Full result snapshots retained
locally in `artifacts/pbs_pairwise_overnight_20261113/`.

**13 November ~02:40UTC: dashboard heartbeat corrected.** During pairwise
evaluation the header still measured the paused learner's last event. Both
monitors now show the active evaluation timestamp instead. A was healthy at
100%GPU, advancing3264/4096 opening updates; evaluator event age8s. Restarted
only dashboards18805/18810; learning/evaluation workers were not interrupted.

**13 November ~02:00UTC: frozen five-policy evaluation queues installed.**
A55757575 (175.155.64.241:19239) and B58333403 (ssh3.vast.ai:29368;
direct179.255.127.236:41237) have PAUSE markers on the strong learners.
They finish their current rounds A12/B7, then tmux `pbs_pairwise_A` /
`pbs_pairwise_B` acquire `artifacts/pbs_dual_gpu.lock`, run finite frozen
matrix shards, and restart the same strong learners automatically. Driver
`run_pbs_pairwise_matrix.py`; supervisor `queue_pbs_pairwise_matrix.py`.
Frozen IDs H074/H152/L030/A011/B005, never rolling latest. Shared openings,
4096 cheap scoring rollouts with nested1024 controls; unchanged search budgets.
Output `artifacts/pbs_pairwise_matrix_20261113/{A,B}`. Existing monitors18805/
18810 now include queue state and numeric pairwise CIs. Both HTTP endpoints
verified. All policy input hashes verified on both VMs; CPU tests passed;
real5v5 GPU scoring/cross-play gates run before production. Evaluation failure
is recorded and training still resumes. No deletions or stopped rentals.
Details:13November00:44 experiment MD. Update~02:11UTC: A saved/paused at12,
GPU gates passed (raw score change0.0; two-search smoke18.58s), and production
A011 versus both hybrids started, sharing one4096-update opening (~30GB VRAM).
B still collects round7 and will switch automatically. A VM timestamps remain
~18min behind realUTC; use event counters rather than wall-clock age alone.

**12 November: persistent B dashboard tunnel repaired.**
The remote monitor and learner were healthy, but the laptop's looping
`scripts/tunnel_pbs55.ps1` still recreated SSH connections to the obsolete
179.255.115.6 IP. Updated that script to ssh3.vast.ai:29368 and restarted only
its local supervisor/tunnel. Port18810 now returns the active stronger-target
B run, round1 evaluation. A and both remote training processes were untouched.

**12 November ~03:43UTC: both stronger-target cold learners running indefinitely.**
A55757575 at175.155.64.241:19239: output`artifacts/pbs_strong_A_20261112`,
tmux`pbs_strong_A`, dashboard18805. B58333403 via ssh3.vast.ai:29368
(direct179.255.127.236:41237): output`artifacts/pbs_strong_B_20261112`,
tmux`pbs_strong_B`, dashboard18810. Old depth learners stay paused atA58/B53.
Driver`run_pbs_depth_learning.py --strong`, supervisor`launch_pbs_depth_learning.py`;
deployment`manage_pbs_strong_vm.py`. Cold weights/Adam/replay; same2664 CALL-residual
inputs, modified CFR-AVG,refresh4. Shared4-ply4096 opening; later4096 early,
2048 middle,512 late. Fixed8192 episodes A /4096 B;300k replay/75k recent.
Latest hybrid152k for both evaluations and B proposal.128 trajectories/seat
after first fit, thereafter training >=4x previous eval duration,minimum1h.
No deadline. Five tests/VM and real collection/fit/eval/resume gates passed.
Both confirmed64/4096 opening updates at100%GPU. A clock remains~18min behind.
Approved cleanup reclaimed79.803GiB on A;87.952GiB free afterward. Exact retained
snapshot/checkpoint inventory checked; B~76GiB free. Receipt on A:
`artifacts/pbs_strong_timing_20261112/approved_cleanup.json`. No other deletion.
Dashboards now label152k and300k replay; B's stale-IP tunnel replaced.
Details in12November02:35experiment MD. Rolling checkpoint+64compactslots;
3GiB disk guard and bounded failure retries remain enabled.

**12 November: stronger-target timing complete; learners remain paused.**
Both finite `pbs_strong_timing_20261112` jobs exited successfully. Same hybrid152k
reference on both machines, all seven file hashes matching; B uses it as guide.
Measured full early solves: A batch8,4096 updates13.89s; B batch64,4096 updates
446.64s. Opening projections~32min. Workload projections including query/refresh
allowances: A8192 episodes84–87min/round; B4096 episodes158–160min/round,
evaluation additional. B early batch128 OOM was caught;64 completed. Both small
result bundles verified locally. No new indefinite learner launched yet.
A has8.15GiB free; audited intermediate hybrid snapshots could release77.04GiB
while preserving best/latest/checkpoints/logs, plus verified duplicate archive
2.76GiB. No deletion authorized or performed. B~76GiB free. See12November02:35 MD.

**12 November: GPU B direct public IP changed during the timing setup.**
Vast now reports instance58333403 at **179.255.127.236:41237**;
proxy remains ssh3.vast.ai:29368. The former179.255.115.6 endpoint times out.
Both instances remain running; the latest hybrid152k reference transfer from
A completed successfully. A stays175.155.64.241:19239. Finite stronger-target
benchmarks use`artifacts/pbs_strong_timing_20261112`; old learners stay paused.

**12 November: frozen target-budget diagnostic complete; both learners paused.**
All256 PBSs finished512/1024/2048/4096-update comparisons on frozen A round57.
A saved/paused at58; B at53. Full-size GPU gates passed on both machines.
A shard took329.6s; B217.7s, total9.12GPU minutes. Early root mixture TV
512-to4096 is23.474%, middle6.181%, late0.653%, latest0.353%; network/target
RMSE stays about0.124. Results and figure are in the12November01:58experiment
MD. Compact input, JSON reports, gates and source archive backed up locally
under`artifacts/pbs_target_budget_20261112`. No training resume scheduled.
Dashboards18805/18810 remain up; per-position raw arrays remain on both VMs.

**12 November02:01UTC: both learners pause for a frozen target-budget diagnostic.**
PAUSE markers are set on `pbs_depth_A_20261111` and `pbs_depth_B_20261111`.
B saved round53 and stopped; A finishes its current round before stopping.
tmux `pbs_target_budget_20261112` on both machines runs the finite driver
`scripts/pbs_target_budget_diagnostic.py`, waiting on the common GPU lock.
Same A round57 network and256 held-out PBSs, compact9.15MiB input with verified
matching hash;512/1024/2048/4096 fresh solves per position, same depth/refresh.
Output `artifacts/pbs_target_budget_20261112/shard0` on A, `shard1` on B.
Each has status/events/partial/results plus a full-size GPU parity gate.
No automatic resume afterward. Dashboards18805/18810 remain available.
Plan and results: `2026-11-12_01-58-32_5v5_frozen_target_budget_diagnostic.md`.

**12 November: dashboard loading fix on both retained GPUs.**
Both localhost18805/18810 servers and data feeds were healthy; a clean browser
render/zoom check passed. The 4.82 MB uncompressed Plotly asset took about22s
over either tunnel. `monitor_pbs_depth_learning.py` now precompresses that
asset once, negotiates gzip and supports ETag revalidation. Only dashboard
services were restarted, with previous source saved in each run directory as
`monitor_before_gzip_20261112.py`. New tmux sessions:
`pbs_depth_A_gzip_dashboard`, `pbs_depth_B_gzip_dashboard`.
Training processes and recipes were left running. The opening-budget and
4096-throughout diagnostics are complete; A automatically resumed training.

**11 November10:26UTC:4096-throughout follow-up queued on GPU A.**
The active opening comparison remains uninterrupted. Its automatic resume
launcher now consumes`pbs_depth_A_20261111/queued_all_nodes_evaluation.json`
and runs`run_pbs_all_nodes_budget_eval.py` before resuming training. Same frozen
A round20,256 trajectories/seat and paired streams;4096 at all local solves,
not just opening. Output`artifacts/pbs_all_nodes_budget_20261111`; panel18805.
Three queue/budget tests pass; uploaded source hash verified and token read
back. Original launcher/monitor archived. B continues unchanged. The earlier
opening job's`resume.json` will record the continuation launcher; training
resumes after the follow-up exits. See the09:48experiment MD for details.

**11 November09:56UTC: opening-budget diagnostic running on GPU A.**
A55757575,175.155.64.241:19239: `pbs_depth_A_20261111/PAUSE` requests a
checkpoint-safe stop after round20, now saved. tmux`pbs_opening_budget` runs
`run_pbs_opening_budget_eval.py`, waiting on the common GPU lock, then freezes
the latest compact model, performs a5v5 parity gate, and evaluates512/2048/4096
opening updates with256 paired trajectories per seat. One shared4096 opening
preserves each budget's linear iterate draw and average-belief handoff. The
full5v5 GPU parity gate passed with zero score difference; production reached
128/4096 updates in63.6s at81%GPU,28,258MiB resident.
Output`artifacts/pbs_opening_budget_20261111`; progress/results panel18805.
Later search and network unchanged; driver resumes the original indefinite
learner on success/caught error, recording`resume.json`. Source bundle verified;
previous evaluator/monitor archived. GPU B training remains untouched.
See`2026-11-11_09-48-14_5v5_frozen_opening_update_comparison.md`.

**11 November ~02:07 UTC: cold broad/selective CFR-AVG runs launched on both GPUs.**
A55757575, direct175.155.64.241:19239: tmux`pbs_depth_A`, output
`artifacts/pbs_depth_A_20261111`, dashboard18805. B58333403,
direct179.255.115.6:41237: tmux`pbs_depth_B`, output
`artifacts/pbs_depth_B_20261111`, dashboard18810. Driver
`run_pbs_depth_learning.py`, durable launcher`launch_pbs_depth_learning.py`.
Both cold weights/Adam/replay; previous A round21 and B round30 remain paused.
Both share a four-ply512-update opening within their own run; modified CFR-AVG,
CALL residual representation,refresh4. A broad adaptive2/3/4 later; B complete2
plus hybrid-guided2-ply extensions, with independent trees packed into a forest.
All legal moves remain. Nine CPU tests, actual5v5 GPU parity checks, both
collect/fit/match/checkpoint-resume smokes passed. A first full round:2813 new
labels,533.3s training, then evaluation. B higher batch sweep reached512 roots
on smaller trees. Work-aware forest cap~300k nodes, max512 roots.
128 trajectories/seat vs hybrid74k after first fit then >=60training minutes,
using frozen pilot coefficients and1024 cheap rollout controls; no D1 metric.
Rolling checkpoint+100k replay+64 rotating compact model slots;3GiB guard,
no deadline. No old artifacts deleted. About9GiB free on A,78GiB on B at launch.
Old dashboard services replaced; both local tunnels restored. Details:
`docs/experiments/showdown_rank6/2026-11-11_01-56-31_5v5_cold_broad_and_selective_cfr_avg.md`.
A's VM clock remains about16minutes behind real UTC; use server_time for ages.


**11 November 00:24 UTC: baseline exploration complete; B idle by design.**
All finite baseline jobs exited. B58333403 still has its original learner
PAUSE marker; only the dashboard remains, GPU verified 0% / 2 MiB. A's
learner was untouched. No overnight learner was launched. Two-seed test RMSE:
16k cold CALL 0.12801 vs continuation inputs 0.13019; full 89,159 training
groups 0.10882 vs 0.10719; warm full-data B30 0.09211 vs 0.09309. Longer
paired refitting (one seed, fresh Adam 3e-5) gave CALL 0.10520 vs added inputs
0.10566. No convincing baseline gain; retain CALL. Exact fixed-policy tables
are 32.32 MiB; extra-input search overhead optimized to 7-8%, with unchanged
checked search values. Full write-up/figures in the 10 November representation
screen. Final small evidence archive downloaded and SHA256-verified locally:
`artifacts/pbs55_baselines_20261110/final_results.tar.gz` (343,589 bytes).
Models/tables remain on B; no deletions, rentals, stops or production changes.

**11 November 00:00 UTC: finite baseline follow-ups queued on B.**
The 16k-PBS, two-seed fit comparison remains active. Under the same GPU lock,
`pbs_baseline_timing` will verify/measure computing auxiliary policy features
only on neural refresh updates; `pbs_baselines_full_data` then compares CALL
versus CALL+continuation inputs on all 89,159 training groups (same held-out
positions, two seeds, 24k fitting cap). Outputs are `optimized_timing` and
`full_data` beneath `artifacts/pbs55_baselines_20261110`. No overnight learner
is queued. Original 23:51 source files are preserved in that directory.

**10 November 23:50 UTC: one-hour baseline exploration running on B.**
User authorized the finite exploration, not an overnight learning run. GPU B
58333403, direct 179.255.115.6:41237, tmux `pbs_baselines`, output
`artifacts/pbs55_baselines_20261110`, driver
`scripts/probe_pbs_continuation_baselines.py`. Both numerical unit tests and
all six tiny cold/warm GPU paths passed. Full-float grouped/direct and graph
checks passed; production timing uses normal high matmul precision. Compare
CALL, original compact policy, backwards-constructed compact policy and
CALL+continuation inputs; two seeds, unchanged B30 saved split. 24k cold/8k
warm fitting updates; finite job leaves B paused. GPU A training untouched.
Report: 10 November representation screen, first section. No deletion/stop.

**10 November 23:00 UTC: saved-PBS model screen complete (216 seconds).**
GPU B tmux `pbs_saved_models` exited successfully; original training remains
paused. GPU A learning was untouched. All 10 candidates scored. Test RMSE:
cold MLP both vectors 0.13035, remove marginals 0.13033, remove factors 0.12950;
ridge 0.26416, ridge+MLP 0.13460, scalar MLP 0.14650, depth-6 trees 0.13606.
Frozen B30 reference 0.09501 has a different training/selection history.
These are short supervised fits, not policy evaluations. Small result files
downloaded locally; report and plot in the 10 November representation MD.
Interactive visual: `docs/explainers/pbs_joint_beliefs.html`. No new
continuation-policy run, deletion, or VM stop. B is now idle by design.

**10 November 22:57 UTC: finite saved-PBS model screen running on GPU B.**
A5 completed22:28UTC in11.83min: balanced50.870%[50.364,51.375], paired
A5-minus-B30+0.047pp[-0.577,+0.671] on128 matched trajectories/seat.
Scoring results/raw trajectories saved locally. User then authorized a small
saved-data comparison and a belief visual. B58333403 now runs tmux
`pbs_saved_models`, driver`scripts/screen_pbs_saved_models.py`, output
`artifacts/pbs55_saved_models_20261110`. All10 model paths passed a tiny GPU
end-to-end smoke. Fixed B30 replay,16,384 train/1,024 validation/2,048 test PBS
groups; no new search targets or games. Call/frozen-B references; three cold
vector-input variants; ridge; ridge+MLP; shared scalar MLP; GPU boosted trees
depth4/6. Per-fit cap120s/8k neural updates,400 trees; finite job then idle.
Original validation groups remain out of fitting. Tests and local interactive
explainer are checked in. A learning continues; B's training PAUSE stays.
Report appended to10November representation screen. No deletion or VM stop.

**10 November 22:16 UTC: A5 rescore running on idle GPU B.**
User authorized exactly128 trajectories per seat against hybrid74k. Immutable
representation A round0005.pt (8.18MiB, SHA256 beginning543cc68a281e) was verified
on A, laptop and B. Output`artifacts/pbs_fixed_eval_A5_20261110`, tmux
`pbs_fixed_A5_128`; reusable driver`run_pbs_fixed_snapshot_eval.py` now accepts
the plan's confirmation_games_per_seat (default512). Frozen B coefficients,
first matched confirmation stream,4096 search/refresh4, batches8/16/128.
Two paired-statistics tests and CPU model validation passed; GPU scoring parity
was exactly unchanged. Scored pool advancing at100%GPU. Dashboard18810 shows
A5 under Additional frozen policies with128 target. A training continues;
B training stays intentionally paused after this finite evaluation. No other
experiment, deletion or VM stop. Details in the10November fixed-policy report.

**10 November: B30 and imported A9 fixed-policy evaluations complete.**
Both completed512 independent confirmation trajectories/seat against hybrid74k;
A9 finished20:11:31UTC. Combined1024 rollout controls reduced variance6.26x(B30)
and7.25x(A9), with1.72%/1.55% measured extra runtime. Balanced B30=50.616%
[50.394,50.838], A9=50.388%[50.164,50.611]. Paired A9-minus-B30=-0.228pp
[-0.502,+0.046]. Results and figures saved locally and in the evaluation report.
B training remains intentionally paused; these finite evaluation jobs are done.
No restart or new experiment authorized by the results-analysis turn.

**10 November 18:46 UTC: A9 fixed-policy evaluation queued on B after B30.**
GPU A55757575 continues representation learning unchanged. Its immutable
round0009.pt (8.18 MiB) is hash-verified locally and on B58333403 under
`artifacts/pbs_fixed_eval_A9_20261110`. CPU model validation and paired-CI
checks passed. Tmux `pbs_fixed_A9_after_B` runs
`scripts/run_pbs_fixed_snapshot_eval.py --plan artifacts/pbs_fixed_eval_A9_20261110/plan.json`.
It waits for B30's rollout-control comparison to complete and the GPU lock,
then performs its GPU parity gate and 512 trajectories/seat versus hybrid74k.
All scoring coefficients transfer from B's pilot; no fitting on A matches.
Matching confirmation streams provide paired A9-minus-B30 differences. A9 uses
its original 4096/refresh4, batches8/16/128 representation deployment.
Results and queue appear on18810 under Additional frozen policies. B training
PAUSE remains; no automatic training resume, deletion or VM stop. Report:
`docs/experiments/showdown_rank6/2026-11-10_17-50-05_5v5_fixed_policy_evaluation_and_attackers.md`.

**10 November 18:01 UTC: GPU B saved round30; evaluation research running.**
B58333403 at179.255.115.6:41237 finished round30 and saved, and remains paused
(`artifacts/pbs55_seat_B_20261110/PAUSE`, explicitly user requested). The tmux
`pbs_rollout_controls_high` job holds the existing GPU lock, froze round30
with SHA256 verification, passed GPU parity and swept cheap hybrid rollouts,
then runs256 pilot and512 independent confirmation trajectories per seat.
Initial pilot complete; before any confirmation pool completed, extended the
cheap controls from4/16/64 to256/1024 rollouts using an additional128-per-seat
calibration pool. Original coefficients retained; all methods share the final
512-per-seat confirmation. See baseline_extension.json for provenance.
Output`artifacts/pbs55_rollout_controls_20261110`; driver
`scripts/run_pbs_rollout_control_eval.py`. Same4096/refresh4 CFR-AVG target;
controls change scoring only. No attacker training or automatic training resume.
A55757575 representation learning continues unchanged. No deletion or VM stop.
Report:`docs/experiments/showdown_rank6/2026-11-10_17-50-05_5v5_fixed_policy_evaluation_and_attackers.md`.

**10 November: representation screen complete; new indefinite A learning run active.**
A55757575 remains at175.155.64.241:19239. Its old A run is intentionally
paused. Screen: `artifacts/pbs55_representation_screen_20261110`, dashboard
18805 (`monitor_pbs_representations.py`).40 fits completed; selected model is
`warm_augmented_density_s101` (warm B18 + explicit claim/hand summaries and
log-density features). Gates passed; initial hybrid74k balanced51.261%
[50.156,52.365], paired+0.549pp[-0.543,+1.641] vs B18: no proven strength gain.
Indefinite learner active under tmux `pbs_representation_learning`:
`scripts/launch_pbs_representation_learning.py`, output
`artifacts/pbs55_representation_learning_20261110`. Actual collection verified
at97% GPU. Modified CFR-AVG,1024/2048 training/opening,4096 eval,refresh4,
batches8/16/128;81,435 B labels initially,200k bounded replay. PersistentAdam.
128/seat at45training minutes,256/seat each2h; rolling checkpoint and compact
8.2MiB round snapshots.9.9GiB free at launch,8GiB guard. No deletion.
Round1 completed:6271 new labels,21.97min, accepted fit0.09943->0.09733,
fresh0.10013->0.09585. Brief conditional-opponent feature screen then completed;
no clear gain, so SAME learner resumed from round1 under tmux
`pbs_repr_after_conditional`. Its temporary PAUSE was removed. A proposed
low-LR helper was cancelled without GPU work; no other screens remain queued.
B58333403 at179.255.115.6:41237 continues its existing modified CFR-AVG
training unchanged (round21 completed, GPU100%). Small evidence and figures are local; full screen models
remain on A. Report:
`docs/experiments/showdown_rank6/2026-11-10_11-35-00_5v5_pbs_representation_screen.md`.

**10 November 11:27 UTC: credit outage recovery; B resumed, A training paused.**
Both existing VMs are running and reachable at the direct endpoints below.
Their processes did not survive the stop. B58333403 resumed its existing
round18 checkpoint (model, Adam, replay) under tmux`pbs_seat_B_resumed`;
round19 collection is advancing, GPU100%, approximately80GiB free.
A55757575 is online with its dashboard only; its round13 checkpoint remains.
An intentional`artifacts/pbs55_seat_A_20261110/PAUSE`now reserves A for the
user's proposed representation tests using B replay. Do not resume A's old
training or remove that marker without a new instruction. No representation
screen has been launched. Dashboards18805(A)and18810(B)restarted.

**10 November: two indefinite fixed-seat PBS research runs; hybrid archived.**
GPU A55757575: direct`175.155.64.241:19239`, proxy`ssh7.vast.ai:39150`,
`artifacts/pbs55_seat_A_20261110`, dashboard18805. Shared four-ply opening,
adaptive later depth, current-belief CFR+. GPU B58333403:
`179.255.115.6:41237`, `artifacts/pbs55_seat_B_20261110`, dashboard18810,
two-ply modified CFR-AVG. Both fixed P1/P2,1602 inputs,no square roots,
fresh CALL baseline,refresh4. Driver`run_pbs_seat_dual.py`; launcher
`launch_pbs_seat_vm.py --arm A|B`. No12h deadline. First saved boundaries
automatically apply final evaluator/memory fixes via
`restart_pbs_seat_boundary.py`; PAUSE files belong to those queued restarts.
Do not remove them without inspecting the boundary process.
Cold round28 completed00:16UTC, balanced49.444%[48.905,49.984],512/seat.
Hybrid queue root PAUSE stays in place. Local archive
`artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst`
verified fully:753 files,2.760GiB, published152k, resume152517.
Both VMs retained for research. GPU A clock is~16minutes behind B/laptop.
Common initialization moved using Vast's built-in remote-to-remote copy;
laptop upload was slow. No cross-VM root SSH key was authorized or installed.
See`docs/experiments/showdown_rank6/2026-11-10_00-40-47_5v5_fixed_seat_dual_research.md`.
B's first boundary completed successfully: round1,19.09min,6188 new labels,
accepted fit; round2 started under the corrected evaluator. Its supervisor
is the child of tmux`pbs_seat_B_boundary`; the boundary script now waits on
the indefinite launcher, rather than another pending pause. A's analogous
first-boundary memory/evaluation-sharing update also completed: round1 saved
in41.60min with1318 new labels, and round2 resumed. Backup verification receipt
is local beside the archive. Dashboards now distinguish query labelling from
evaluation, show in-progress labels/time, and measure event age against each
VM's own clock (A has a16min clock offset).

**9 November18:15 UTC: cold-feature learning resumed through12 active hours.**
Research58333403, direct179.255.115.6:41237, tmux`pbs55_cold_learning`.
The six-hour segment finished normally at17:48 UTC, round14,169,901 new labels.
Final512/seat vs hybrid74k: P1 50.099%[49.221,50.977],
P2 46.770%[46.060,47.479], balanced48.434%[47.870,48.998].
User requested continued cold learning. Resumed the SAME checkpoint, Adam,
200k replay, tuned batches and recipe via
`scripts/run_pbs55_cold_continuation.py --hours 12` (12 TOTAL active hours).
Round15 collection verified, GPU100%,84GiB free; dashboard18810 responds.
Periodic256/seat checks each2 training hours and final512/seat retained.
Saved`summary_at_6h.json`; local evidence`artifacts/pbs55_cold_completed_6h_summary.json`.
Approximately another6h including evaluation and round-boundary variation.
No adaptive-depth/CFR-AVG change; hybrid VM untouched. See cold continuation report.

**9 November11:20 UTC: cold-feature continuation queued after warm round20.**
Research58333403, direct179.255.115.6:41237. Warm branch PAUSE requested at
round20 collection; it will save the round and release owner.lock. Durable
tmux`pbs55_cold_learning` waits for this boundary, validates the exact saved
`model_cold_all_residual.pt`, then runs the same feature-learning driver for
six active hours, preserving that candidate's Adam and original round43 replay.
Separate output`artifacts/pbs55_cold_features_20261109`; same18810 dashboard
now uses`monitor_pbs55_feature_comparison.py` and overlays both branches.
First-round128/seat pilot auto-continues;45min128/seat, each2h256/seat, final512/seat.
Cold head is CALL-residual; warm head is transferred bounded. Candidate comparison,
not an initialization-only ablation.4 CPU tests passed locally/onVM; CUDA cold
query-capture gate and end-to-end preflight execute after handoff before learning.
~86GB free; no deletion, no extra VM, hybrid trainer unchanged. Report:
`docs/experiments/showdown_rank6/2026-11-09_11-19-04_5v5_cold_feature_continuation.md`.

**9 November09:11 UTC: feature/query learning resumed through12 active hours.**
Research58333403, direct179.255.115.6:41237, same output and dashboard18810.
First segment completed normally08:26 UTC:14 rounds,6h11min active (5h08min
training,1h02min evaluation),166,028 new labels. Final512/seat versushybrid74k:
P1 50.540%[49.601,51.479], P2 47.572%[46.938,48.206], balanced49.056%
[48.490,49.622]. No convincing gain over original round43's48.909%.
Held-out prediction improved; continue the unchanged recipe for another~6h.
tmux`pbs55_call_learning`: `/venv/main/bin/python scripts/resume_pbs55_feature_learning.py --hours 12`.
Round14 model/Adam/replay/counters preserved; round15 collection verified,
GPU100%,87GB free. Saved`summary_at_6h.json`; next final evaluation gets a
new round-qualified label. Finite budget12 TOTAL active hours, roughly15:00UTC
finish with round-boundary variation; periodic256/seat, final512/seat. Dashboard
now distinguishes total active hours from evaluation minutes. Existing owner
lock,3attempts,12GiB disk guard. Full results and figure in the9November
pipeline research report below. Hybrid VM unchanged.

**9 November02:34 UTC: audited feature/query-learning continuation launched.**
Research58333403, direct179.255.115.6:41237, tmux`pbs55_call_learning`;
output`artifacts/pbs55_call_features_20261109`, monitor`pbs55_monitor`,18810.
Warm-start round43 plus deterministic CALL/range features; preserved200k replay.
Frozen screen: cold lower-RMSE model lost2.663pp; warm model tied withinCI.
One new learning round:6,449 labels,12.8min, freshRMSE.1798->.1578;
128/seat match balanced48.770%[47.511,50.029], not exploitability.
Continuing to6 active hours including pilot; expect around08:15UTC finish.
Depth2/1024 training,2048 opening,refresh4;16k max fit/LR1e-4/persistentAdam.
Query labels35% and old-label refresh10% of collection time. Fromround2,
capture both alternating half-step query distributions and refresh held-out
labels without changing their split. Both-seat CUDA policies/targets/RNG
bitwise gates passed; extra capture cost~2%. Tuned train8/16/128,
eval8/16/64, high candidates tested. Re-sweep afterround2.
Periodic128/256 per-seat4096-update matches; final512/seat independentstreams.
3-attempt wrapper, ownerlock,12GiB diskguard,88GB free; VM retained afterjob.
Original fresh-data round43 and all diagnostic artifacts preserved. Hybrid
training VM unchanged. Report:
`docs/experiments/showdown_rank6/2026-11-09_01-15-00_5v5_pbs_pipeline_research.md`.

**9 November: fresh research run complete, final result retrieved.**
Research58333403 finished normally at round43;379,513 labels,200k replay.
Final1024 trajectories/seat against hybrid74k at4096/refresh4: P1 50.4603%
[49.7872,51.1335], P2 47.3579% [46.8608,47.8551], balanced48.9091%
[48.4907,49.3275]. Saved active duration11.92h. No new research job launched;
VM retained. Final summary downloaded to `artifacts/pbs55_fresh_completed_summary.json`.
The experiment report records final scores and the read-only fitting review.

**9 November00:11 UTC: fresh research training finished; final evaluation active.**
58333403 reached round43/379,513 labels (159,006 query labels),10.22h training.
Final independent1024-per-seat evaluation is in progress:768/seat completed,
balanced48.906% [48.403,49.410] vs hybrid74k,4096/refresh4; NOT final yet.
Periodic round43 score48.475% [47.786,49.163],256/seat. Hybrid55757575 remains
running at122,200 updates,99% GPU,29.3GiB free;122k D1 gap5.04278% [4.96861,5.11695].
Both VMs accessible; local research tunnel changed to verified direct endpoint
179.255.115.6:41237. No training/evaluation schedule changes.

**8 November22:10 UTC: research host recovered automatically.**
Recovery helper resumed58333403 at22:03UTC from fresh-run round38; round39
collection is advancing, GPU100%,90GB free. Dashboard18810 responds again.
Saved active elapsed9.67h excludes outage, so remaining training/final evaluation
remain scheduled.336,309 cumulative PBS labels,143,993 query labels,200k replay.
Recovered round35 fixed-hybrid74k match: P1 48.7065%, P2 47.7663%, balanced
48.2364% [47.5635,48.9093],256 trajectories/seat,4096 updates/refresh4.
Hybrid55757575 also continues:119,835 updates, GPU100%,30.7GiB free; latest118k
direct-D1 gap5.04338% [4.96901,5.11775]. Both dashboards restored; no recipe changes.

**8 November13:40 UTC: credit interruption recovery.**
Both instances had stopped with account balance negative; user topped up and
authorized recovery. Hybrid55757575 resumed via ssh7.vast.ai:39150 using the
existing checkpoint/recipe. Verified updates108780->108781 and GPU100%; dashboard
18805 restored. Latest108k direct-D1 gap5.15018% [5.07605,5.22432];34GiB free.
Research58333403 could not start: Vast says host resources unavailable and
queues the change, but still reports exited/stopped. Hidden laptop worker
`scripts/retry_pbs55_fresh_recovery_20261108.py` retries this EXISTING instance
every5min for up to12h, then resumes ONLY `pbs55_fresh_data_20261108` from its
checkpoint and restores18810. It does not rent/delete instances or restart old
experiments. Status/results: `artifacts/pbs55_fresh_credit_recovery_20261108/`.
The laptop must remain awake for retries. Research results beyond the previously
verified round27 cannot yet be retrieved. No training recipe changes.

**8 November02:56:43 UTC: fresh data/query-learning run launched.**
Research58333403, direct179.255.115.6:41237, tmux`pbs55_fresh_data`.
Output`artifacts/pbs55_fresh_data_20261108`; monitor`pbs55_monitor`, dashboard18810.
Fresh random compact616 network, fresh Adam, EMPTY replay; no old training data.
Depth2/1024 updates,2048 opening,refresh4;2048-4096 trajectories/round.
200k-row replay; internal leaf-query solves and old-label refresh. Batch sweep
through128/256/512 selected16/32/128 early/middle/late; repeat after round2.
43 CPU tests and both-seat CUDA bitwise policy/target/RNG gates passed; smoke
collection/query fitting/checkpoint passed. Dashboard browser/CI/zoom passed.
Approximately12h then final1024/seat evaluation and save/finish; VM retained.
Fixed4096/refresh4 evaluation vs hybrid74k ONLY;128/seat after45 training min,
256/seat each2 training hours. Rolling replay/checkpoint plus per-round model,
Adam and targets;3-attempt wrapper, owner lock,12GiB disk guard.93GiB free.
First production round completed186.4s:2,131 self-play+2,374 query labels,
held-out RMSE0.89379->0.27412; round2 advancing with4,096 trajectories.
Old refresh4 branch finished normally at round68:46.751% balanced wins,
paired-1.943pp[-2.772,-1.114] against round49. Original hybrid GPU unchanged.
Report:`docs/experiments/showdown_rank6/2026-11-08_02-55-00_5v5_fresh_data_and_query_learning.md`.

**7 November23:01 UTC: refresh4 stronger-target learning branch running.**
Research58333403, direct179.255.115.6:41237, tmux `pbs55_refresh4_learning`.
Output `artifacts/pbs55_refresh4_learning_20261107`; dashboard18810 now points
here. Exact round49 weights/replay42–49; Adam warm-start from saved round50,
explicitly not an exact49 resume.2048 ordinary/6144 strong training searches,
refresh4; existing bounded deeper teachers stay fresh each update. Persistent
belief-weighted Huber fitting. Fixed4096/refresh4 matches against hybrid74k:
128/seat at45/90 training minutes, final512/seat; reuse round49 baseline48.694%.
About145min training and33min evaluation; save and stop job around3h, leave VM
running. CUDA target/traces gates and end-to-end fitting smoke passed; production
collection advancing, GPU100%,94GiB free. Every new round saves model+Adam+replay.
Old weighted run remains paused at50; separate original5v5 hybrid continues.
Report: `docs/experiments/showdown_rank6/2026-11-07_23-01-00_5v5_refresh4_stronger_target_learning.md`.

**7 November: approved5v5 snapshot thinning completed; original recipe resumed.**
VM55757575 via ssh7.vast.ai:39150. Gracefully checkpointed at90375 under the
queue owner lock. Removed12 scored intermediate snapshots:56k,58k,62k,64k,66k,
68k,72k,76k,78k,82k,84k,86k. Reclaimed7.865GiB; steady free32.441→40.306GiB.
Kept500, every10k through90k,88k, and the explicitly pinned74k reference.
90k is best on both attacker-seat win metrics and combined gap. Scores/logs and
the latest resumable checkpoint retained; checkpoint stat/score hashes unchanged,
74k/latest compressed policy components checksum-verified. Evidence locally:
`artifacts/showdown55_thinning_20261107.json`; VM run's
`approved_thinning_20261107.json`. Restart session
`showdown_55_after_thinning_20261107`; same8M/batch8192/2k publication schedule.
Checkpoint decompression temporarily consumes additional disk during startup.
Other games and research VM unchanged; no new research experiment launched.

**7 November19:34:30 UTC: round49 neural-refresh comparison complete.**
Research58333403 finite `pbs55_leaf_refresh_round49` finished; training stays
paused at50.512 trajectories/seat/arm,4096 CFR+ updates. Refresh1/4/8 balanced
wins47.970/48.694/47.312%; total evaluation31.62/22.28/20.35min. Refresh4 versus1
paired+0.724pp[−0.001,+1.449],1.42x faster; refresh8 P2−1.593pp[−2.654,−0.531].
No8192 follow-up: neither arm met the1.7x speed gate. Dashboard18810 and the
neural-refresh experiment report contain completed results. No new work queued
or production settings changed during the results review.

**7 November18:51 UTC: round49 neural-refresh experiment running.**
Research58333403, direct179.255.115.6:41237, tmux`pbs55_leaf_refresh_round49`.
Output`artifacts/pbs55_leaf_refresh_round49_20261107`; dashboard18810 dedicated
refresh panel. Fixed round49, hybrid74k, alternating CFR+, linear private draws,
batch8. Cache raw neural heads per alternating half-step; current reaches,
exact calls and bounded zero-sum projection remain fresh.25 CPU tests and full
246-hand CUDA bitwise gates passed. Local refresh4/8 speedup1.2–1.6x.
Four128-row paired pools/seat/arm,4096 updates; reuse prior512/seat refresh1.
Optional8192 gate requires>=1.7x early/middle speed and<=1pp balanced loss;
current measured speed fails that gate, so only fixed-budget arms expected.
Per-pool resume/owner lock/three-attempt wrapper. Training stays paused at50.
Previous precision extension finished17:53:23: final balanced4096 wins47.970%
[47.387,48.553], paired versus1024+1.363pp[+0.467,+2.260].94GiB free.
Original hybrid VM untouched. Report in experiments/showdown_rank6,
`2026-11-07_18-46-00_5v5_round49_neural_leaf_refresh.md`.

**7 November17:06 UTC: round49 trajectory precision extension running.**
Research58333403 tmux`pbs55_budget_precision_round49` adds384 trajectories/seat
to each of128/256/512/1024/2048/4096 search updates, for512/seat total. Original128
observations retained. Three new128-row pools share streams across budgets;
pool/seat streams are distinct. Raw observations are pooled for CIs; partial
paired comparisons use matching completed pools only. Dashboard18810 shows N.
Output`artifacts/pbs55_search_budget_round49_precision_20261107`; first new
128-update pool verified advancing. About50min new evaluation time expected.
Nine CPU checks and dashboard checks passed. Per-pool resume, three-attempt
wrapper. Research training remains paused at50 afterward; hybrid VM unchanged.

**7 November16:43:37 UTC: six-budget round49 curve complete.**
New128/256/512 evaluations cost111s total. Balanced wins45.249%,42.766%,42.951%;
reused1024/2048/4096 remain47.472%,47.485%,47.299%. Paired1024-minus512 is
+4.521pp[+2.630,+6.411], showing a substantial search benefit before the higher
budget plateau. Research58333403 stays paused at50, no further jobs queued.
Dashboard18810, experiment report and figure now cover all six budgets.

**7 November16:41 UTC: shorter round49 search budgets launched.**
Research58333403 tmux`pbs55_short_budget_round49` evaluates128/256/512 updates,
128 trajectories/seat, same frozen round49 network and seed as the prior curve.
It reuses the completed1024/2048/4096 results after validating model/config.
Output`artifacts/pbs55_search_budget_round49_extended_20261107`; dashboard18810
shows all six budgets. Training remains paused at50; original hybrid unchanged.

**7 November16:28 UTC: round49 search-budget comparison complete.**
All128/seat comparisons finished in14.34min: balanced win47.472%,47.485%,47.299%
at1024/2048/4096 updates. Paired4096-minus1024=-0.173pp[-1.876,+1.530]; no
established balanced gain. Research58333403 remains paused at saved round50;
no further evaluations or solver experiments queued. Original hybrid unchanged.
Dashboard18810 and the round49 comparison report contain all three budgets/CIs.

**7 November16:14 UTC: round49 search-budget comparison running.**
Research58333403 saved round50 and paused at16:13:28UTC in
`artifacts/pbs55_weighted_overnight_20261107`;71,938 targets/50 accepted fits.
Round49 is the frozen comparison input. The GPU smoke completed; new tmux
`pbs55_search_budget_round49` now evaluates
fixed128 trajectories/seat at1024/2048/4096 CFR+ updates, same round49 network,
frozen hybrid74k, common random streams, fixedbatch8 and paired CIs. No solver
or leaf-refresh changes. Training remains paused afterward. Dashboard18810 has
a dedicated comparison panel. Separate hybrid55757575 continues unchanged.
Output `artifacts/pbs55_search_budget_round49_20261107`;26 CPU tests and dashboard
render checks passed.1024-update production trajectories verified advancing.
Report `docs/experiments/showdown_rank6/2026-11-07_16-09-00_5v5_round49_search_budget_comparison.md`.

**7 November15:19 UTC: both existing GPUs recovered after credit interruption.**
Research58333403: restarted `pbs55_weighted_overnight` and `pbs55_monitor` from
saved round45 (66,045 targets;45 accepted fits); round46 collecting, GPU100%.
Previous process stopped during round46 at14:12UTC. About3.2h of the original
12h runtime budget remains, plus final evaluation; downtime is not charged to
the saved elapsed counter.94GiB free. Dashboard18810 responds again.
Original5v5 VM55757575 is reachable via **ssh7.vast.ai:39150** with arena_key;
advertised direct175.155.64.241:19239 timed out. Existing hybrid-only queue
resumed from checkpoint81,517 toward82k; verified81,525 andGPU100%.35.8GiB free.
Its host clock is approximately15min behind local UTC, so use advancing
iterations/process evidence. Latest completed evaluation remains80k:
D1 gap5.2953% [5.2222,5.3684]. Dashboard18805 restored via proxy tunnel.
The old36h retry worker had expired; recovery here was performed explicitly.
No new rentals, deletions, recipe changes or opponent-reference changes.
Latest research round41:1024-update balanced45.2526% [44.6878,45.8174];
2048-update balanced47.5734% [46.5976,48.5492]. P2 instability persists.

**7 November05:12:57UTC: 12h weighted self-play run launched.**
Research58333403 direct SSH179.255.115.6:41237, tmux`pbs55_weighted_overnight`.
Directory `artifacts/pbs55_weighted_overnight_20261107`; dashboard18810 now uses
`scripts/monitor_pbs55_weighted.py` in tmux`pbs55_monitor`. Old main round59 remains
paused. Compact616 bounded zero-sum value head; weighted Huber LR3e-5/persistent
Adam; specialised solver with adaptive training batches16/32/64, fixed eval8.
Self-play only. Hybrid74k is evaluation only, never an attacker-training target.
Ordinary searches1024; rotating strong buckets2048, rising4096 after3 training
hours. Deeper teachers512, rising1024, including early all-action depth3 roots.
Up to3000 fit steps, early validation stopping;8-round replay. Quick256/seat
every45 training minutes; precision1024/seat every3h plus small2048-search test;
final2048/seat. Around12h then final evaluation/checkpoint; VM is not stopped.
Owner lock and 3-attempt process restart wrapper;10GiB disk guard.22 tests passed.
Original and new artifacts retained. First round verified saved at05:20UTC:
279s,690targets,accepted fit with weighted held-out RMSE0.27605->0.25441.
Round2 running; GPU100%,95GiB free. Initial balanced win versus hybrid46.664%
[45.697,47.632],256 trajectories/seat; no improvement claim yet.
Report `docs/experiments/showdown_rank6/2026-11-07_04-41-00_5v5_weighted_selfplay_and_stronger_search.md`.

**7 November04:13:07UTC: specialised depth-two / hybrid-initialisation pilot complete.**
Research58333403 direct SSH179.255.115.6:41237, dashboard18810 (`pbs55_monitor`).
Original `artifacts/pbs55_20261105/main/PAUSE` remains at round59; GPU idle.
Finite jobs exited. Direct solver passes15 tests plus246-hand double-precision
backups; complete128-trajectory collection61.70s->35.88s (1.72x). Six fixed74k
policy matches finished; hybrid prior helps search but pure hybrid is stronger
as P2. Full-batch optima tested: early16, middle32, late256 (swept through1024).
No production settings adopted, no overnight training launched, no files removed.
96GiB free. Output `artifacts/pbs55_two_action_20261107`; local summary and figures
in report `docs/experiments/showdown_rank6/2026-11-07_04-01-00_5v5_two_action_solver_and_hybrid_initialisation.md`.

**7 November03:25:56UTC: finite PBS5v5 complete-round speed comparison complete.**
Research58333403 direct SSH179.255.115.6:41237, tmux`pbs55_round_speed`.
Original main stays paused at59. Three128-trajectory/512-search-update/2k-fit
rounds each completed:457s versus73s mean,6.27x faster. All fits selected step0.
Paired256/seat frozen74k matches complete:18m29s wide versus2m13s compact.
Compact-minus-wide P1=-2.350pp[-4.563,-0.137], P2=+0.002pp[-1.656,+1.659].
Outputs`artifacts/pbs55_round_speed_20261107`; dashboard18810 has a new panel.
Four CPU tests and GPU unused-backup parity checks passed. Finite job reported
completion without resuming production.96GiB free at launch. No artifacts removed.
Report`docs/experiments/showdown_rank6/2026-11-07_02-37-00_5v5_pbs_complete_round_speed.md`.

**7 November01:50UTC: PBS5v5 paused at59; speed screen complete.**
Research58333403 main saved59/54,782 targets at01:41:35; `main/PAUSE` remains.
Finite speed jobs completed; main training has not resumed. Cached wide local
solves improved1.50–3.08x, with floating-point trajectory differences measured.
New616-input model: matched held-out RMSE0.23675 versus fresh wide0.25162;
streamlined512-update/batch8 solves6.39x faster early,4.45x middle,1.69x late.
Its streamlined/unstreamlined paths pass bitwise512-update GPU checks. Real128
trajectory collection completed70.58s/145targets. Dashboard18810 retains all
results. Report `docs/experiments/showdown_rank6/2026-11-07_01-30-00_5v5_pbs_value_search_speed.md`.

**7 November01:30UTC: PBS5v5 pause queued; caching/compact-value screen queued.**
Research58333403 will finish round59 and save, then `pbs55_speed` acquires the
existing owner lock. `main/PAUSE` remains; no automatic production resume.
Finite runner `scripts/run_pbs55_speed.py`, output `artifacts/pbs55_speed_20261107`:
exact range-contribution reuse,616-input model, matched8k-update supervised fits,
and batch8–128 sweeps. Dashboard18810 has a separate speed panel. CPU correctness
tests passed; no GPU speed/quality claim yet. Latest round56 fixed74k scores:
P1 50.167% [49.498,50.836], P2 45.162% [44.593,45.731].

**6 November12:41 UTC: PBS5v5 training resumed from round29.**
User authorized continuing on research58333403 after the completed opening-depth
comparison. Existing `pbs55_main` recipe/schedule restored from `main/checkpoint.pt`;
round30 collecting640 trajectories, GPU100%,99GiB free. Eight startup tests passed.
Depth2/512 search updates, persistent Adam/replay and evaluation schedule unchanged.
Pause marker preserved as `main/PAUSE.before_resume_round29`; dashboard18810 active.
Depth comparison results remain in `artifacts/pbs55_depth_comparison_20261106`.

**6 November10:55 UTC: research5v5 paused at round29; opening-depth comparison running.**
Research58333403: `pbs55_depth_compare` runs depth2 throughout, then depth4 opening
and depth2 afterwards, same saved round29 network and frozen74k opponent.
512 trajectories/seat each,512 search updates, paired uniforms, complete128-row
cohort plots on dashboard18810 (`pbs55_monitor`). No automatic training resume.
`main/PAUSE` retained; training saved29 at10:43:46UTC. Comparison directory
`artifacts/pbs55_depth_comparison_20261106`; report
`docs/experiments/showdown_rank6/2026-11-06_10-55-03_5v5_pbs_opening_depth_comparison.md`.
Full depth4 opening benchmark:1.97s/update,18.91GiB peak,~17min for512 updates.
Streaming sampled iterates preserves linear private sampling without storing
all512 policies. Separate original5v5 recovery worker remains unchanged.

**5 November23:55 UTC: 5v5 PBS research launched, continuous with no deadline.**
Research58333403 runs `pbs55_main`, directory `artifacts/pbs55_20261105/main`;
dashboard18810 (`scripts/tunnel_pbs55.ps1`). Fresh246-hand value network,
depth2/512CFR+ updates,2k fitting/persistentAdam, four-round replay. Tuned
batch8/inference32768, initial256 collection trajectories. Fixed74k hybrid
reference in `artifacts/pbs55_20261105/reference74k_import/average_policy`;
READY iteration and prefix hashes verified. First planned evaluation1280/seat
after >=2 training hours and earned20% evaluation credit. User's12h is a review
window, not a stop. Eight tests and GPU gates passed; round1 collecting.
Report: `docs/experiments/showdown_rank6/2026-11-05_15-18-00_5v5_pbs_continuous_research.md`.

Earlier4v4 research paused safely after round38; checkpoint/replay retained.
Both VMs stopped at provider level during setup. Research restarted. Source
55757575 remains stopped because Vast reports GPU resources unavailable;
36h hidden laptop retry (extended6November; until7November11:53UTC)
`scripts/retry_showdown55_20261105.py` restores only its
existing5v5 training when possible (no rentals/deletions). Status in
`artifacts/pbs55_20261105_recovery/status.json`.
Native Vast copy can read a stopped source. Do not query its destination while
copying into a running container: negative overlay lookup caching made the first
destination inaccessible. A second, unqueried destination worked after completion.

**5 November13:15UTC: PBS69 learning results reviewed; run unchanged.**
Round31 reached7.57training hours/16,059 target rows; best-policy match running
on research58333403, GPU100%,104GiB free. Round15 vs B: P1 48.654%
[47.813,49.495], P2 45.631% [44.925,46.337]; improvements over round3 are
2.03pp/6.17pp. Round23 vs J: P1 53.366% [52.485,54.247], P2 48.149%
[47.394,48.904]. These are fixed-opponent scores, not exploitability.
Report and graph appended to `docs/experiments/69_claim/2026-11-05_02-40-00_69_claim_pbs_overnight_learning.md`.

**5 November05:13 UTC: continuous PBS69 schedule active; no deadline.**
User requested ongoing training/evaluation with no time limit. Updated
`resume_pbs69_precision.sh` uses `--continuous --precision-eval`; the
checkpoint-boundary restart completed, preserving round5 and starting round6.
Keep B after07:36UTC (1,024 trajectories/seat), then rotate J/best/B with
1,280 per seat. At least2 measured training hours between checks; wait longer
to respect earned20% evaluation credit. No final phase or lifetime time cap.
Six scheduler tests passed. `main/midpoint_schedule_update.json` reports
`resumed` at05:13:54UTC; dashboard confirms continuous mode and next B check.
Separate5v5 unchanged.

**5 November04:52 UTC: authorized one-midpoint evaluation schedule queued.**
Research58333403: `pbs69_schedule_update` is waiting for round4 to finish and
save, then automatically restarts `pbs69_main` with the corrected schedule.
One B midpoint evaluation:1,024 trajectories/seat after07:36UTC and earned
compute credit; final B/J/best counts chosen from remaining20% compute target.
Original12:36UTC deadline retained. The prior30-minute progress cap would
have blocked its48-minute planned job; the midpoint now has an explicit
fixed count and no such cap. Four budget tests passed. Dashboard queue note
updated. Verify transition via `main/midpoint_schedule_update.json` (currently
`waiting_for_saved_round`), then `main/status.json`. Separate5v5 untouched.

**5 November04:45 UTC: match optimization completed;69 training resumed.**
Research58333403: `pbs69_main` resumed round4 with `--precision-eval`, verified
collection and100% GPU utilization. Original12:36UTC deadline retained.
Independent B confirmation:1,024 trajectories/seat in26.61min; P1
46.625% [45.516,47.733], P2 39.463% [38.529,40.397]. Fixed16-row searches,
sorted private iterates, omitted unused averaging, ascending-claim scheduling
across turns/seats, and independent-pilot action controls. Approximately2.65x
trajectory throughput and2x less variance; measured controls cost1.06seconds.
Eighteen targeted tests plus GPU policy/scheduling gates passed. Adaptive
numerical batches remain rejected. Production reserves compute for complete
fixed-count pools, targets20% evaluation time, and reports actual precision.
Dashboard18809 includes confirmation; separate5v5 untouched. Research free
space105GiB. Local result: `docs/data/pbs69_eval_confirmation_20261105.json`.
Report: `docs/experiments/69_claim/2026-11-05_03-35-00_69_claim_match_evaluation_optimization.md`.

**5 November 03:00 UTC: user-requested pause for production-match timing.**
Research58333403 only: `main/PAUSE` set; trainer saved round3 and paused at03:02:34.
Production benchmark completed03:20:16: 256 trajectories/seat against B,
512 search updates, match batch256. P1 47.986% [44.770,51.202], P2 38.706%
[35.989,41.422]. Total17.66min; 99.96% in local solves. Old evaluation caps
are inadequate. Evidence `artifacts/pbs69_20261105/match_benchmark/B_256_256.json`
and local `docs/data/pbs69_production_matches_20261105.json`. Research GPU now
idle; training remains paused, no automatic resume queued. Separate5v5 continues.

**5 November: 5v5 approved snapshot thinning completed and training resumed.**
Removed 51 superseded policy snapshots under the authorized retention rule;
kept first, every 10k, best by each score, and latest two (eight snapshots total).
Checkpoints, scores and logs retained. Free space rose 14.90 to 35.25 GiB;
resumed `showdown_hybrid34`, verified iteration 59150 and GPU activity.
Estimated next 12h growth 5–7 GiB, leaving comfortable margin above the 15 GiB guard.
Audit: `artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/approved_thinning_20261105.json`.

**5 November 02:36 UTC: 69-claim PBS overnight training launched.**
Research58333403: benchmark and correctness checks passed, ten-hour trainer
`pbs69_main` and dashboard18809 running. Depth2/512 CFR+
updates, persistent Adam, 2k fitting steps, fixed B/J/mu11/rho07 evaluations.
Selected opponent exports verified; no old continuation tables copied.
Batch16/inference chunk65536; opening batch1; captured engines bounded to
one tree. Collection starts128 trajectories, adapts by measured round time.
Nine remote tests and all three live opponent smokes passed. Stop around12:36UTC.
See `docs/experiments/69_claim/2026-11-05_02-40-00_69_claim_pbs_overnight_learning.md`.

**Earlier 5 November status check:5v5 stopped on disk guard, not a training crash.**
VM55757575 accessible at`175.155.64.241:19239` with`arena_key`; GPU idle.
Rotation stage`disk_space_required`; last resumable iteration59069, saved
4November18:46UTC. `latest_checkpoint.pt.zst` exists (~2.0GiB); latest publication58k.
Free space below15GiB threshold (df rounds to15G).5v5 snapshots total~34GiB,
already use compressed prefix components; whole5v5 folder~37GiB. Older game
folders also occupy space. No artifacts deleted, no bypass of disk guard,
and no restart attempted while below threshold. Snapshot thinning requires
user approval under their standing no-deletion-without-consultation instruction.

**5 November01:24 UTC: PBS30 recipe screen completed.**
All13 screening candidates and3 independent confirmations finished in3h49m.
Research58333403 is idle, monitor18808 remains running; local tunnel restored.
No69-claim run queued. Confirmation8,192 trajectories/seat: original P1/P2
49.822/48.963%; extra16k fitting49.726/48.552%; support1e-4 49.696/49.157%.
Extra-fitting screen gain did not replicate; no modification clearly improved
combined historical performance. Full results/CIs in recipe-screen report and
`docs/data/pbs30_recipe_screen_results_20261105.json`. No artifacts deleted.

**4 November 21:35 UTC: PBS30 value recipe screen launched.**
Supersedes the corrected D1 queue below: user requested stopping those evaluations.
`pbs30_corrected_eval` was interrupted; completed scoring blocks/caches retained,
both old pause markers remain set. Research VM58333403 only (`ssh3.vast.ai:29368`).
Session `pbs30_recipe_screen`, log `artifacts/pbs30_20261104/recipe_screen/run.log`;
dashboard18808 now serves the recipe screen. Separate5v5 untouched;106GiB free.
Queue: same round61 replay fitted4k/8k/16k extra steps; frozen bounds/support
variants; four refresh rounds each for bounds, support and search-query coverage.
Historical opponent only,2,048 trajectories/seat screening; baseline and best two
families confirmed independently on8,192/seat. No new D1 jobs or open-ended training.
34 tests pass locally/remotely; GPU baseline policy/value equality is bitwise.
Real64-root/128-update timings: baseline0.514s,bounds0.525s,support0.525s.
GPU collection, independent query labeling and fitting smoke passed.
Put `PAUSE` in the recipe_screen directory to pause at a phase boundary.
Report: `docs/experiments/30_claim/2026-11-04_21-17-00_30_claim_value_recipe_screen.md`.

**4 November 20:53 UTC: corrected overnight PBS30 evaluation queue launched.**
Research VM58333403 (`ssh3.vast.ai:29368`) only; no new training. Session
`pbs30_corrected_eval`, runner `scripts/run_pbs30_corrected_evaluation.py`,
log `artifacts/pbs30_20261104/main/corrected_eval.log`. Queue: round61 D1
4,096 trajectories/seat (60min), rounds61/1/24 versus historical best8,192/seat
(20min each), then round24 D1 2,048/seat (45min). Caps are split equally between
seats and checked between completed blocks. D1 begins with64/seat, then256;
fixed-opponent blocks1,024. All use deterministic canonical64,512 CFR+ updates,
GPU belief arithmetic and fresh private search draws. Corrected D1 uses64
conditional past samples and exact fresh-iterate means; single-stream only.
Round61 reuses validated `response_service_v7` caches, never its smoke scores.
Completed scoring blocks, CIs and resume state live in `main/corrected_eval/`;
place `PAUSE` there to pause at a block boundary. Original `PAUSE_PRECISION`
stays set. Dashboard18808 publishes each completed block with corrected labels.
32 tests passed locally and remotely. Confirmed active query construction,
100% GPU utilization and HTTP200 on18808 after launch.
Separate5v5 untouched. Planned maximum roughly2h45 plus final blocks.

**4 November: PBS30 D1 response-service implementation and benchmarks.**
Research VM58333403 only (`ssh3.vast.ai:29368`); old precision queue completed
at17:32 UTC and `main/PAUSE_PRECISION` is set. No new training. Corrected
accuracy panel is complete under `artifacts/pbs30_20261104/response_service_v5/`.
Single-stream whole-game smoke and disk-cache replay passed under
`response_service_v7/`: identical scores after restart, zero new attacker rows.
All benchmarks finished19:17 UTC; research GPU idle. Final single-stream panel
took93.68sec versus155.61sec for the previous method. Cold whole-game smoke
took243.71sec; exact disk-cache replay18.82sec. `pbs30_monitor` remains on18808;
old evaluations stay paused. No benchmark worker remains running.
Use deterministic reductions, canonical64 numerical batches and GPU belief
updates for both playing and query targets. Eight-way query concurrency passed
fixed-shape tests but crashed mixed-tree scoring; it is disabled by default.
30 correctness tests pass locally/remotely. Separate5v5 untouched.
Report: `docs/experiments/30_claim/2026-11-04_17-35-00_30_claim_integrated_d1_response_service.md`.

**4 November 16:32 UTC: PBS30 range-scoring benchmark queued.**
Update16:44: fixed-opponent sweep completed, selected4096 at30.44 trajectories/s;
variance reduction7.07x P1 /6.18x P2.20 tests pass locally/remotely. D1 benchmark
now active. Resumed precision queue validates the completed benchmark and then
uses range scoring for remaining fixed-opponent jobs, retaining8192 samples/seat.
Original completed binary records stay intact. Saved evidence locally:
`docs/data/pbs30_range_eval_20261104.json` (D1 pending in this copy).
Same research VM58333403, tmux `pbs30_range_eval`. Eighteen correctness tests
pass locally and remotely. Current precision evaluation finishes its active
job, then exits at `PAUSE_PRECISION` (marker `range_eval_benchmark`). The new
benchmark waits on the same owner.lock, tests binary1024 versus range batches
1024/2048/4096 and a separate512-per-seat D1 test. It removes its own pause
marker in finally; the tmux shell then resumes the original precision queue
automatically, even if the benchmark fails. No new training. Status and scores
under `main/range_eval/`, log `main/range_eval.log`; active status on18808.
Report: `docs/experiments/30_claim/2026-11-04_16-30-00_30_claim_range_evaluation.md`.

**4 November 14:03 UTC: expanded PBS30 evaluation queue installed.**
Same VM58333403. `pbs30_eval` is finishing its original D1 timing check;
`pbs30_precision` waits on the same owner.lock, then automatically runs batch
tuning up to4096 and larger evaluations. No simultaneous GPU evaluator and no
new training. Queue: `scripts/run_pbs30_eval_precision.py`; log
`artifacts/pbs30_20261104/main/precision_eval.log`; plan `precision_queue.json`.
Targets per seat: final round61 D1 8192 (128 particles, two-hour total cap),
historical best65536, and rounds1/13/24/42 historical best8192 each. Actual
counts/partial CIs are saved; time budgets can stop short of requested counts.
Dashboard18808 restarted with queue display.13 correctness tests pass locally
and remotely. Completed8192/seat head-to-head: P1 48.9502%, P2 48.7793%,783.98sec.
Fixed-opponent batching is about8x faster than old scalar evaluation; no such
speedup has yet been established for D1. See PBS30 experiment report.

**4 November 13:42 UTC: PBS30 batched evaluation follow-up active.**
Training61 rounds complete. Stopped old remaining search-budget comparisons
and their supervisor to prioritize evaluator efficiency. Same VM58333403;
tmux `pbs30_eval`, monitor `pbs30_monitor`, localhost18808. Queue:
`scripts/run_pbs30_eval_followup.py`, log `main/fast_eval.log`, same PBS owner.lock.
Batch64/256/1024 measured6.8/13.3/21.3 games/sec against historical best30 policy;
selected1024. Now8,192 games/seat vs best1110m O4, then512/seat D1 with128
particles and exact zero-own-reach particle pruning. Counts/budgets recorded.
12 tests passed. Dashboard served-JavaScript newline escaping fixed and tested
against actual HTTP HTML; data endpoint was healthy throughout. No new training.

**4 November 13:22 UTC: PBS30 training complete; final evaluation running.**
61 rounds,6.007 measured training hours,1,088,740 targets. Final target RMSE
0.05149 (changing bootstrap targets, not oracle error). No recurrence of the
sampler assert after repair; one unexplained evaluation process interruption
at round23 recovered automatically. Final checks still queued in `pbs30_main`.
Routine P1 D1 counts only0–48 games: gap results are statistically inconclusive.
Larger final P1 check completed160 games; P2 still advancing beyond3,000.
Disk107GiB free. Do not launch more training over final evaluations.

**4 November 05:54 UTC: PBS30 rounds2 and3 completed after sampler repair; round4 running.**
All42,366 saved targets across rounds1–3 have finite values and positive joint
deal mass. Round3 took277.19sec and discarded11 impossible exploratory branches.
Persistent Adam advanced to4,500 steps; checkpoint/replay saved. Main, monitor
and bounded-recovery supervisor sessions are live. Compatibility check costs
about0.17ms per2,048-PBS batch. No post-training exploitability claim yet.

**4 November 05:49 UTC: PBS30 sampler failure diagnosed and repaired; round2 complete.**
The old PBS18 collector assumed nonempty individual ranges imply a possible
joint deal. This holds with two cards per player/four suits but not with three.
Exploration plus learned sparse policies created incompatible supports, causing
an all-zero multinomial distribution and a CUDA assert. Three retries reproduced
the failure. New `pbs30_sampling.py` drops/logs impossible exploratory branches,
uses FP64 for compatibility/marginal checks and rejects other invalid action
probabilities explicitly. Nine tests passed; the actual round1 network reproduced
the legacy failure on a saved CPU example. Round1 targets audited: all valid.
Round2 completed05:49:45, discarding25 impossible branches; round3 underway.
Same VM/session/queue below. Evidence: `main/joint_support_reproduction.json`.

**4 November 05:12 UTC: PBS30 overnight learning running.**
Research VM58333403 (`ssh3.vast.ai:29368`, explicit arena_key), tmux
`pbs30_main`; read-only monitor `pbs30_monitor`, local port18808.
Six measured training hours, then frozen-network search-budget and attacker
population comparisons; roughly8 hours including budgeted evaluations.
16,384 trajectories/round, depth2,512 alternating CFR+ updates,2,000 fit steps,
persistent Adam. No terminal teachers. All legal actions retained.
Selected TF32,262144 leaf-row budget,65536 inference chunk; sweep reached2048
roots. Backup reuse gave6.89x kernel speedup over small strict-FP32 baseline;
deterministic GPU equivalence was bitwise exact. Six tests passed.
Log/status/checkpoint: `artifacts/pbs30_20261104/main/`.
Bounded recovery: tmux `pbs30_supervisor`, at most3 retries from completed
checkpoints; respects PAUSE, disk guard and completion.108GiB free at launch.
Initial P1 D1 evaluation timed out without completed games; P2 completed128.
Do not interpret this incomplete initial record as a measured gap.
Report: `docs/experiments/30_claim/2026-11-04_04-41-47_30_claim_pbs_overnight_learning.md`.
Separate5v5 untouched. Do not resume old PBS18 or2v5 jobs over this run.

**4 November: same32-seed continuation comparison complete; research GPU idle.**
Actual round16 gap2.323379%; identical opening strategies plus accurate terminal
tails2.241872% (CPU/FP64 verified). Opening probabilities matched exactly.
All256 network-driven opening iterates plus terminal tails score1.569628%:
most of this discrepancy is finite opening-mixture integration, not later
continuation replacement. Runtime169sec. Results under
`artifacts/pbs18_20261104/paired32_terminal_tail/`, log `paired_tail.log`.
VM58333403 preserved; separate5v5 untouched; no30-claim job launched.

**4 November 03:32 UTC: controlled oracle comparison complete; research GPU idle.**
Round16-network-driven opening plus accurate matched terminal tails: gap
1.56962783%, independently verified, versus saved oracle-driven opening1.56092784%.
These are diagnostic terminal-tail policies, NOT the repeated neural resolver
(round16 remains2.32337905% with32 seeds). Network opening alone shows little
loss here; later handoffs/search/finite mixture remain unisolated. Runtime18.82min
plus14.7sec verification. Report/data/figure downloaded and SHA256 checked.
VM58333403 preserved, no30-claim run started. Separate5v5 untouched.

**4 November 03:14 UTC: controlled oracle/network opening comparison launched.**
Research VM58333403 (`ssh3.vast.ai:29368`), tmux `pbs18_network_oracle_tail`,
existing owner.lock. Latest round16 network drives256 opening CFR+ updates;
each iterate receives accurate matched terminal continuations. Compare against
saved oracle-driven opening1.560928% with the same complete-policy averaging.
This isolates opening leaf values; it is NOT full repeated oracle deployment.
Probe completed680 fresh queries in21.25sec; saved-query round16 RMSE0.06523.
Log `artifacts/pbs18_20261104/network_oracle_tail.log`; outputs in
`network_opening_oracle_tail/`. Independent CPU final check and report automatic.
Report `2026-11-04_03-10-00_pbs18_oracle_network_comparison.md` in showdown experiments.
Estimated18..22min. Separate5v5 unchanged; no new training or CFR-AVG run.

**4 November 03:02 UTC: ten-round extension complete; research GPU idle.**
Rounds07..16 trained without intermediate evaluation. Final round16 gap
2.32337905% with32 hidden seeds, independently CPU/FP64 verified. Compare with
round05 2.89635% and round06 3.60522% at32 seeds. Final P1/P2 wins against
fullBR52.093695%/45.582926%. Training about9.5min, evaluation8.7min plus
verification. Final report/figure downloaded and SHA256 checked. VM58333403
preserved, no follow-on job. Separate5v5 untouched.

**4 November 02:44 UTC: ten-round neural block extension launched.**
VM58333403, tmux `pbs18_block_extend`, same owner.lock and block_learning.log.
Launcher `scripts/extend_pbs18_block_learning.sh` gates on a resumed smoke, then
resumes round06 and replay to train rounds07..16 with no intermediate policy
evaluation. User selected32 seeds for final round16, followed by independent
CPU verification. Destination `block_learning/final_round16/`; earlier round05
128-seed result stays intact. Same training settings; roughly10min training
plus9min evaluation. No other job queued; separate5v5 untouched.

**4 November 02:29 UTC: neural block learning complete; research GPU idle.**
Six learning rounds finished. Best routine checkpoint round05: 2.89635% gap
with32 hidden seeds; final128-seed gap2.45922174%, independently CPU/FP64
verified. P1 win against fullBR51.946576%; P2 win45.594202%. Round06 regressed
to3.60522% on32 seeds. Final report/figure/verification downloaded, SHA256 checked.
VM58333403 preserved; no follow-on run or VM stop. Models and policies remain
under `artifacts/pbs18_20261104/block_learning/`. Separate5v5 untouched.

**4 November 00:48 UTC: depth-two neural block learning launched.**
Research VM58333403 (`ssh3.vast.ai:29368`, arena_key), tmux
`pbs18_block_learning`, existing PBS owner.lock. Ten tests and an end-to-end
GPU/CPU-verified smoke passed. Six rounds, 16,384 sampled trajectories/round,
256 CFR+ updates/block, shared rich value net, 2,000 fit updates/round.
Strict depth2, exact calls, no terminal teachers or extra tail; sampled block
deployment without action smoothing. Exact32-seed full-BR evaluation each
round; final128-seed evaluation and independent CPU verification automatic.
Log: `artifacts/pbs18_20261104/block_learning.log`; outputs in `block_learning/`.
Report: `docs/experiments/showdown_rank6/2026-11-04_00-40-00_pbs18_neural_block_learning.md`.
Separate5v5 unchanged. Do not resume old2v5 or old iterativePBS over this run.

**3 November 23:56 UTC: depth-two matched oracle complete; research GPU idle.**
VM58333403 is preserved, not stopped. Final256-update full-BR gap1.56092784%,
independently CPU-verified. Construction37.65min;99.58% supplying leaf values.
Scores, figure and completed experiment report downloaded and archive hash
verified. No follow-on training launched. See `docs/explainers/rebel_and_bluff_poker.md`
for the4November visual comparison. Separate5v5 unchanged by this work.

**3 November 23:18 UTC: depth-two matched-oracle diagnostic active.**
VM58333403 (`ssh3.vast.ai:29368`, `arena_key`), tmux `pbs18_depth2_oracle`.
Seven tests passed. 256 opening CFR+ updates; batched terminal teachers retry
until local full-BR gap <=0.02 percentage points, with a hard accuracy failure
at16,384 teacher updates. All-iterate reach-weighted complete-policy integration;
scores/policies at8/32/64/128/256; independent CPU final check and report automatic.
Log: `artifacts/pbs18_20261103/depth2_matched_oracle.log`; outputs alongside in
`depth2_matched_oracle/`. Uses PBS owner.lock. Previous sampled per-action
comparison finished and independently verified: depth4 gap15.751105%, depth6
gap12.036345%. Separate5v5 unchanged. Do not resume old2v5 or old iterative PBS.

**3 November 22:22 UTC: sampled per-action PBS comparison active.**
Idle VM58333403 (`ssh3.vast.ai:29368`, `arena_key`) now runs tmux
`pbs18_sampled_receding`, serialized by the existing PBS owner lock.
Eight tests passed. Depth4 then depth6, 256 updates, 64 hidden seeds each,
same capacity_rich model and independent CPU full-BR checks. Log:
`artifacts/pbs18_20261103/sampled_receding.log`. Results in `sampled_receding/`.
Report: `2026-11-03_22-20-45_pbs18_sampled_per_action_resolving.md`.
5v5 verified active separately: preparing34k publication, latest completed32k,
24GiB free. No training settings changed. Old2v5 stays paused.

**3 November: PBS deployment and bootstrap follow-up complete.**
VM58333403 (`ssh3.vast.ai:29368`) is idle after successful completion; preserved,
not stopped. Both depth comparisons, independent full-BR checks, and replanning
diagnosis are complete. Four bootstrap rounds and the lower-LR retention check
did not improve the incumbent depth4 averaged-block gap of 1.31179%.
Final selected hidden32 gap: 1.42039%. Compact scores and figures downloaded to
`docs/data/pbs18_bootstrap_20261103.json` and `docs/figures/`.
Reports below are updated. No 30-claim job launched. Do not resume the old
iterative PBS or 2v5 queues by default. Separate 5v5 was not changed by this work.

**3 November18:15 UTC: PBS deployment comparison and bootstrap follow-up.**
VM58333403 is reachable at `ssh3.vast.ai:29368` with `arena_key`.
Session `pbs18_deployment` runs the requested depth4/depth6 average-block,
every-action average, and hidden sampled-block comparisons (256 updates,
64 private seeds). Exact full-BR checks follow. Session `pbs18_bootstrap`
waits on the same `artifacts/pbs18_20261103/owner.lock`, then runs independent
replanning diagnostics and four frozen-target depth4 value-learning rounds.
No new early terminal teachers; only <=6 remaining-claim terminal labels.
Logs: `deployment_comparison.log`, `bootstrap_followup.log` under that root.
Reports: `2026-11-03_18-00-17_pbs18_search_deployment_comparison.md` and
`2026-11-03_18-10-00_pbs18_bootstrapped_value_learning.md` in the showdown
experiment folder. 5v5 remains running separately; no 30-claim run launched.
Do not resume the old iterative PBS or 2v5 queues over these jobs.

**3 November17:33 UTC: user-requested5v5 restart verified.**
VM55757575 had become running again; directSSH`175.155.64.241:19239` works
with`arena_key`. No trainer was active. Resumed existing5v5-only rotation and
18805 monitor using the saved recovery helper. Fresh training record27096 at
17:33:24UTC verifies progress; actual checkpoint resumes slightly before the
pre-outage log's27150. Same8M intended edges/update,batch8192, next O4/eval28k,
then the existing2k cadence. About25GiB free; no cleanup or recipe changes.
Local18805 returnedHTTP200. PBS GPU remains idle after its completed audit.

**3 November17:24 UTC: PBS convergence audit finished; GPU idle, preserved.**
58333403 proxy`ssh3.vast.ai:29368` remains accessible. Original iterative
extension stays paused; all new audit jobs are finished. Do not restart the
old shallow recipe by default. Best learned-value block policy: depth6,
1024 CFR+ updates, exact gap0.0161431%, independently CPU-verified.23 tests pass.
Compact14.42MiB archive downloaded and SHA256/member-verified locally at
`artifacts/pbs18_convergence_20261103/pbs18_convergence_compact.tar.gz`.
Report and figures: `docs/experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md`.
Remote artifact root remains`/root/liars_poker/artifacts/pbs18_20261103`.
No deletion or VM shutdown.5v5 still unavailable after credit-stop capacity loss.

**3 November17:08 UTC: PBS audit has a reproducible low-gap policy.**
58333403 remains accessible via `ssh3.vast.ai:29368` with `arena_key`.
Depth-six block-average policy:0.0655858% full-BR gap, independently verified
CPU FP64; rebuilt policy has no invalid normalization rows. The original
round03 extension remains paused. Four targeted refinements improved depth-four
gap2.2059→1.3183%; matched-depth refinements stopped after two completed rounds
at1.3118%, preserving the incumbent. Stop decision is recorded in
`artifacts/pbs18_20261103/targeted_depth4/stop_decision.json`.
Remaining serialized queue under`owner.lock`: `pbs18_final_verify` (32 hidden
seeds), `pbs18_cfr_avg` (experimental average-belief solver), then
`pbs18_oracle_small` (small oracle and1024-update depth-six check).
The earlier expensive early oracle was deliberately stopped; do not resume it.
Report: `docs/experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md`.
5v5 VM55757575 is still unavailable; bounded recovery retries ended16:21 UTC.
No deletions, rentals, or production showdown changes during this audit.

**3 November16:29 UTC: PBS convergence audit active on58333403.**
Original iterative extension paused at round03 using STOP_OVERNIGHT. The stronger
256-update search comparison finished at22.5554% exact gap. New isolated audit
artifacts remain under`artifacts/pbs18_20261103/`; no production showdown jobs
were changed. Serial GPU jobs share`owner.lock`: targeted search-data refinements
(round04 collecting at check), then low-gap controls, cached early oracle/tests,
then matched depth4 training. Sessions`pbs18_targeted_v2`, `pbs18_lowgap`,
`pbs18_early_oracle`, `pbs18_depth4_training`; inspect processes before launching.
Carrying local solves to their boundary helps. Rich-model depth6/256-update
policy reached0.065586% exact gap, independently confirmed with CPU FP64 BR.
Seven tiny-reach rows needed normalization; repairing them changed the score by
less than0.000001pp. Correct stable normalization and regression tests added.
Reports:`docs/experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md`.
Do not confuse depth6 success with proof that shallow value learning has converged;
the queued checks isolate how much the learned leaves contribute.

**3 November15:14 UTC: PBS fused teacher launch.**
Verified15:17: separate two-round smoke complete; productionPID4684 advancing
labels03 at100%GPU. Matched128-root/256-update early batch56.37→4.82s (11.7×).
Paused original273 with completed caches preserved. New tmux
`pbs18_fused_20261103` runs`start_pbs18_fused_queue.sh`: isolated fused_smoke,
then existing iterative resume and overnight extension. Both normal launchers
now default`PBS_TERMINAL_BACKEND=fused`;`reference` remains available.
Original science config,0.02pp teacher threshold and deadline21:42:28 unchanged.
Twelve tests passed; actual early full/sparse requests meet unchanged exact gap.
Sparse off-support targets may differ due arithmetic/tie breaking; documented.
Measured warmed terminal speedups9–11×; identical whole-policy seed replay
39.20→30.49s. Evidence/report:
docs/experiments/showdown_rank6/2026-11-03_15-11-39_pbs18_gpu_solver_optimization.md.
Round02 pre-change exact16-seed gap19.4075%; validationRMSE0.13871.

**3 November14:20 UTC: PBS VM recovered;5v5 still awaiting host capacity.**
58333403 is running, proxyssh3:29368 reachable. Restarted PBS in tmux
`pbs18_credit_resume_20261103`, retaining completed labels/models/evaluations.
Before outage: round01 completed,16-seed exact gap19.3138% versus round00
30.9278%; P1/P2 wins45.3217%/35.3645%; validation weighted RMSE0.14573.
Interrupted during labels02 around08:11UTC. Preserved original overnight plan,
restored7.37h of unused window; extension deadline now21:42:28UTC, finishing
any in-flight round. Local records:`artifacts/credit_recovery_20261103/pbs_results.json`.
Fixed recovery helper to try proxy SSH when directSSH times out; helper remains
active for55757575. No new rentals/deletions; old2v5 stays paused.

**3 November ~13:47 UTC: credit-stop recovery requested; both hosts unavailable.**
User topped up and authorized restart of both retained GPUs55757575/58333403.
Both were exited/stopped. Vast start requests returned "Required resources are
currently unavailable, state change queued"; neither is verified running yet.
Bounded local recovery worker `scripts/wait_pbs55_credit_recovery.py` retries
every120s for2h, with state/logs under `artifacts/credit_recovery_20261103/`.
On accessibility it records overnight results and resumes only5v5 or PBS;
old2v5/forks remain paused. PBS restores unused scheduled time lost to the
credit outage, preserving its prior plan. Failures are reported, not bypassed.
No rental/deletion. Laptop must remain awake for this recovery worker.
Cached18805 evidence last updated ~07:59:40UTC:5v5 iteration27140 (training
record27142), latest evaluation26k: D1 gap6.8031% [6.7308,6.8754], versus
24k6.9995% and22k7.1644%;1,048,576 games/seat. PBS newer results unavailable
until its VM is accessible. Cache saved locally, not claimed as a live check.

**3 November07:34 UTC: PBS overnight follow-up queued; local review timer disabled.**
User stopped scheduler troubleshooting and authorized necessary work for the next8h.
The07:02 Codex resume failed with an active-writer conflict; no review ran.
STOP_REVIEW is set and watcher status confirms stopped_by_request.
New VM-side queue: `scripts/start_pbs18_overnight.sh`, tmux
`pbs18_overnight_20261103`, runner `scripts/queue_pbs18_overnight.py`.
Waits on existing PBS owner lock; requires completed round03, then compares
256 versus64 search updates on that frozen model with the same16 seeds.
Then continues the same data/refit/eval recipe from round04, with no new round
after15:33:57 UTC (finish any in-flight round), maximum round12. Base config and
active training code unchanged. Plan/status/log are `overnight_*` in the existing
iterative directory; createSTOP_OVERNIGHT there to stop at a boundary.
Preflight checked syntax, base config and checkpoint presence; the future handoff
has not executed yet. At check: PBS99% GPU,111GiB free;5v5 100%,26GiB free.

**3 November07:00 UTC: PBS continuation watcher repaired and restarted.**
The06:53 timer fired, but the PowerShell launcher failed before Codex started.
Direct Node invocation now passes an actual model-response probe. The user
then authorized continuations rather than read-only reviews; the replacement
launch was approved with `--approve-for-me` (normal automatic approval).
`scripts/watch_pbs18_reviews.py` resumes this thread from07:02:38 UTC,
every30m, bounded to15:00 UTC or completed-run review. It may diagnose/fix
the approved PBS experiment, preserving data; no rentals, VM shutdowns,
deletions, laptop training, changes to5v5 or extra refinement rounds.
Local state:`artifacts/pbs18_20261103/reviews/watcher.json`; createSTOP_REVIEW
in that folder to cancel. Laptop must remain awake/online. Training unchanged.

**3 November ~05:54 UTC: larger iterative PBS18 run active on58333403.**
Session`pbs18_iterative_20261103`, launcher`scripts/start_pbs18_iterative.sh`,
output`artifacts/pbs18_20261103/iterative`. Nine correctness tests and the full
two-round smoke path passed before the real run started. Schedule:16,896 initial
labels,2112 fixed validation labels, three16,896-label search-data additions;
256-wide value model;12k initial/8k refit steps;64-update repeated depth2 search,
exact terminal tail when at most4 raises remain;16 private seeds per full-BR eval.
Label batches swept through128 at earliest claim and4096 midgame; full-terminal
teacher gap threshold0.02pp. Only labels/values retained, not teacher strategies.
Every group and every evaluation seed checkpoints; config must match on resume.
Old2v5 remains paused;5v5 on55757575 untouched. No cleanup or new rentals.
Report:docs/experiments/showdown_rank6/2026-11-03_05-50-19_pbs18_iterative_value_training.md.

**3 November ~05:21 UTC: PBS18 hidden-seed correction on58333403.**
Initial PBS18 run finished. Session`pbs18_hidden_20261103` now evaluates
independent private mixtures of up to8 complete search seeds for each model,
32 local updates, reusing trained networks and seed731. Reach-weighted own-action
realization mixtures give exact full BR for each finite hidden-seed policy.
Do not average seedwise BR scores or naively average behavioral action rows.
Two mixture correctness tests passed locally and remotely. Output
`artifacts/pbs18_20261103/hidden32`; runner`scripts/start_pbs18_hidden.sh`.
Research GPU was idle before launch; 2v5 remains paused and5v5 untouched.

**3 November ~05:04 UTC: PBS18 experiment running on retained meta GPU58333403.**
User authorized the ordinary18-claim PBS value/search test, including exploitability.
Session`pbs18_20261103`, runner`scripts/start_pbs18.sh`, output
`artifacts/pbs18_20261103/main`. Existing2v5 pause markers remain in place;
55757575/5v5 is untouched. Packed alternating CFR+ full reference reached
0.046869% exact gap at256 updates. Dataset:3628 training/908 validation PBSs;
all accepted reference labels pass0.1pp conditional full-BR gap threshold.
Two-head and centred-residual models get4000 fitting steps, then repeated depth2
search at32/128 updates and exact full-BR evaluations. Whole-game search numbers
condition on a fixed/revealed iteration seed: do NOT call them exploitability of
the hidden-randomness policy. The finite experiment exits after both models;
no auto-resume of meta, no new continuation columns, no self-play learning loop yet.
Four CPU correctness tests and full/neural CUDA-graph comparisons passed.
Report: docs/experiments/showdown_rank6/2026-11-03_05-03-00_pbs18_value_and_search.md.

**3 November ~04:35 UTC: forks VM retired after verified laptop backups.**
User authorized backup of both paused machines and release of the more expensive
one. Live rates: forks58474559=$0.644444/h, meta58333403=$0.601111/h.
Both compact archives are local under `artifacts/showdown_compact_backup_20261103/`:
forks976,373,936 bytes; meta549,502,172 bytes (1.421GiB combined).
Full archive SHA-256 and all688/596 member hashes verified locally; all seven
retained policies loaded from independently extracted archive copies on the VMs.
Destroyed ONLY58474559; subsequent live listing confirms it is absent.
58333403 remains rented and paused for PBS/value work;55757575 remains running5v5.
18806 is retired. Do not try to restart its old instance or training queue.
Receipts and remaining-instance listing are beside the laptop archives. Backup
details: docs/experiments/showdown_rank6/2026-11-03_04-21-09_compact_backup_and_gpu_plan.md.

**3 November ~04:20 UTC: meta and forks paused at user request.**
58333403 /18807 checkpointed P2 round8 at1018/2000; queue paused with
`PAUSE`, `PAUSE_ROTATION`, `PAUSE_MORE_META`, `PAUSE_LONG_SOLVE` in its meta root.
58474559 /18806 checkpointed the extra-fitting fork and paused under root `PAUSE`.
Both GPUs idle after checkpointing. Do not auto-restart these experiments.
55757575 /18805 remains on the original continuous5v5 queue, next publication24k.
No deletion, instance stop, or bulk download. Read-only inventory and compression
dry runs propose1.421GiB total laptop backup: control40k plus5v4@37k and records,
selected meta baseline/round7/long-solve policies and records. Exclude non-control
fork policies/checkpoints. Retain meta VM for possible PBS work; retirement awaits
verified backup and authorization. See
docs/experiments/showdown_rank6/2026-11-03_04-21-09_compact_backup_and_gpu_plan.md.

**3 November: bounded late-claim restriction screen completed; 5v5 resumed.**
VM55757575 checkpointed safely under its queue lock. Tested 2v2@4250,
3v5@31000 and5v5@20000 with65,536 games/seat per projection, fresh unrestricted
tensor D1 and paired streams. Nearest8 after four decisions worsened3v5/5v5
gaps by1.969/3.423pp; no policy promoted. All outputs in
`artifacts/showdown_claim_restriction_20261103`; compact results and report local.
Automatic session`showdown_after_claim_screen` resumed original5v5 recipe;
training verified at20849,8M edges/batch8192. Other GPUs untouched, no deletions.

**3 November: approved5v5 compression completed and queue relaunched.**
All38 published5v5 snapshots converted losslessly, exact tensor equality and
evaluation identity checked; first/latest also passed normal policy loading.
Recovered13.91GiB, free14.31→28.22GiB. Every snapshot, checkpoint and score kept.
Future prefix exports use verified compressed components automatically; do not
copy just hybrid_prefix.pt without its prefix_components directory.
55757575 queue resumed in`showdown_55_after_compression`,8M edges/batch8192,
publication_interval2000 (pending19500 first). No other runs compressed.
Evidence:5v5-hybrid/lossless_compression_20261103.json and compression_55.log.

**3 November ~01:30 UTC: reported failure checked.** 18806 fork precision
backfill healthy (job5/7 at inspection);18807 meta active. All three dashboards
passed browser probes. 5v5/18805 stopped at disk guard around update19263,
with roughly14GiB free. Its deployed publication loop lacked `requested_interval`
support despite the2000 request file, so it kept500-update publications.
Deployed the corrected publication loop and schedule helper; requested permission
for lossless policy-table compression before resuming. No artifacts removed.
Pending19500 publication can finish before switching to2000 cadence.

**3 November: fork precision backfill on58474559 /18806.**
User requested tighter CIs. `showdown_fork_precision` checkpoints the active
4v5 fork, then rescans38k/39k publications for all three branches plus original
4v5 at37k, extending existing shards to4194304 games/seat. Latest39k branches
are first. `fork_precision_status.json` exposes progress. The worker owns the
normal queue lock and automatically restarts hourly rotation in tmux
`showdown_45_after_precision` afterward. All three forks now have
`evaluation_games.json` requesting4194304 for future publications. Other GPUs
unaffected. Scores/CIs update on the existing dashboard as shards finish.

**2 November evening: CFR audit and three 4v5 recipe branches.**
VM58474559 /18806 now rotates `4v5-control`, `4v5-lower-lr`,
`4v5-more-regret` hourly. All start at37408 with full saved training state;
LR/fit steps are .001/24, .0003/24, .001/48. 5v4 and original4v5 are parked.
Do not use old recovery helpers that assert the old two-game active list.
VM55757575 /18805 has requested 2000-update O4/eval cadence after its pending
14500 publication. VM58333403 /18807 resumed normal two-seat meta rounds5–8
after correctness-checked selected continuation lookup, parallel loading and
packed export optimization. Selected parent batch1048576/gather workers32;
1.604→1.124s/update short benchmark; real export5.244s, exactly matching tables.
No new instance or artifact cleanup. See
docs/experiments/showdown_rank6/2026-11-02_18-30-00_cfr_speed_and_4v5_recipe_forks.md.

**2 November afternoon: user-requested three-VM recovery.**55757575 and58333403
were provider-stopped;58474559 was running but had no training processes.
Restarted the first two existing instances and restored all original queues.
18806 is actively training4v5 beyond36,200;5v4/4v5 hourly rotation retained.
18807 resumes normal rounds5–8 via`queue_showdown_more_meta.py`;8k comparisons
are complete, round5 both seats complete, interrupted P2round6 checkpoint1043
(last live update1088) restored after its large column reload; verified fresh
CFR progress at1057/2000,1.57s/update. Host memory events show no OOMs.
18805 had a reproducible first-backward`CUBLAS_STATUS_ALLOC_FAILED` at13k.
Tiny constant FP32/BF16 forward/backward startup warm-up before checkpoint load
fixed observed resume; verified training past13,035 at unchanged8M/batch8192.
Only this trainer script deployed to55757575; pre-edit local/remote hashes matched.
No artifacts deleted or new instances rented. Free disk roughly26/114/85GiB
on55/meta/45 respectively, except transient checkpoint restore uses~12GiB on55.
All localhost18805/18806/18807 caches were fresh/error-free. Saved results:
docs/data/showdown_recovery_20261102.json; progress tracker and8k report updated.

**2 November: dashboard18807 completion headline corrected.** Main rounds1–4
were complete, but the top card incorrectly said all scheduled work complete
while the8k follow-up was running and rounds5–8 were queued. Headline now shows
active follow-up updates/evaluation progress and queued normal rounds, including
blocked/error states. HTML-only deployment; no training restart or changes.

**2 November: normal meta continuation schedule rechecked at user request.**
VM58333403 / dashboard18807: rounds1–4 and their own-D1 continuation diagnostics
are complete. The previously scheduled8k comparison is active (P1round4 at
4347/8000 on inspection, then P2 and evaluations). Existing live
`showdown_more_meta` automatically follows with normal rounds5–8 for BOTH seats:
2000CFR+updates,32768deals/update,1048576-game evaluations, growing frozen-D1
menu and optimized-start diagnostics. This follows the original2k line; the8k
comparison does not replace its seed policies. No duplicate worker launched,
no active configuration changed. Free disk~116GiB; host limit120.7GiB; scheduled
88GiB column cap accommodates round8's~78.8GiB. Queue remains visible on18807.

**2 November: one-intervention rollout CFR+ pilot completed; production resumed.**
Continuation VM58333403 was paused for the isolated P1-third-decision pilot.
Five checks passed locally/VM; exact-call rollouts and 100-update local CFR+.
Fresh-D1 paired 64-game evaluation: 25% mixture +0.231pp [-3.482,+3.945],
full replacement -15.750pp [-22.767,-8.732] versus its matched source baseline.
No policy promoted. Cheap 2/8-replica and 100/500-update local audit completed.
All three prior production/follow-up queues restored; rotation reports running.
Results: `artifacts/showdown_2v5_meta_20261031/rollout_resolver_20261102`.
Report: docs/experiments/showdown_rank6/2026-11-02_03-25-54_one_intervention_rollout_resolver.md.
Compact data: docs/data/showdown_rollout_resolver_20261102.json.

**2 November ~03:05 UTC: belief-search pilot finished; production resumed.**
Two bounded five-minute search/value-training attempts both regressed severely
against fresh D1. Corrected zero-sum-boundary policy: P1 8.48%, P2 44.12%
(64 games each; broad CIs). Seven targeted tests passed. No policy promoted.
Compact results/figure/report saved locally. Main continuation58333403 and prior
long-solve/later-meta follow-ups resumed; pilot pause markers removed.
Report: docs/experiments/showdown_rank6/2026-11-02_02-47-38_belief_search_value_pilot.md.

**2 November ~02:47 UTC: short belief-search/value pilot.**
Safely paused continuation VM58333403 while building `d1_p1_04`; production
checkpoint/progress retained, other GPUs unchanged. `PAUSE_ROTATION`,
`PAUSE_LONG_SOLVE`, `PAUSE_MORE_META` set for the isolated test.
Tmux `showdown_belief_pilot`; output under
`artifacts/showdown_2v5_meta_20261031/belief_search_20261102`.
Two-action batched CFR+ at every decision, range-conditioned value network;
bootstrap from saved baseline, then 300s search/value training and bounded
fresh-D1 evaluation. Unsafe average-policy belief handoff, not ReBeL safety.
Three initial tests passed locally/VM, fourth independent backup test local.
Restore all three prior queues after pilot, removing only its pause markers.
Report: docs/experiments/showdown_rank6/2026-11-02_02-47-38_belief_search_value_pilot.md.

The earlier full-menu tests completed and production had been resumed before
this new pilot; their older running/paused status below is historical.

**2 November ~01:55 UTC: stronger fixed-menu inner solver diagnostic.**
Continuation VM58333403 production queue is safely paused with PAUSE_ROTATION.
Other GPUs untouched. `showdown_inner_backward` completed30 fictitious-play
rounds using all six P1-round4 columns: negative result, P1 own-D1 wins13.28%.
`showdown_exact_inner` now runs50 deterministic full-tree CFR+ updates on those
same existing tables, followed by1M own-D1 and private-menu fresh replays.
Output`artifacts/showdown_2v5_meta_20261031/inner_backward_20261102`.
No production algorithm or continuation column changed. Both-seat/menu-owner
backward recursion, realization averaging, CFR evaluation and replay tests pass.
Full-menu backward response4.25s at publicbatch2048 (256/512/2048 sweep).
Resume prior main/waiting queues using`scripts/resume_showdown_after_backward.py`
after diagnostics release locks; this has not yet been done for this test.
Report: docs/experiments/showdown_rank6/2026-11-02_01-45-00_full_menu_backward_inner_solver.md.

**2 November 01:25 UTC: fixed-target backward attacker diagnostic completed.**
Paused continuation58333403 safely, reused`columns/d1_p1_03`, solved exact early
P2 response against frozen P1candidate3 and the estimated leaf table. Fresh paired
1,048,576games each: P1wins directD1 33.5613%, oldCFRattacker33.7848%, backward
attacker32.7011%. Backward gain versusD1 0.8602pp[0.8176,0.9029]. Backward pass
4.82s; solve+export11.46s after loading; fresh comparison24.42s including reload.
Outputs`artifacts/showdown_2v5_meta_20261031/fixed_target_backward_20261102/p1_03`;
playable early policy`policy/`, suffix must be original frozenD1(target), as
recorded in summary. Independent small-game recursion and replay-equivalence
tests passed. Existing meta-only queue and waiting follow-ups resumed afterwards;
production CFR diagnostics/menus unchanged. Report:
docs/experiments/showdown_rank6/2026-11-02_01-25-10_fixed_target_backward_attacker.md.

**2 November 00:36 UTC: continuation VM58333403 storage migration complete.**
User approved retention/compression/sharing, aiming for100GiB free. Recovered
~103.9GiB: free15.35->119.27GiB. Final meta policies, optimized attackers,
continuation columns, scores/logs and latest per-seat resumable states retained.
Old neural publications thinned to first/latest2/best3/milestones2 plus unscored
and pinned policies. Verified stale migration fragments removed. Published
prefix tables now use lossless content-addressed Zstd components, hard-linked
where identical. Each policy folder is self-contained: copy its entire
`prefix_components/` along with manifest/network files. Use updated `load_policy`
or `prefix_storage.load_prefix`; raw torch.load of hybrid_prefix.pt is a manifest.
Playback/tensor equality verified;8 targeted tests passed on VM. Main meta-only
queue resumed p1_04;8k extension then rounds5–8 remain queued. Retention runs
between solves;4k/8k comparison policies pinned. No other GPUs changed.
Report: docs/experiments/showdown_rank6/2026-11-02_00-34-39_continuation_storage_retention.md.
Dashboard18807 shows live free space. Checkpoint restore still needs temporary
disk room; conservative guards remain enabled.

**1 November ~17:16 UTC: user authorized meta rounds5--8, BOTH seats.**
New tmux`showdown_more_meta` waits for`long_solve_queue.json` stage complete.
Only then it changes main`max_meta`4->8, column RAM cap48->88GiB (verified
cgroup120.7GiB;32GiB reserve), snapshot cadence500->2000 for new solves.
Updates remain2k,32,768deals,1M-game evaluations; full responder menu preserved.
This continues the original2k meta line; existing8k branch is a separate comparison.
No active worker configuration changed during scheduling. State/log
`more_meta_queue.json`/`.log`; pause with`PAUSE_MORE_META` while waiting, or
global`PAUSE_ROTATION` for active work. Disk guards and approved intermediate
compression remain;16GiB free at check may limit additional rounds.18807 shows it.
5v5 on55757575 passed smoke/tuning and is training (batch512; update46 verified).
Local18807 cache now uses working proxyssh3.vast.ai:29368; direct41237 refused
connections during this check. The worker remained healthy throughout.

**1 November ~17:08 UTC: VM55757575 now dedicated to fresh5v5.** User requested
parking5v3/3v5; both retain checkpoints and PAUSE markers. Clean queue pause and
owner-lock release verified before switching `active_allocations.json` to only
`5v5-hybrid`. Same root`showdown_rank6_hybrid34_20261029`, session
`showdown_hybrid34`, dashboard18805 (old games retained as views). Launch helper
`scripts/start_showdown_fresh55.py`; new config`showdown_rank6_5v5-hybrid.json`.
Four-decision hybrid,1M/2M/4M/8M at0/500/1500/4000; O4/eval every500,
1,048,576games/seat; automatic cold and warm efficiency sweeps. GPU smoke passed.
No gap-stop rule for5v5.43GiB free before launch; no artifacts deleted.
Other VMs unchanged. Meta58333403 healthy via proxyssh3:29368 after directSSH
failed; P1 round4 at1520/2000. Existing8k extension waits for all final diagnostics.
No meta round5 queued. See5v5 experiment MD dated2026-11-01_17-08-00.

**1 November ~15:45 UTC: all three VMs available; dashboards restored.**
55757575 became running after the local retry helper's two-hour timeout, but no
training processes were present. Resumed its existing5v3/3v5 hourly queue and
18805 monitor;45GiB free.4v3 remains excluded by`stopped_at_gap_goal.json` (its
name is still in active_allocations.json). Recovery helper now checks the
effective allocation list using that marker, matching the production queue.
18805/18806/18807 local caches restarted and verified fresh, with no transport
errors.58474559 is training4v5 (8M edges,107GiB free);latest published gaps:
5v4@22k4.887%,4v5@20k5.237%.58333403 is building`d1_p1_03` (~20% at check),
21GiB free;8k follow-up remains queued. Latest recovered35 publications:
5v3@29.5k1.496%,3v5@30.5k1.670%. No new experiments or deletions.

**1 November ~13:53 UTC: longer-solve follow-up queued on VM58333403.**
Tmux`showdown_long_solve` waits for the existing four meta rounds AND final
own-D1-column/optimized-start diagnostics to finish. Then it extends each
seat's final2k checkpoint to8k total updates with unchanged columns, menu,
32,768deals/update and suffix; exports4k/8k. Evaluates2k/4k/8k versus fresh D1
and all saved optimized early + frozen historical D1 attackers at1,048,576games.
No new continuation columns. Separate output`showdown_2v5_meta_20261031/long_solve`;
state/log`long_solve_queue.json`/`.log`. GPU locks prevent overlap;4v4 stays parked.
Approved intermediate archiving runs after main completion to retain disk room.
18807 includes a separate follow-up section; local cache refreshed. Four targeted
tests passed; queued state and continuing original worker verified remotely.
See`docs/experiments/showdown_rank6/2026-11-01_13-55-00_2v5_long_solve_followup.md`.

**1 November ~12:46 UTC: recovery after credit stop.** VM58474559 is running
the existing 5v4/4v5 hourly queue (8M edges, O4/evaluation every1,000);18806 is
fresh. VM58333403 resumed meta-only P1 candidate3 from its saved checkpoint;
18807 is fresh and4v4 remains parked. User explicitly approved lossless
archiving of completed intermediate exports.21 folders became verified
`.tar.zst` archives (per-file SHA256 comparison before replacing originals),
recovering about14GiB and leaving28.2GiB free. All final exports, checkpoints,
active-solve exports, values and scores remain in place. Manifest:
`artifacts/showdown_2v5_meta_20261031/intermediate_compression_20261101.json`.
Restore an intermediate: `zstd -dc policy_00500.tar.zst | tar -x -C SOLVE_DIR`.

VM55757575 restart is blocked by host resource availability. Local bounded
helper`scripts/retry_showdown_35_resume.py` retries the same instance every5min
for up to2h, then resumes its existing5v3/3v5 queue if available. State/logs:
`artifacts/overnight_credit_review_20261101/restart_35.*`. No replacement rental.
Do not launch a second recovery worker without checking this helper's state.
The05:35 local caches were stale: live disks showed overnight5v4/4v5 publications
at19k and2v5 reaching P1 candidate3 before a disk guard. See corrected review:
`docs/experiments/showdown_rank6/2026-11-01_12-15-00_credit_interruption_review.md`.

**1 November ~05:30 UTC: 2v5 optimized and resumed.** Direct endpoint
`179.255.115.6:41237` works; proxyssh3:29368 has intermittent resets.18807's
local cache now uses directSSH. Config now has`gather_workers=16`,
`column_layout=columns`,`gpu_single_column=true`,`compressed_checkpoints=true`,
`eval_games=1048576`. Historical evaluations backfilled; baseline direct scores
already1M. Candidate update2.678→0.923s. Deterministic real-state equality passed.
Single-column matched diagnostic1.099→0.663s/update with GPU values.
Rolling checkpoint now`solves/p1_02/checkpoint.pt.zst`; full tensor/RNG roundtrip
verified before legacy.pt removal.4.86GiB→0.39GiB. Compression writes a verified
temporary frame atomically; restore uses a temporary disk file, bounded Python
memory. Eight local tests passed. Meta-only coordinator resumed;4v4 stays parked.
See`docs/experiments/showdown_rank6/2026-11-01_05-00-00_2v5_cfr_optimization_and_precision.md`.

User also approved thinning5v3/3v5 snapshots: retained first,2,500-update grid,
latest two (including best scores), all resumable checkpoints/logs/evals.
Deleted exactly39+43 intermediate snapshot directories (~46.8GiB); manifest
`artifacts/showdown_rank6_hybrid34_20261029/snapshot_cleanup_20261101.json`.
55757575 now has~59GiB free and the60-minute5v3/3v5 queue resumed, GPU active.
58474559 unchanged,~114GiB free. No automatic future pruning authorized.

**1 November ~05:00 UTC:** three-GPU review found two storage stops. On
58333403, P1 meta candidate2 reached1,500/2,000 but filled disk during an atomic
checkpoint replacement. User approved deleting exactly the seven completed
solves' `checkpoint.pt` files and `solves/p1_02/checkpoint.tmp`; the recovery
manifest is `artifacts/showdown_2v5_meta_20261031/disk_recovery_20261101.json`.
All playable policies/columns/scores and unfinished P1 checkpoint remain.
About20.8GiB recovered. `showdown_meta_storage.py` now budgets the complete
temporary checkpoint plus pending policy export and8GiB headroom before saves;
three storage/monitor tests passed. Meta-only worker restarted;4v4 stays parked.

55757575 stopped at its disk guard (~14GiB free); no cleanup authorized there.
Restarted its read-only18805 monitor. Restarted the hung local18807 cache;
both dashboards now serve fresh data.58474559 remains training5v4/4v5 with
~103GiB free and1,000-update publications. Latest observed gaps:5v3 1.538%,
3v5 1.774%,5v4 5.655%,4v5 5.903%. Detailed review:
`docs/experiments/showdown_rank6/2026-11-01_04-45-00_three_gpu_review.md`.

**31 October evening: VM58333403 is now META ONLY at user request.**
4v4 was cleanly checkpointed and remains parked with its queue `PAUSE` present.
`showdown_meta_rotation` runs with `--meta-only --minutes 1440`: no automatic
4v4 fallback on completion or error. The24h value is an uninterrupted worker
window, not a training stop; the existing per-stage checkpoints and resource
guards remain. Pause using meta `PAUSE_ROTATION` as before.
Meta work resumed P1's baseline D1 column, reaching268,288/864,501 histories
at verification. P2 candidate1 completed2,000updates and65,536-game direct-D1
evaluation:65.6276% [65.4443%,65.8108%] target wins. Its optimized-start score
is still pending. Baseline P2 optimized-start score:63.1077% [62.8477%,63.3677%].

Dashboard18807 now uses `scripts/showdown_meta_monitor_v2.py` and
`visuals/showdown_meta_dashboard.html`. It reconstructs completed steps from
saved manifests/results, shows cumulative active times across resumes, and
separates direct-D1 and optimized-start scores/graphs. Read-only monitor and
local18807cache restarted; live renderer validated.18804 remains the parked
4v4 monitor. This supersedes the two-hour rotation notes below.

**31 October: 2v5 four-claim meta refinement, both seats.** VM58333403 now
uses `showdown_meta_rotation` to alternate **120-minute meta / 120-minute
4v4** visits. `showdown_r6_rotation` is no longer the top-level owner;
the new coordinator invokes its publication queue for one visit at a time.
Neural root remains `artifacts/showdown_rank6_rotation_20261028`; meta root
is `artifacts/showdown_2v5_meta_20261031`. Both use the neural owner lock
to prevent GPU overlap. Pause the combined queue with meta `PAUSE_ROTATION`.
Do not launch an independent neural scheduler alongside it.

The frozen 25k baseline is unchanged. Both loops use four-claim leaves,
shared self-play values, seat-correct exact CALL columns, and separate full
receding-D1 columns. Eight rollouts/entry; 2,000 CFR+ updates,32,768 deals/update,
500-update snapshots;1,000-update optimized-start diagnostics;65,536-game
scores. Initial budget four rounds/seat,48GiB column RAM cap. GPU sweeps
selected1,024 histories,8M trajectories,4,096/8,192 oracle public/child rows.
Expanded sweep projections:54min P1 D1 column,33min P2 D1 column; not full-run
measurements. The initial launch exposed missing `zstandard`; installed and
compression roundtrip checked, then restarted cleanly with two-hour visits.
No old artifacts deleted.

Meta dashboard `showdown_meta_monitor` / **18807**, local cached delivery via
`scripts/serve_showdown_dashboard_local.py --port 18807`. Existing18804 remains
4v4's dashboard. See `docs/experiments/showdown_rank6/2026-10-31_13-00-00_2v5_four_claim_meta.md`.
Older notes below describe the preceding parked/implementation stage.

**31 October midday:** user requested5v4/4v5 O4+evaluation every1,000updates.
Both runs on58474559 now have `publication_interval.json`; publisher applies
the change after completing the already-pending boundary (5v4:6,500), then
uses round1,000 boundaries. Queue cleanly checkpointed and resumed. New module
`scripts/showdown_publication_schedule.py`; five cadence tests passed.
The old500-update boundary can remain visible until that pending publication
finishes. No edge budget or sample count change.

2v5 neural training is parked for authorized continuation-menu refinement.
Latest fully evaluated25,000 policy copied and streaming-SHA256 verified at
`artifacts/showdown_2v5_meta_20261031/baseline` on58333403; `frozen.json`
pins hashes and source, `baseline_evaluation.json` retains its1M-game/seat score.
The resumable neural checkpoint and historical snapshots remain.18804 now
runs4v4 alone with its existing recipe. **No meta iteration or full continuation
build is running yet:** asymmetric M/R adaptation and three-versus-four-claim
cutoff are under discussion.5v3/3v5 continue unchanged.

**31 October: existing goals enabled; new 5v4/4v5 worker.** Completed1M-game/seat
D1 gap<=0.5% stopping rules are now installed for4v4/2v5 on58333403 and
5v3/3v5 on55757575. No training pause was required. The user explicitly
excluded the new5v4/4v5 queue from this rule.

New instance **58474559**, label`showdown-r6-hybrid45`, RTX5090/EPYC7K62,
24 allocated CPU threads/~64GB RAM/150GB disk, **$0.644444/hour**.
DirectSSH`38.65.92.36:28800`; proxy`ssh2.vast.ai:38798`; explicit arena key.
Use `-o UserKnownHostsFile=artifacts/showdown_hybrid45_setup/known_hosts`
locally for its pinned host key (default known_hosts was not writable).
It loaded within a few minutes; the cheaper offer was unavailable and created
no instance. **Production queue is running.** Source checksum verified;
matched4v4 benchmark1.080M edges/s versus1.152M on58333403 (6.3% slower).
Both new-game GPU smokes passed.5v4 cold sweep selected batch512;
4v5 performs its own traversal sweep before its first visit. Evaluator batch8192
for both, inference rows65536. Dashboard18806 serves both views successfully.
Queue root`artifacts/showdown_rank6_hybrid45_20261031`; sessions
`showdown_hybrid45` /`showdown_hybrid45_monitor`; dashboard18806.
Recipe: four public decisions tabular, fresh neural suffix;60-minute rotation;
1M/2M/4M/8M edges at updates0/500/1500/4000; O4/eval every500.
See`docs/experiments/showdown_rank6/2026-10-31_01-00-00_5v4_4v5_hybrid_rotation.md`.

**31 October: 4v3 parked at user request.** Completed34,000 O4 publication:
direct-D1 gap0.487595% [0.394556%,0.580634%]. The existing completed-goal
mechanism wrote `4v3-hybrid/stopped_at_gap_goal.json`, and per-run `PAUSE`
requested a clean checkpoint. The scheduler automatically excludes this game;
effective18805 queue is now **5v3-hybrid /3v5-hybrid**, hourly visits.
18804 remains **4v4-hybrid /2v5-hybrid**. No artifacts deleted and no new
games added. `scripts/park_showdown_completed_goal.py` applies this operation
only to an explicitly named existing run whose completed evaluation meets
the threshold. Overnight scheduling beyond these existing queues is under discussion.

**30 October, fresh 4v4:** VM58333403 /18804 now alternates
**4v4-hybrid -> 2v5-hybrid**, 60-minute visits. 5v2 is parked with checkpoint
17,268 and completed O4 publication17,000 (D1 gap0.370351%, 95% CI
0.282263–0.458438%). All its artifacts remain. The fresh 4v4 run trains both
seats from scratch with four tabular public decisions and neural suffix;
1M->2M at500->4M at1500, O4 and1,048,576-game/seat evaluation every500.
2v5 retains8M. Existing GPU smoke checks, batch sweeps and warm retuning apply.
The 18804 remote monitor and local cache were restarted to include4v4;
18805 and its training queue were untouched. See
`docs/experiments/showdown_rank6/2026-10-30_23-15-10_fresh_4v4_hybrid.md`.

**Dashboard payload fix,30October:** inspection found6,200 training-chart points
for4v3 alone, plus redundant metadata in evaluation rows. `compact_view` in
`scripts/monitor_showdown_rotation.py` now caps the diagnostic training curve at
256points, retaining endpoints and per-seat extrema in each bucket. All
evaluation points, exact score values, CIs and axis coordinates are preserved;
policy paths/specification duplicates are omitted from the display payload.
Nine monitor tests passed. Both read-only monitors were restarted; training was
not interrupted. Compressed all-game payloads fell from about457KB to84KB
(18804) and315KB to43KB (18805). Full logs remain untouched. Local cache servers
described below serve complete data in approximately18–28ms and refresh remotely
in the background. This supersedes the earlier note that no monitor was restarted.

**30 October: localhost dashboard delivery repaired.** Both remote monitors and
training queues were healthy; local SSH tunnels had exited. Restarted forwards
then repeatedly stalled while transferring the growing compressed `/views`
bundles (about315KB /456KB), exceeding the browser's10-second timeout. SSH
command-channel retrieval succeeded in approximately18–20seconds instead.
Local18804 and18805 now run `scripts/serve_showdown_dashboard_local.py --port PORT`
as hidden Python processes. These lightweight standard-library HTTP servers
refresh compressed data through SSH in the background and serve cached views
immediately. Existing server snapshot timestamps remain visible; a connection
failure retains the last snapshot. No training or remote monitor was restarted.
Logs and `cache_PORT/status.json` are under
`artifacts/showdown_dashboard_tunnels`; `/local-status` reports the last successful
refresh and any error. Do not launch an old forwarding script onto the same
occupied local port. SSH still uses the explicit arena key and documented hosts.

**30 October: laptop backup VERIFIED; all active hybrids now target8M.**
`artifacts/showdown_parked_backup_20261030/showdown_parked.tar.zst` is complete:
5,159,795,113bytes (4.81GiB), SHA256 verified, not extracted. Receipt is the
adjacent `.verified.json`; download took about19.3minutes and left19.2GiB free
at completion. It contains the agreed four parked games and supporting records.

The stopping rules fired successfully:2v4 parked at14,500 with0.493497% D1 gap;
3v3 parked at13,500 with0.468572%. Current effective18804 queue is therefore
**2v5-hybrid /5v2-hybrid**.18805 remains **4v3-hybrid /5v3-hybrid /3v5-hybrid**.
All five active games now have per-run8M intended-edge overrides, applied live
by `scripts/promote_showdown_active_budget.py` without pausing training. Games
not currently taking their visit adopt the override on their next visit. Hourly
rotation,500-update O4/evaluation cadence and1,048,576 games/seat are unchanged.
Normal publication-triggered traversal/inference retuning detects the increase
from4M to8M. Audit `active_budget_1793367452.json` on58333403 and
`active_budget_1793366917.json` on55757575, under their respective queue roots.
This supersedes the earlier4M ramp ceilings and pending-download status below.

**30 October: queue expansion and parked-game laptop backup.** Both GPUs are
running again. Replacement58333403 /18804 retains its hourly
2v4-hybrid /3v3-hybrid /2v5-hybrid /5v2-hybrid rotation. Only2v4 and3v3 now
have `stop_when_gap.json` rules: park permanently on the first completed
1,048,576-game/seat D1 publication with gap <=0.005. The publisher writes
`stopped_at_gap_goal.json`; the scheduler filters marked games from subsequent
visits, and the dashboard labels them parked. Partial evaluations cannot stop
training. Twenty-one tests passed locally and on each VM. Live2v4 reached12740
after resume. Existing remaining visit time was preserved.

VM55757575 /18805 now rotates **4v3-hybrid ->5v3-hybrid ->3v5-hybrid**,60minutes
each.3v4 is parked after its22,500 O4 evaluation: gap0.499224%
[0.413833%,0.584615%]. Its current resumable checkpoint is retained as well.
4v3 keeps8M edges/update; fresh5v3/3v5 use four tabular public moves, neural
suffix,1M->2M at500->4M at1500, O4/eval every500. GPU correctness checks and
cold batch/evaluation sweeps run automatically before each new game's first
visit; warm traversal/inference retuning follows publication and budget ramps.
The former shared8M override was archived as
`edge_target_before_five_card_20261030.json`, with8M preserved per existing game,
so it cannot override the new games' ramps. Queue receipts:
`queue_change_20261030.json` /`queue_change_before_20261030.json` in each root.

Laptop backup STARTED for2v2/2v3-hybrid/3v2/4v2-hybrid only. Local directory:
`artifacts/showdown_parked_backup_20261030`; inspect `transfer_progress.json`
and `showdown_parked.tar.zst.verified.json` before claiming completion.
Remote archive on58333403:
`/root/liars_poker/archive_receipts/showdown_parked_20261030/showdown_parked.tar.zst`.
Size5,159,795,113bytes (4.81GiB),1,522 files, SHA256
`b419ed0d572dbeca4a3cc1e196c6f7ed38e7d8843e302ae9b42bd898729b359c`.
Downloader `scripts/download_showdown_parked.py` uses two bounded-memory streams,
an8GiB laptop free-space reserve, resumable ranges and final SHA256 verification.
No automatic extraction. Earlier notes saying laptop backup is deferred are
superseded by this authorization. No additional VMs stopped or destroyed.

**Showdown migration COMPLETE, 30 October:** replacement training is running.
Archive SHA256 and all 2,452 member hashes passed verification; receipt:
`/root/showdown_migration/verified.json` (also saved locally under
`artifacts/showdown_migration_20261030/verified.json`). Selected source state was
successfully migrated. **Old VM58022207 was destroyed on30October with explicit
user permission**, after rechecking the verified destination archive and live
replacement evaluation at12,500 updates. Retained VMs:58333403 and55757575.
Laptop backup is still deferred; the complete verified7.40GiB migration archive
remains on58333403 at `/root/showdown_migration/proxy.tar.zst.partial` (despite
the filename, this is the complete verified archive). User requested retiring the
old rotation VM after 4v2-hybrid's 13k O4/evaluation. Source **58022207** is now
cleanly PAUSED at that boundary (all queue training stopped); final 4v2 D1 gap
**0.31605% [0.22538%, 0.40672%]**, 1,048,576 games/seat. Pause receipt:
`artifacts/showdown_rank6_rotation_20261028/migration_pause_20261030.json`.
The source pause details below are historical. Do not destroy either remaining
VM without further user permission.

Replacement **58333403**, `showdown-r6-migrated-five-card`, RTX5090 / EPYC7B12 /
32 CPU threads / approximately64GB RAM / **150GB disk**, **$0.601111/h**.
Direct SSH **179.255.115.6:41237**, proxy **ssh3.vast.ai:29368**. Direct SSH
authenticated but its network route was extremely slow and timed out; the proxy
was measured faster and is used for migration. Explicit local `arena_key` works.
Offer58105790 advertised about28.5days remaining and no maintenance in the
returned fields. The earlier58331362 was destroyed by the user for maintenance;
the cheaper replacement offer48446553 was unavailable when rented (no instance
created). This supersedes the older rental note below.

Source archive: `archive_receipts/showdown_migration_20261030/showdown_migration.tar.zst`,
**7,942,425,872 bytes**, SHA256
`57dd8e08a57629aac14ac950ba7bde209d76d88a41573a2f755a6c2cf0b8d011`.
Includes six selected compressed checkpoints, latest published policies, older
neural baseline final policies, logs/score summaries/configuration and source;
omits old replay checkpoints, old policy binaries and per-game evaluation draws.
No archive downloaded to the laptop. Selected source artifacts are preserved
on the replacement; the old source VM has now been destroyed.

The32-stream proxy copy reached about5.49GB sent but stalled and made SSH
unresponsive; it was stopped. Host responsiveness returned, with low load and
no IO pressure. The successful transfer used
`/tmp/repair_showdown_transfer.py send`: it hashed the received archive in8MiB
chunks, reused verified chunks and sent missing chunks with four connections.
Progress: `archive_receipts/showdown_migration_20261030/repair_progress.json`.
Old32-stream progress is `proxy_progress_32.json` in the same directory.
Earlier direct rsync and laptop streaming relay were stopped as too slow; their
partial destination files remain unverified and must not be treated as backups.
Destination coordinator `/root/finish_showdown_migration.py` completed:
verified archive/members, restored matching paths, applied the new queue source
overlay, tested checkpoint restoration and batches4096/8192/16384, then launched
the queue and monitor18804. `/root/showdown_migration/migration_status.json`
reports `launched`. Fresh2v5/5v2 checks and cold sweeps passed.
Both resumed games selected traversal8192, inference65536. 3v3 measured
1.723s/update at8192 versus1.680s at16384;8192 is within3% and uses less memory.
2v4 advanced from restored12383 to12495 in the live queue. Approximately132GiB
disk free. Local18804 tunnel now uses verified proxyssh3.vast.ai:29368.

RUNNING destination rotation: **2v4-hybrid -> 3v3-hybrid -> 2v5-hybrid -> 5v2-hybrid**,
60minutes each repeatedly. Existing two retain8M overrides/state; fresh two use
four tabular public moves, neural suffix, 1M->2M at500->4M at1500, publications
every500 with O4 and1,048,576 D1 games/seat.2v2/2v3/3v2/4v2 stay parked, with
resumable checkpoints copied to the new VM; laptop backup explicitly deferred.
Separate3v4/4v3 VM55757575 untouched.

**New five-card Showdown GPU rented,30 October:** explicit user authorization
to take a suitable5090 immediately. New instance **58331362**, label
`showdown-r6-five-card`, offer56743464: RTX5090, i7-13700K,24effective CPU
threads, approximately64GB RAM, **150GB disk**, verified billed rate
**$0.6496667/hour**. Standard `vastai/pytorch:@vastai-automatic-tag`, on-demand,
SSH/direct, cancel-unavailable. Last checked **loading** the image; direct SSH
port not allocated yet. Public IP49.228.157.25, proxyssh4.vast.ai:32964.
Use `vastai ssh-url 58331362` / filtered status to obtain the direct endpoint
after startup. No project training or benchmark launched on it yet, and both
existing queues unchanged. Rental records contain filtered non-secret fields:
`artifacts/showdown_new_gpu_20261030/{created,status,offers_5090}.json`.

Current other rates:55757575=$0.5377778/h;58022207=$0.575/h. New machine is
about13% dearer than the latter and21% dearer than the former. Account check
reported credit$11.8858, balance0; combined three-instance rate$1.76244/h gives
about6.7hours at that credit absent automatic funding, excluding transfers.
User informed. Live alternative offers saved alongside:4090 from$0.4401/h,
3090 from$0.2439/h,96GB RTXPRO6000 Max-Q from$1.0694/h (all queried with150GB
disk). These are prices, not matched-training performance claims; no alternative
GPU was rented. One4090 listing advertises48GB and needs hardware verification.

**8/12/16M pilot complete,29 October:** only VM55757575 was paused. At the
user's request the original two-game sweep was narrowed to representative3v4.
Best measured8M:1.805s/update,4.369M edges/s;16M:3.493s,4.566M edges/s
(only4.5% more throughput).16M/batch16384 hit CUDA OOM;8192 succeeded.
Production resumed automatically at unchanged8M, preserving the4v3 visit.
Other VM58022207 kept running. Results:
`docs/data/showdown_hybrid34_budget_pilot_20261029.json`; report appended to
the3v4/4v3 experiment. Progress tracker now has latest hybrid scores for9/16
allocations and labels4v4's stronger optimized-start+D1 evaluator explicitly.

**Three Showdown hybrids also promoted to 8M, 29 October:** VM58022207,
dashboard18804, active 2v4-hybrid / 4v2-hybrid / 3v3-hybrid now each have
an 8M `edge_target.json` override in their run directory beneath
`artifacts/showdown_rank6_rotation_20261028`. Clean checkpoint/resume in the
current2v4 visit;60-minute rotation and500-update O4/eval cadence retained
(roughly4B intended edges/publication). Automatic traversal/inference retuning
after first8M publication deployed and scheduler tests passed.2v3-hybrid stays
parked at15k, unaffected. About110.5GiB free. Audit:
`promotion_8m_20261029.json` in the rotation root. Supersedes4M targets below.

**3v4/4v3 promoted to 8M, 29 October:** VM55757575, dashboard18805,
`artifacts/showdown_rank6_hybrid34_20261029/edge_target.json` now overrides both
hybrids to8M intended edges/update. Clean pause/resume preserves the current
4v3 visit and all training state. Still60-minute alternating visits; O4 and
1,048,576 D1 games/seat every500updates (roughly4B edges at8M). Warm traversal
and inference retuning now runs once after each budget increase >=4M,
including8M. Previous batch8192 / inference65536 until that sweep. Eight VM
tests passed. Audit `promotion_8m_20261029.json`; about92GiB free. This
supersedes the4M ceiling below. Separate18804 queue unchanged.

**Showdown now THREE hybrids,29 October:** 2v3-hybrid completed its15,000-update
O4 fit and1,048,576-game/seat evaluation, then was removed from scheduling.
Active rotation on VM58022207 is now **2v4-hybrid → 4v2-hybrid → 3v3-hybrid**,
60 minutes each, repeating;2v4 resumed first.2v3's final policy, resumable
checkpoint and results are retained and remain selectable on dashboard18804,
marked parked. Audit: `retire_2v3_15000_20261029.json` in the rotation root and
locally in `artifacts/showdown_four_hybrid_setup/`. No artifacts deleted.
Final15k D1 gap0.174405% (restricted-attacker estimate). This supersedes the
four-game active list below; the separate3v4/4v3 queue is unchanged.

**Dashboard latency fix,29 October:** monitors18804 and18805 now precompute
all game views in a background cache and serve gzip `/views` bundles. Browser
selection renders from memory with zero HTTP requests. Parked baselines read
only score summaries; GPU status is queried once per cache refresh. Eight
monitor tests passed on each VM; deployed JS switching/race/axis checks passed.
Only monitor sessions restarted; both training queues uninterrupted. Existing
browser tabs need one reload. Shared source:
`scripts/monitor_showdown_rotation.py`, `liars_poker/eval/neural_run_monitor.py`.

**Showdown four-hybrid rotation RUNNING, 29 October:** VM58022207
(`180.70.178.129:60921`, explicit `arena_key`) cleanly paused 2v3-hybrid at
update 7,191, preserving its compressed resumable checkpoint. Queue now:
`2v3-hybrid → 2v4-hybrid → 4v2-hybrid → 3v3-hybrid`, repeated 60-minute visits.
Three new runs start fresh with four public decisions tabular and a neural
suffix. All startup GPU correctness and efficiency checks passed. Production
2v3 resumed past update7,205; next publication7,500. New traversal batches:
2v4=1,024,4v2=2,048,3v3=1,024; evaluation batch65,536 for each new game.
1M→2M→4M intended edges at updates0/500/1500; existing2v3 remains at4M.
O4 plus1,048,576 D1 games/seat every500. Automatic warm traversal/inference
retuning enabled. Dashboard **http://localhost:18804** now overlays each
hybrid's own parked neural baseline. Prior neural checkpoints retained.
Root remains `/root/liars_poker/artifacts/showdown_rank6_rotation_20261028`;
sessions `showdown_r6_rotation` and `showdown_r6_monitor`. Audit record:
`four_hybrid_switch_20261029.json`.21 VM tests passed; about134GiB free before
startup. Separate3v4/4v3 VM and dashboard18805 untouched.
[Experiment report](docs/experiments/showdown_rank6/2026-10-29_05-13-16_four_hybrid_rotation.md).
This supersedes the hybrid-only75-minute schedule recorded below.

**NEW 3v4/4v3 hybrid queue RUNNING, 29 October 04:15 UTC:** VM55757575
(`175.155.64.241:19239`, explicit `arena_key`) now runs fresh four-public-move
tabular + neural-suffix CFR+. Root
`/root/liars_poker/artifacts/showdown_rank6_hybrid34_20261029`.
Repeated 60-minute 3v4-hybrid / 4v3-hybrid visits; first game verified past57
updates. Both preflights passed,19 correctness tests on VM. Traversal batch256
selected from256/512/1024/2048 useful-work sweeps; evaluation batch65536.
1M→2M→4M intended edges at updates0/500/1500; O4 +1,048,576 D1 games/seat
every500. Warm traversal/inference retunes after first publication and4M ramp.
Dashboard **http://localhost:18805**, reconnecting hidden local tunnel
`scripts/tunnel_showdown_hybrid34.ps1`. Sessions `showdown_hybrid34` and
`showdown_hybrid34_monitor`; queue lock prevents duplicate ownership. Pause
using root `PAUSE`, retaining resumable checkpoints. About118.6GiB free at
launch. Separate VM58022207 /2v3-hybrid /18804 untouched.
[Recipe and evidence](docs/experiments/showdown_rank6/2026-10-29_04-05-34_3v4_4v3_hybrid_rotation.md).

This supersedes the idle/no-new-experiment status in the cleanup record below.

**Rho VM artifact cleanup COMPLETE, 29 October03:39 UTC:** user explicitly
approved clearing historical experiment artifacts. VM55757575
(`175.155.64.241:19239`) now has an empty `/root/liars_poker/artifacts/`.
Removed the288 audited top-level entries (~93.10GiB), plus the unnecessary
1.05GiB duplicate catch-up archive. Total freed **94.16GiB**; free space
**119.30GiB of120GiB**. Source/scripts/docs, Python3.12 environment, CUDA and SSH
setup retained; RTX5090 verified idle. No new experiment started. Showdown
VM58022207 and its hybrid-only run were untouched.

Verified laptop archives remain authoritative: selected rho policies/evidence,
older curated69-claim work,mu, and the75KB missing-record addendum. No direct
rho resumption is possible without restoring/rebuilding deliberately omitted
continuation tables/checkpoints. Old VM artifact paths and dashboards below
are historical and no longer available. Backup gates, unchanged inventory and
idle-GPU/process checks passed before deletion. Cleanup receipt downloaded to
`artifacts/cfr69_rho_cleanup_20261029/cleanup_result.json`; VM audit receipts
remain outside artifacts at `/root/liars_poker/archive_receipts/rho_cleanup_20261029/`.
This supersedes all earlier cleanup-held/pending entries below.

**Showdown hybrid ONLY, 29 October03:30:** user requested pausing the rotation
among games. VM58022207 active list is now only `2v3-hybrid`;4v2 checkpointed
cleanly,3v3/2v4/4v2 paused,neural2v3 parked,3v2 done. Existing hybrid resumed
and verified advancing through update3300,4M edges/update,O4/eval every500.
The75-minute scheduler repeats the same hybrid allocation indefinitely;
it will not switch to other games. Dashboard18804 retains neural2v3 overlays.
Transition record: `hybrid_only_switch_20261029.json` in rotation root.

**Minimal rho addendum VERIFIED on laptop, 29 October03:30:** abandoned broad
download remains stopped; its local1.13GB preallocated partial was removed.
Compared useful records with9,721 known older-backup paths plus final rho
manifest; skipped8,238 unchanged candidate records,per-root continuation logs,
cache metadata and repetitive publisher/dashboard/tunnel logs. Preserved325
missing/changed small records (304,923 bytes raw) in **75,495-byte** archive:
`artifacts/cfr69_rho_cleanup_20261029/missing_records.tar.gz`.
SHA-256 `df44c8d9fcb35c71620c6a50db31fef5d75e1aab8642eae1d1ad2d884df552c8`;
adjacent `.verified.json` receipt and `missing_plan.json` record exact scope.
No additional large policy backup needed. Broad catch-up archive remains on VM
but is unnecessary. No experiment artifacts deleted; obsolete services remain
stopped. Do not use old automated `finish_rho_cleanup_20261029.py`, which waits
for the abandoned broad download. Actual cleanup remains held after clarification.

**Rho cleanup HELD at user clarification, 29 October:** user authorized clearing
old artifacts after missing-log capture, then questioned the scope. No artifact
deletion has started.27 obsolete publisher/dashboard sessions and one orphan
monitor were stopped. Catch-up selection was unnecessarily broad (342,016
records,5.12GiB raw,1.053GiB compressed). Archive verified on VM under
`archive_receipts/rho_cleanup_20261029/`; laptop transfer stopped at~369MB.
No laptop catch-up verification receipt exists. Local downloader/pending cleanup
processes were stopped. Do NOT launch `finish_rho_cleanup_20261029.py` or the
remote cleanup mode while clarification is pending. Main rho and older curated
archives remain verified on the laptop. A narrower missing-record catch-up can
reuse existing backup manifests rather than duplicating all historical records.

**Rho VM cleanup audit, 29 October (READ-ONLY; deletion NOT authorized):**
VM55757575 is GPU-idle (0%,16MiB); no trainer/continuation builder observed.
Old publishers and monitor processes remain and should be stopped before any
approved cleanup. Filesystem120GiB,26.39GiB free. Artifacts occupy93.10GiB:
rho meta45.86GiB; rho07 extension9.73GiB; final diagnostic1.19GiB; VM copy of
verified rho archive3.88GiB; other historical runs32.44GiB. Code outside
artifacts is only about14MiB. Python environment is5.9GiB; retain it, CUDA,
source/configuration and SSH setup for3v4/4v3. Clearing historical artifacts
would yield approximately119GiB free (filesystem accounting estimate).
Laptop archives for rho, completed69-claim work and mu have verification
receipts and expected-sized files. These are curated backups, not complete VM
mirrors: rho continuation columns, solver checkpoints and unselected historical
policies are deliberately omitted. Before a broad approved removal, capture
any useful newer logs/results absent from the earlier backup. No files or
processes changed during this audit.

**2v4 paused; fresh 2v3-hybrid TRAINING, 29 October 01:19:** user requested
an immediate switch. Cleanly checkpointed 2v4 and removed it from the active
rotation; retained its files. Queue now repeats `3v3 -> 2v3-hybrid -> 4v2`.
Corrected hybrid GPU smoke passed (tensor/reference max score error 3.18e-9).
Cold traversal sweep selected batch1024; tensor evaluation batch32768,
inference65536. Verified actual training at update152, ~0.62s/update at1M edges.
Dashboard18804 follows the active game; hybrid gap and seat-score graphs overlay
25 parked neural2v3 observations with CIs and the same selectable x axis.
Browser render checks passed for update/edge and linear/log x axes.

**Rho archive downloaded and VERIFIED, 29 October 01:40 UTC:** all
4,165,293,812 bytes are on the laptop at
`artifacts/cfr69_rho_archive_20261029/rho_policies_evidence.tar.zst`.
Streaming SHA-256 matched `ef38057e68b271da744c51306516375d7f2c39a45256f7be6db1f699158eb1a3`.
Receipt: adjacent `rho_policies_evidence.tar.zst.verified.json`; transfer took
1,739 seconds. Archive remains compressed; about24.2GiB laptop space free.
No VM deletion or cleanup performed. User intends to repurpose rho GPU for
3v4/4v3 after discussing schedule and cleanup scope.

**Showdown hybrid preflight failed; corrected for retry, 29 October01:05:**
Insertion after3v3 succeeded, but smoke buffer500k overflowed at992062 rows.
No hybrid training started. Queue continued to2v4 (verified advancing above
10055 updates, scheduled LR3e-4/120/30 applied). Smoke now uses production
capacity; cold sweep caps roots using observed record density. GPU retry remains
pending at next hybrid visit. Dashboard18804 now defaults to following the active
game and labels failed preflights. Three monitor tests passed; no training pause.

**Rho compact archive prepared, 29 October:** verified on VM55757575 at
`artifacts/cfr69_rho_archive_20261029/rho_policies_evidence.tar.zst`.
Size **4,165,293,812 bytes (3.879 GiB)**; SHA-256
`ef38057e68b271da744c51306516375d7f2c39a45256f7be6db1f699158eb1a3`.
Contains final rho01-rho08 policies, reconstructed rho07 2k/5k, the small S13500
neural suffix, logs/configs, saved attackers/samples, code and restoration notes.
No resumable checkpoints or continuation values. All 2,500 members verified by
streaming decompression and SHA-256. **Downloaded and verified; see entry above. No deletion.**
Small size/hash receipt saved at `docs/data/rho_archive_result_20261029.json`.

**Rho07 5k diagnostic COMPLETE (29 October documentation):** all864501 own-D1 histories, early optimization and4194304-game replay finished. P2 wins48.7711% [48.7436%,48.7986%]. Final metrics/hashes/timings/paired CIs saved locally in `docs/data/rho07_final_report_evidence_20261029.json`. No training resumed; rho meta loop remains stopped. This supersedes the RUNNING diagnostic entry below.


**Fresh 2v3 hybrid QUEUED, 28 October23:49:** `showdown_hybrid_insert` waits until the current 3v3 deadline (Unix1793234970), then cleanly checkpoints and installs the repeating `3v3 -> 2v3-hybrid -> 2v4 -> 4v2` rotation on VM58022207. Status: rotation root `hybrid_insertion.json`. Fresh networks/empty replay/uniform initial prefix, no old 2v3 initialization. Four tabular moves, neural suffix. Own-update ramp1M to500, 2M to1500, then4M; O4/eval every500 updates. GPU smoke and tuning are mandatory preflight after GPU release. Dashboard18804 has a separate hybrid selector. Existing 2v3 stays parked; 3v2 stays done. See `docs/experiments/showdown_rank6/2026-10-28_23-49-38_2v3_fresh_four_move_hybrid.md`.

**Showdown reduced rotation RESUMED, 28 October (supersedes pause below):** user marked 3v2 done and 2v3 parked. VM58022207 now repeats **3v3 -> 2v4 -> 4v2**, 75 minutes/visit, 4M edges/update, publications every 2B edges. `active_allocations.json` controls the subset and dashboard labels. Preserved all checkpoints; historical visit count retained, new 3v3 visit17 gets full budget. Existing fitting plans retained. Dashboard18804. Separate rho diagnostic untouched.

**3v2 precision COMPLETE, 28 October23:20:** all seven snapshots8500–11500
now have4,194,304 games/seat; existing dashboard18804 curves use the updated
summaries. Latest gap0.0587% [0.0082%,0.1093%]. Seven evaluations completed in
about3.5minutes, extending saved1M samples. Results/paired comparisons copied
locally to `docs/data/showdown_3v2_precision_20261028.json`; plot/report linked
from the progress tracker. Global Showdown PAUSE remains set; do not restart
training until the user selects next steps. The rho diagnostic remains active
on its separate GPU. Planned2v4/4v2 fitting changes have not yet run.

**Showdown queue PAUSED for 3v2 precision, 28 October 23:16:** user requested
a training pause and4x evaluation on the latest seven3v2 snapshots. Global
`artifacts/showdown_rank6_rotation_20261028/PAUSE` remains present; rotation
checkpointed cleanly in3v2 visit16, latest1.5GiB resumable checkpoint verified.
Session `showdown_3v2_precision` holds the queue owner lock and extends existing
sample shards at8500,9000,9500,10000,10500,11000,11500 to4,194,304 games/seat.
Seed/method/hashes unchanged; no wasted resampling. Tensor batch65536, inference
rows65536, saved blocks262144. Artifacts `.../precision_3v2`; existing dashboard
18804 charts read updated `sampled_evaluation` summaries. Training stays paused
after this job for the next-recipe discussion. Rho GPU is untouched.

**Rho07 5k strong diagnostic RUNNING, 28 October:** VM55757575, session
`rho07_5k_diagnostic_retry`, root `artifacts/cfr69_rho07_5k_diagnostic_20261028`.
`scripts/run_cfr69_rho07_5k_diagnostic.py` holds the rho GPU lock and runs:
own-D1 compact column for the exact extended `snapshot_05000` (8 workers,
root batch32,fetch512,16 replicas,GPU draws,864501 histories), exact early
backward optimization against that column, then validated tensor replay with
4,194,304 games. Frozen S13500 suffix throughout. No new defender solve/menu
expansion. `STOP_AFTER_STAGE` installed on the old rho meta root per user's
decision to stop further meta iterations. Previous precision queues are complete.
32GiB free at launch. First attempt failed before column work due to path
serialization in the command log; fixed and relaunched. Dashboard18801 has a
dedicated 5k diagnostic panel. Training does not resume after completion.

**M10/mu11 precision follow-up queued, 28 October:** session
`m_mu_precision_followup` on the rho VM waits for all27 rho precision evaluations
to complete, then acquires the same GPU lock. It validates/tunes the new P1 tensor
adapter and replays M10+B and Mu11+S1 against their saved optimized first P2
decision + own frozen D1,4,194,304 games each. No new tables or training.
Artifacts `artifacts/cfr69_m_tensor_precision_20261028`, launcher
`scripts/start_cfr69_m_tensor_precision.sh`; current status waiting.
Input existence/shapes and Python compilation passed. GPU parity and tuning are
mandatory gates when its queue slot begins. Matched streams produce a paired
Mu11-minus-M10 CI. Dashboard18801 shows a separate P1 section; monitor session
`rho_monitor_p1_queue`. Original rho queue is uninterrupted.

**Rho precision replay, 28 October evening:** rho07 extension completed 5,000
updates. Original meta loop/rho08 columns remain paused. Session
`rho_precision_profile` runs `start_cfr69_rho_tensor_precision.sh` on VM55757575:
saved optimized-start + own-D1 replays for R06/rho01–rho07 at 4,194,304 games,
direct-D1 originals and extension checkpoints at 1,048,576 (final5k at4,194,304).
User explicitly approved optimized replays. No new columns. Results under
`artifacts/cfr69_rho_tensor_precision_20261028`; dashboard18801 overlays completed
scores. Tensor/native parity passed; chosen game batch65,536, inference65,536,
parent chunk128. Exact per-target (history, hand) D1 action caching passed
matched-score checks and reduced the remaining3.93M rho01 replay to57s scoring.
Read-only monitor session `rho_precision_monitor_cached`.

**Showdown next-cycle fit plans installed, 28 October evening:** on VM58022207,
2v4 switches next visit to regret LR3e-4,120 regret fit steps,30 online strategy
steps, retaining4M edges and2B O4/eval cadence. 4v2 has the same change gated on
two completed4M publications: latest-pair P2 win mean must be <= its update7000
baseline+0.1pp. Otherwise defer/reassess next visit. Eligible from global visit15;
no changes for2v3/3v2/3v3. `next_visit_fit_recipe.json` holds plans; publication
startup applies via `showdown_fit_schedule.py`, with explicit resume permission
in `fit_recipe_transition.json`. Current visit continues uninterrupted. Five
separate `latest_checkpoint.pt.zst` files verified,~1.5–1.6GiB each, fully
resumable including strategy/Q replay and optimizer/RNG state. See rotating
experiment report for migration contents. No VM shutdown or transfer initiated.

**Rho07 extended CFR+ launched, 28 October:** rho VM **55757575**,
SSH **175.155.64.241:19239**, dashboard **18801**. Original rho08 continuation
builder/meta loop are **PAUSED**, completed blocks retained; no automatic restart.
Session `rho07_extended` runs `scripts/run_cfr69_rho07_extension.py`, artifacts
`artifacts/cfr69_rho07_extended_20261028`. Original rho07 had no retained regret
checkpoint (global rolling state is rho08), so reconstruct its original 2,000
updates with seed/menu unchanged, then extend to **5,000**, using **12 x 32,768
deals/player phase/update** after 2,000 (4x prior final stage). Snapshots/evaluation
every500, 65,536 games per opponent, fresh D1 plus B/J/M02/M10. Separate rolling
checkpoint; original policies and rho08 checkpoint untouched. Dashboard extension
panel is supporting fresh-D1 evaluation, not a newly optimized-start diagnostic.
Report: `docs/experiments/69_claim/2026-10-28_15-11-08_rho07_extended_cfr.md`.
Batch sweep enabled at updates100 and2000. First sweep completed in100s:
32Kx12=4.340s,64Kx6=4.192s,96Kx4=4.340s,128Kx3=4.153s,
192Kx2=4.116s (28.90GiB allocated),384Kx1 OOM. Kept32K under the
5%-gain/3GiB-headroom rule; state/RNG restored and training resumed. Active
session is now `rho07_tuned_retry`. Sweep results are on dashboard18801.

**Showdown schedule update, 28 October:** rotating queue now promotes each game
to **4M intended edges/update from its third visit**, after two complete queue
cycles (about 90 measured training minutes, 150 allocated wall minutes). O4/eval
now runs every **2B intended edges: 1,000 updates at 2M, 500 at 4M**,
after finishing the pending publication. Per-run `queue_config.json`
and `edge_target.json` implement the transition without resetting checkpoints.
The active second-cycle games retain 2M until their next visit. Latest completed
scores are in `docs/explainers/showdown_rank6_progress.md` and the dated JSON
extract linked there. Existing instance, queue order and dashboard unchanged.

**Showdown rotating queue RUNNING, 28 October:** VM **58022207**, direct
SSH **180.70.178.129:60921**, now runs **2v3 -> 3v2 -> 2v4 -> 4v2 -> 3v3**,
75 minutes per allocation, cycling indefinitely and resuming checkpoints.
Root: `artifacts/showdown_rank6_rotation_20261028`; tmux `showdown_r6_rotation`.
First 500 updates at 1M intended edges, then 2M; O4/evaluation every 500 updates
(first 500M, then every 1B edges), 1,048,576 games/seat. Per-allocation CUDA
preflight and batch tuning gate startup; repeat traversal tuning after first O4.
Traversal inference is chunked to 65,536 rows; 2v3 starts at batch 1024.
Dashboard **http://localhost:18804** is now the queue view with game selector.
2v2 is **PAUSED at 4,447**, checkpoint preserved in the previous 2M run.
Do not restart it while the queue owns this GPU. Global queue `PAUSE` requests
a clean checkpoint. Launch: `bash scripts/start_showdown_rotation.sh`.
Report: `docs/experiments/showdown_rank6/2026-10-28_01-33-43_rotating_asymmetric_neural_training.md`.
Rho VM is untouched. Older 2v2 running notes below are superseded.

**Showdown 2v2 continuous 2M-edge run RUNNING, 28 October:** VM **58022207**,
direct SSH **180.70.178.129:60921**, resumed the completed update-4,000 checkpoint
into `artifacts/showdown_rank6_2v2_2m_20261028`. User requested 2M intended
edges/update and O4 plus 1,048,576-game/seat evaluation every **250 updates**
(500M intended edges): 4,250, 4,500, 4,750, ...; publication loop is continuous.
The checkpoint-based sweep tested 512/1024/2048/4096/8192 with 11,000 roots
per seat. **8192** was fastest, **2.476M edges/s vs 1.049M** at 512; selected
through `--traversal-batch-override 8192`. Config keeps Q reference batch 512.
Verified production at **4,020**, actual **2,021,233 edges** on the latest
update, batch 8192, no stage error; dashboard GPU sample 72%. Session
`showdown_r6_2v2_2m`; dashboard **http://localhost:18804** includes all nine
earlier scores. Launch: `scripts/start_showdown_rank6_2v2_2m.sh 8192`.
Use `PAUSE` in the active run to pause. Hybrid work is explicitly deferred.
Report: `docs/experiments/showdown_rank6/2026-10-28_01-21-25_2v2_batch_sweep_and_2m_continuation.md`.
Earlier 1M-run notes below are historical; that stage completed at 4,000.

**Four additional historical groups removed with approval, 28 October:** Deleted
126 intermediate M snapshots, 21 intermediate R snapshots, eight old R
continuation-column directories, and the old guarded first-response root cache.
Recovered **34,842,435,584 bytes (32.45 GiB)**; free disk is **54.88 GiB**.
Final M/R snapshots, M02's active reference, B/J, and S13500 were retained and
their file sizes/mtimes verified unchanged. Logs and scores remain. The laptop
archives remain intact. Rho04 was running normally in `column_d1_rho04`,
2,432/864,501 histories at verification. Audit:
`artifacts/cfr69_completed_archive_20261027/approved_old_mr_cleanup_20261028.json`
on VM and laptop. Earlier candidate/await-approval notes below are superseded.

**Approved backup cleanup completed, 28 October:** On rho VM 55757575, removed
only the three user-approved groups: six staging archive files (including the
superseded Q-inclusive bundle), 12 archived M/R restart/value files, and the
archived final hybrid checkpoint. All 19 files passed SHA-256 verification
before removal. Recovered **15,886,963,271 bytes (14.80 GiB)**; free disk rose
from **8.27 to 23.06 GiB** at deletion time. Rho04 remained running. Laptop
backup remains intact. Audit copied locally to
`artifacts/cfr69_completed_archive_20261027/approved_cleanup_20261028.json`.
Further candidates measured but NOT deleted: intermediate M snapshots
**9.72 GiB** (126), intermediate R snapshots **9.09 GiB** (21), old R
continuation columns **11.60 GiB**, and old guarded root cache **2.04 GiB**.
Intermediate snapshots exclude each solve's final snapshot and M02's active
reference. Their intermediate policies and the old R continuation columns
are not included in the curated laptop backup; deleting them loses that
historical detail/requires recomputation. Await user approval for any more removal.

**Completed-experiment laptop backup verified, 28 October:** The transfer from
rho VM 55757575 finished **27 October 22:54:25 UTC**. Local folder
`artifacts/cfr69_completed_archive_20261027` contains five verified archives,
total **8,027,195,521 bytes (7.48 GiB)**: policies, records/code/research,
hybrid resume, source code, and M/R restart values excluding Q. Each archive
has a matching `.verified.json` with a streaming SHA-256 check; sizes and
verification identities were checked again on 28 October. This archive covers
completed historical experiments, not the active rho run. VM currently has
about **8.8 GiB free**. Its archive staging directory still occupies about
**11 GiB**, including an older superseded `resume_values.tar.zst` that included
Q. These staging archives and backed-up historical restart files are cleanup
candidates; **no additional deletion has been performed**. Preserve active rho
inputs (S, B/J, M02/M10 policies and rho's own columns/checkpoint).

**Showdown six-rank 2v2 continuation RUNNING, 28 October:** Instance **58022207**
remains rented, direct SSH **180.70.178.129:60921**. The completed 2,000-update
checkpoint was forked into a single continuation at
`/root/liars_poker/artifacts/showdown_rank6_2v2_1m_20261028` because changing
the edge target in place is disallowed by the trainer. The policy, replay, RNG,
Q and controller state were preserved. New target is **1,000,000 intended sampled
claim edges per update**; O4 fit and 1,048,576-game/seat depth-one evaluation
run at **2,500, 3,000, 3,500, 4,000**, adding about 500 million intended edges
between evaluations. The original run's five publications remain untouched.
Session `showdown_r6_2v2_1m`; log `run.log`; dashboard **http://localhost:18804**
combines both lineages and displays live stage and cumulative sampled edges.
Verified at update 2,115 with 1M-edge controller approaching target. The rho VM
is untouched. Do not destroy either VM without user permission.

**Showdown six-rank 2v2 completed 2,000 updates, 28 October:** Instance 58022207
remains rented; training ended at its planned boundary, with five published O4
evaluations. The dashboard on **http://localhost:18804** now has an update/total
sampled edges selector and log-x checkbox; all three charts use log y. Live API
verification found five scores and 400 training points with cumulative edges.
Only the read-only monitor was restarted. `showdown_r6_2v2` tmux is absent
because the training loop completed; `showdown_r6_monitor` is running.

**Showdown six-rank 2v2 RUNNING, 27 October 23:24 UTC:** User authorized launch
after batched evaluator checks and requested **1,048,576 games/seat at every
publication**. Instance **58022207**, **$0.575/h**, 150 GB, direct SSH
**180.70.178.129:60921**, `arena_key`, Python `/venv/main/bin/python`.
Run `/root/liars_poker/artifacts/showdown_rank6_2v2_20261027`; tmux
`showdown_r6_2v2`, dashboard `showdown_r6_monitor`, **http://localhost:18804**.
Verified update 50 and live tunnel (hidden helper PID 11024). 200k intended
edges/update, 512-root batches, 24 regret/6 average steps, O4 5k steps/player;
publish at 250/500/1000/1500/2000, sequential GPU evaluation then checkpoint
resume, initial stop at 2000. 33 checks passed. Original rho instance untouched.
Run log `run.log`, stage `publication_loop.json`. Launch script
`scripts/start_showdown_rank6_2v2.sh`; local tunnel
`scripts/tunnel_showdown_rank6_2v2.ps1`. Report:
`docs/experiments/showdown_rank6/2026-10-27_23-24-00_2v2_batched_evaluation_and_launch_checks.md`.
Earlier no-launch notes below are historical and superseded by this approval.

**Dashboard UI refreshed, 27 October:** `neural_run_monitor.py` now uses the
18801-style dark layout, stage cards and progress bars, plus charts for sampled
gap, both target-seat win rates/CIs and per-seat training edges. The monitor
tmux session alone was restarted; training continued and reached update 380
during verification. First update-250 O4 score completed 1,048,576 games/seat.
Local `http://localhost:18804/` and `/data` both returned HTTP 200; JavaScript
passed `node --check`, and the target-seat conversion test passed.

**New Showdown VM rented, 27 October; DO NOT START TRAINING YET:** User authorized
a second 5090 rental but explicitly wants to discuss monitoring/evaluation
before launch. Original offer 53624663 produced no instance; a fresh instance
listing verified this before retrying. Comparable offer **45171306** created
**58022207**, label `showdown-r6-2v2`, at verified **$0.575/hour**, **150 GB disk**,
about **64 GB RAM**, **28 effective CPU threads** (Xeon E5-2680 v4), RTX 5090.
Last state is **loading** the standard Vast PyTorch image; no project code or
training was launched. Initial proxy SSH `ssh2.vast.ai:29054`; obtain the direct
endpoint once running. Existing rho VM **55757575** is untouched. Rental evidence:
`artifacts/showdown_rank6_2v2_planning/{rental,instances_after_rental}.json`.
Proposed recipe remains 200k edges/update, early LR 1e-3, 24 regret/6 strategy
fit steps; proposed O4 cadence 250 then every 500 updates, initial stop/review
at 2k; evaluation and dashboard are not yet configured. Await the user's
continuation after the current discussion before running training or smoke jobs.

**Precision replay complete, 27 October:** The narrowed R06/M10/Mu11 panel
completed and automatically resumed rho, PID **1194703**, stage
`column_d1_rho03`. Launcher returned 0; running state verified. Optimized-start
target wins: M10 **48.6632%**, Mu11 **48.9085%** (1,048,576 games each), R06
**48.0383%** (524,288). Paired Mu11 advantage **+0.2452 pp [0.1541, 0.3364]**.
Results saved locally in `docs/data/showdown_rank6_precision_20261027.json`;
tracker and precision experiment report updated. Earlier pause notes below are
historical. No rho/S2 replays were run.

**Higher-sample replay, 27 October (scope corrected):** User requested only
**R06+B, M10+B and Mu11+S1**. Replacement PID **1193889**, tmux
`showdown_precision_selected`, retired old queue **1193349** and reuses the
completed R06 optimized replay; its unfinished direct replay restarted. No rho/S2
replays were started. Four tests on **55757575**: R06 at 524,288 games for own
D1 and saved optimized-early + D1; M10/Mu11 at 1,048,576 games for saved
optimized-first + D1. Rho was paused in
`column_d1_rho03`; completed blocks remain intact. Queue automatically calls
`scripts/start_cfr69_rho.sh` when done or on evaluation failure. Verify
`artifacts/showdown_rank6_precision_20261027/{status,rho_resume,summary}.json`.
R06 optimized replay completed 524,288 games: **48.0383% [47.9192, 48.1575]**
P2 wins. Rho dashboard
scores are unchanged; `queue_override.json` records the handoff.
Report: `docs/experiments/69_claim/2026-10-27_22-19-05_showdown_rank6_precision_replay.md`.

**Verified lossless archival, 27 October (latest):** With explicit user approval,
15 inactive M/Q/R files were streamed to adjacent `.zst` archives, decompressed
and SHA-256 checked before removing their uncompressed originals. Saved
**20.42 GiB**; latest `df` shows **23.98 GiB free**. Archived: M B/J and R1-R9
leaf `values.npy`, Q J/Call base tables, M10 and Q09 `checkpoint.pt`, and old R
`rolling_checkpoint.pt`. Playable policies and current rho inputs are unchanged.
Restore these files to their original names before using their historical
training loaders. Remote manifest/restore notes:
`artifacts/cfr69_archival_20261027/{manifest.json,RESTORE.md}`; local copies:
`artifacts/cfr69_rho_maintenance_20261027/{compression_manifest.json,RESTORE.md}`.
Rho automatically left its disk gate and launched **rho03, 2,000 updates**;
solver PID **1188490** was actively loading continuation columns at the last
check, runner **1140224**. Dashboard remains **http://localhost:18801**.
Additional older-experiment cleanup candidates are documented in that local
maintenance folder's `storage_review.md`; none was removed by this approval.

**Rho disk wait cleared, 27 October:** User approved deleting only the older
M01-M09 solver `checkpoint.pt` files and Q01-Q08 plus Q smoke `checkpoint.pt`
files. **18 files / 8.66 GiB** removed; free space rose from **4.18 to 12.85 GiB**.
All playable snapshots/logs, M10 and Q09 checkpoints, and current rho inputs are
preserved. Existing runner **1140224** automatically left its 8.36 GiB storage
gate and launched **rho01 CFR, 2,000 updates**, child PID **1172321**. No duplicate
runner or manual restart. Exact deletion audit:
`artifacts/cfr69_rho_meta_20261026/approved_mq_checkpoint_cleanup_20261027.json`
on the VM; local copy under `artifacts/cfr69_rho_maintenance_20261027/`.
Dashboard: **http://localhost:18801**.

**Mu destroyed; rho dashboard restored, 27 October:** With explicit user
approval, **57859537** was destroyed and verified absent from a fresh Vast
listing. **55757575 is the sole remaining instance and continues rho training.**
Its dashboard server was healthy; the missing local tunnel was restored using
`scripts/tunnel_cfr69_rho_dashboard.ps1` (hidden helper PID **26276**).
**http://localhost:18801** returns live data. Training was not restarted or
modified. Mu's verified 366 MiB laptop archive remains intact; unarchived
continuation columns and older checkpoints are now gone with the VM. Future
meta iterations require rebuilding those columns. Evidence: the archive folder's
`destruction.json` and `instances_after_destruction.json`. Earlier stop/storage
notes below are historical.

**Mu GPU released, 27 October:** With user authorization, instance **57859537**
was **stopped** and verified `actual_status: exited`; it was not destroyed.
Original rho instance **55757575** remains running and advancing. Mu dashboard
18802 is now offline intentionally. The full remote mu run is retained on disk.

The corrected laptop backup is
`artifacts/cfr69_mu_archive_20261027/mu_snapshots_logs_resume.tar.zst`:
**383,435,874 bytes / 365.67 MiB**, SHA-256
`42707efd55d50a01db08604a067fa7ddb70272e162a3fa273b0fe2e2477f1da7`.
It contains final mu01-mu12 snapshots, latest mu12 checkpoint (4k), logs/results,
small metadata and the required S suffix. It stays compressed: **do not bulk
extract or load the checkpoint on the laptop**. An initial overbroad archival
attempt caused memory pressure; its local archive and partial extraction were
removed after the compact backup verified. No remote artifacts were deleted.
Continuation tables and older checkpoints remain on the stopped VM; advancing
meta iterations requires those columns or rebuilding them. Storage charges
continue while the instance exists. Recovery details, checksum verification and
stop evidence are in the backup folder. Earlier mu running notes are historical.

**18e instance destroyed, 27 October 03:52 UTC:** With explicit user approval,
**57888713** was destroyed and verified absent from a fresh Vast listing.
The verified laptop backup is `artifacts/cfr18e_archive_20261027/`; deletion
confirmation is `destruction.json` there. **55757575 and 57859537 remain**;
neither was changed. The old 18e SSH endpoint and dashboard 18804 are retired.
The archival and launch notes below are historical.

**18e paused for archival, 27 October:** User requested pausing ramp8m and
downloading its best O4, resumable checkpoint and logs in preparation for
destroying **57888713**. Clean pause: **19,767 updates / 172.2126 training
minutes**; trainer, fitter and evaluator exited. Best O4 is **0135m**, update
**17,989**, exact exploitability **0.001080280395158395**. The newer rolling
checkpoint restores successfully and has both 8M reservoirs, with no pending
shared-memory refit. Full archive is **359,564,543 bytes**, SHA-256
`5d0ef12fc3e0b0e0513f27d7d80d6a0d5ef790da9a238892073af5437175811b`.
Local destination: `artifacts/cfr18e_archive_20261027/`; **transfer and extraction
verified**: archive SHA-256, all 200 manifest-listed file hashes, and a local
load/action query of the best O4 passed. The 201st archived file is the manifest
itself. Evidence: `local_verification.json`. Resume steps
are in its README. The instance was subsequently destroyed with explicit
approval; see the verified destruction record above. Other VMs are unchanged.

**Mu schedule update, 27 October:** User requested 4,000 CFR+ updates for future
mu rounds. On **57859537**, mu07's 2k solve was already complete; the runner
paused after its evaluation and resumed with `solve_schedule.json` applying
**4k from mu08 onward** (`2x1000,3x3000`, batch 32,768). Completed mu01–mu07
remain at 2k. Future final policies/responders use `snapshot_04000`.
Dashboard **18802** now resolves targets dynamically. Rho stays at 2k.
See the mu experiment's schedule-increase section and per-round `solve_plan.json`.

**Latest handoff, 27 October:** User accepted the M10 fixed-target result and
ended the remaining B/S evaluation queue. On original trainer **55757575**,
the scoped stop ended queue PID 1136018 and its workers; all M10 results and
9,101 partial B roots are preserved. **Rho is resumed**, PID **1140224**,
stage `column_b`, from 380,352 saved histories; verified advancing at
382,240/864,501, original eight-worker configuration. Dashboard **localhost:18801**.
Fixed-target dashboard 18803 remains available with status `stopped`.
See `user_finish_handoff.json` and `rho_resume.json` in
`artifacts/cfr69_two_reply_attack_20261026` and the M10 results/handoff sections
in its experiment report. Mu and 18e are untouched. Earlier pause/run notes
below are historical.

**18e ramp8m, 27 October:** New authorized RTX 5090 instance **57888713**,
**$0.68333/hour**, 150 GB disk, about 64 GB RAM, 24 allocated CPU threads.
Direct SSH **122.117.118.68:35153**, key `~/.ssh/arena_key`, workspace
`/root/liars_poker`, Python `/venv/main/bin/python`. Dedicated run
`artifacts/cfr18e_ramp8m_20261027`; dashboard **localhost:18804**; tmux
`cfr18e_ramp8m` and `cfr18e_dashboard`. Read `supervisor.json` and train/fit/eval
logs before launching anything. The recipe uses CPU tabular updates and GPU O4
refits, 20 measured training hours, full exact exploitability after snapshots.
Local tunnel `scripts/tunnel_cfr18e_ramp8m.ps1`. Existing 69-claim VMs are untouched.
See `docs/experiments/18_claim/2026-10-27_00-12-00_18e_ramp8m.md` for checks and launch state.
Do not stop or destroy this VM without permission.

**Latest task, 26 October evening:** User authorized pausing rho to evaluate
two optimized P2 decisions against M10+B, B and S1. Rho is paused with
380,352/864,501 B-column histories saved. On original trainer **55757575**,
`artifacts/cfr69_two_reply_attack_20261026` is running in tmux `cfr69_two_reply`;
dashboard **localhost:18803**, hidden local tunnel PID **32580**. Eight workers,
64 range samples/action, then 65,536 paired evaluation games. Queue automatically
resumes rho after all three targets (or a caught failure). Read both status files
before starting anything else. Mu continues on **57859537**. Neither VM was stopped.
See `docs/experiments/69_claim/2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md`.

**Attacker speed update:** Exact certain-CALL and terminal-node shortcuts are
enabled in the queue (`config.json: exact_shortcuts=true`). The scoped restart
preserved **13,682 M10 roots**; new queue PID **1136018** was verified progressing
at 13,732 roots. Rho stays paused, mu is unaffected. Checks across M10/B/S passed;
details and timings are in the experiment report and `shortcut_checks.json`.

**Latest state, 26 October cleanup:** The user explicitly authorized destroying
all old benchmark instances while preserving trainer **55757575**. Instances
**57851016**, **57850939**, and **57856782** are now destroyed and absent from
the fresh Vast listing. Their small result archives remain local. Older notes
below describe their historical endpoints, not live machines.

Newly authorized lower-cost candidate: **57859537**, RTX 5090, Ryzen 5950X,
32 effective CPU threads, 64 GB RAM, **150 GB disk**, **$0.56167/hour**.
Its acceptance benchmark is complete: **36.92 histories/s** versus the original's
39.00 on the matched window, about 10% more cost per history. Direct SSH is
**115.79.58.131:25028**. **Mu is now running**, launched 26 October at 20:23 UTC
with explicit user approval. Workspace `/root/liars_poker`, Python
`/venv/main/bin/python`, run `artifacts/cfr69_mu_meta_20261026`, tmux `cfr69_mu`.
First stage is D1(S1)'s full three-claim column, then the optimized-first-response
baseline, B/J/full-S2 columns, and automatic mu01/mu02/... menu expansion.
Dashboard **http://localhost:18802**, tmux `cfr69_mu_dashboard`; local hidden
tunnel PID **35156**, `scripts/tunnel_cfr69_mu_dashboard.ps1`. Checks passed;
initial production check showed 224/52,394 histories and 83% GPU utilization.
See `docs/experiments/69_claim/2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md`.
Do not destroy trainer **55757575**.
Provisioning/benchmark automation has completed (former local Python PID
**28928**, `scripts/provision_cfr69_value_benchmark.py`). Read
`artifacts/cfr69_machine_bench_20261026/value5090/status.json` and `provision.log`
before attempting manual setup or launching work. It waited for provider startup,
copies the frozen bundle directly from the trainer, validates its checksum,
runs the bounded benchmark, and copies results back. It never rents, stops or
destroys an instance. Do not deploy a competing benchmark while it is active.

## 26 October: bounded rho machine comparison

The existing 5090 instance **55757575**, direct SSH `175.155.64.241:19239`,
continues rho at `/root/liars_poker/artifacts/cfr69_rho_meta_20261026`.
It was not paused or benchmarked separately for this comparison.

Two additional benchmark instances were **stopped with explicit user approval**
after their results were saved; Vast reports `exited`:

- **57851016**, RTX 3090, direct SSH `222.230.13.166:55164`, $0.30778/hour.
- **57850939**, RTX 6000D, direct SSH `93.91.156.93:44060`, $1.39222/hour.

Both use `/root/liars_poker` and `/venv/main/bin/python`. Results are under
`artifacts/cfr69_machine_benchmark`; small evidence archives are copied locally
to `artifacts/cfr69_machine_bench_20261026/{3090,6000d}`. The optimized mu builder
is checked on these workers; it has not been copied over the active 5090
builder. No permanent evaluator or new full-column job was launched there.
Keep following the user's instruction to obtain permission before stopping or
destroying rented instances. See the
[comparison report](docs/experiments/69_claim/2026-10-26_18-00-00_69_claim_mu_port_and_machine_benchmarks.md)
before assigning work; this 6000D did not outperform the existing 5090 on the
matched continuation workload.

Follow-up candidate **57856782** is a second RTX 5090 with Ryzen 9950X,
32 effective CPU threads, about 190 GB RAM and 150 GB disk, at **$0.92167/hour**.
Direct SSH is `222.230.13.166:58509`; workspace `/root/liars_poker`, Python
`/venv/main/bin/python`. Its short rho benchmark is complete; no long mu run has been
assigned. The user questioned the 71% premium over the original 5090; measure
cost per completed history before recommending long use. The first attempted
7950X offer was unavailable and created no instance. Check current Vast state
if this endpoint stops working.
Measured throughput was 39.15 histories/s versus the original's 39.00 on the
same 2,048-history completion window. It did not justify the 71% price premium.
Results are saved locally in `artifacts/cfr69_machine_bench_20261026/5090_records.tar.gz`.
It is idle, with a stop-permission question pending; do not infer permission
from the earlier approval for the 3090 and 6000D.

**Agent access:** Read this file before diagnosing a VM. The SSH key lives outside
the workspace, so a sandboxed shell can report `Permission denied` even when the
VM is healthy. Use the documented key and current direct SSH address with an
escalated `exec_command`; do not treat that sandbox denial as a remote outage.

## Windows/PowerShell failure checklist (13 October 2026)

These failures recurred during the 30-claim sparse-selection launch. Check this
list **before** diagnosing a VM or retrying a command repeatedly:

1. `vastai` can fail in the workspace sandbox with `FileExistsError` on
   `C:\Users\adidh\.config\vastai`, and reading `~/.ssh/config` can return
   `Access is denied`. This is local sandbox isolation, **not** a Vast or VM
   outage. Run the needed status or SSH command with `require_escalated`. Never
   display the API key or private-key contents.
2. `vastai show instances --raw | ConvertFrom-Json` returns a **top-level array**
   in this CLI version. Do not use `Select-Object -ExpandProperty instances`.
   Select non-secret fields directly: `id,actual_status,label,gpu_name,dph_total,ssh_host,ssh_port`.
3. Direct SSH may reject the default key even when the VM is healthy. Pass
   `-i "$HOME/.ssh/arena_key" -o BatchMode=yes` explicitly, using the current
   host and port from Vast. A successful SSH connection with a remote shell
   syntax error proves authentication worked; fix the command, not the key.
4. PowerShell quoting has broken both local and SSH-remote `python -c` commands,
   and stripped parentheses from remote regex one-liners. Prefer a checked-in
   test script or a tiny transferred script. Use simple remote checks such as
   `pgrep -af python` rather than nested shell quoting.
5. `scp -r` of hundreds of tiny source files was extremely slow. Bundle only
   required source directories into a compressed archive under ignored
   `artifacts/`, `scp` that **one file**, verify its hash, then extract on the VM.
   Do not package `.venv`, `artifacts`, SSH keys, or the whole Git tree.
6. Do not assume the VM's Python lives in `/root/liars_poker/.venv`. Check the
   actual interpreter first; the 13 October 5090 had `/venv/main/bin/python`
   with PyTorch installed. Test imports and one small real traversal before
   launching a long run. Training may write `training.jsonl` for minutes before
   its first `train.log` line; inspect both and the GPU process before calling
   it stalled.
   When a Python orchestrator launches a shell training script, explicitly set
   its child environment's `PYTHON` to `sys.executable`. Starting the orchestrator
   with `/venv/main/bin/python` does not put `python` on the shell's PATH. Report
   a failed child launch as failed on the dashboard; a pre-launch running status
   or an existing tmux session does not prove training started.
7. `show instances` may list a proxy SSH host and port that refuse connections
   while the instance is healthy. Get the current **direct** address with
   `vastai ssh-url INSTANCE_ID` and use that host and port with `arena_key`.
   The 13 October LR pilot connected this way after its proxy port refused.
8. Automatic approval review can exhaust Codex usage even when Vast is healthy.
   A review-quota failure means the attempted command was not executed. Do not
   keep renting or retrying commands; stop idle rentals through the authorized
   interface, then resume with available approvals or user-reviewed access.
9. A dedicated VM-to-VM public key appended only to the evaluator container's
   `authorized_keys` may still be rejected by Vast's SSH gateway. Attach the
   **public** key to the evaluator instance. The current CLI's `vastai attach ssh`
   accepts the public-key text as its argument, **not a filename**; read the `.pub`
   file and pass its contents through a subprocess argument list. Test from the
   trainer. Never transfer its private key
   to the laptop or evaluator.

**Large checkpoint transfers (14 October):** VM-to-VM SCP reached only about
340 MiB in 15 minutes for a 2.1 GiB archive. Do not apply a fixed 900-second
wall timeout and restart the copy from zero. Use resumable rsync
`--partial --append-verify --timeout=120` (inactivity timeout), SSH keepalives,
and SHA-256 verification before removing the redundant source. Show archival
waiting separately from training failure; small policy transfers succeeding
does not establish that multi-GiB checkpoint transfers will finish quickly.
The 15 October policy publisher also stalled: a 34 MB VM-to-VM policy bundle
could not finish within its 180-second SCP timeout, so no new depth-one results
reached the dashboard. It now uses resumable rsync with a longer wall timeout;
check `publisher_status.json` and the evaluator's `incoming/` directory before
assuming that evaluation itself has stopped.
For the current 18-arm allocation screen, **checkpoint offloading is disabled**.
Keep rolling checkpoints on the trainer; transfer only O4 policies/metadata.
The second 69-claim screen (instance `55946349`, direct SSH
`38.64.63.175:23273`, 150 GB disk, approximately $0.6472/hour at rental) starts
ten new arms from scratch. It uses `/root/.ssh/cfr69_screen_publish` locally
on that VM to publish small policies to the evaluator and rsync only logs/status
to the original trainer. Do not copy its private key or offload checkpoints.
Both screens appear on the original trainer's port 18783 dashboard, with a screen
selector. For live Vast JSON, Python `json.loads` plus explicit array/object
handling avoids PowerShell's occasional array-as-one-object projection (all-null
selected fields); an all-null projection is not a failed API request.
The user approved deleting the eight old L/prefix/E rolling checkpoints and
smoke checkpoint files to free local disk, while preserving policies and logs.

This is the operating procedure for an agent working from the local `liars_poker`
checkout. The laptop is the source of truth for code and durable results. A rented
Vast.ai instance is temporary compute, even when its disk survives a stop.

**End-of-cycle rule:** after the requested experiment has finished and its results
have been copied and checked locally, **stop the instance** and report its ID and
status. Never destroy an instance unless the user explicitly asks to destroy it.
Stopping preserves its disk but continues storage charges; restarting may have to
wait for the GPU to become available. Destroying permanently deletes its data.
See [Vast's instance guide](https://docs.vast.ai/guides/instances/manage-instances).

## 1. Define the run before renting

Record the game spec, hypothesis, code revision, trainer settings, seeds, duration
or stopping rule, expected RAM/VRAM/disk needs, evaluation method, output path,
checkpoint interval, and maximum hourly rate. Decide what constitutes a short
smoke test and what files must come home. Check `git status --short`: uncommitted
and untracked code will not appear in a remote Git clone.

Inspect current offers and their **total** hourly price at the intended disk size.
For example, on the laptop:

```powershell
vastai search offers 'cpu_cores_effective>=64 cpu_ram>=120 rentable=true reliability>=0.98 dph_total<=1.0' --storage 50 --raw
```

Choose an on-demand offer unless the user wants an interruptible run. Compare CPU
model, RAM, GPU and VRAM, reliability, direct SSH, disk, network, and price. Check
the account balance. Offer IDs and prices change, so search again immediately
before creation. Disk is set when the instance is created. The CLI's
[`create instance` reference](https://github.com/vast-ai/vast-cli/blob/master/vastai/SKILL.md)
lists the supported flags.

## 2. Authenticate and create

The user creates the API key in the Vast console and stores it locally with
`vastai set api-key`; never ask them to paste it into chat or put it in this repo.
Use `vastai show user` to check access. Ensure a local SSH **public** key is
registered before renting. Keep private keys on the laptop.

```powershell
$created = vastai create instance OFFER_ID --image vastai/pytorch:@vastai-automatic-tag --disk 50 --ssh --direct --cancel-unavail --label liars-poker-experiment --raw | ConvertFrom-Json
$created | Select-Object success,new_contract
```

Replace `OFFER_ID` with a freshly checked offer. **Do not print the raw creation
response:** it can contain an `instance_api_key`. Similarly, `vastai show ssh-keys
--raw` can contain private-key fields. Filter to the specific non-secret fields
needed for a check. Do not place API keys in shell history, logs, or experiment
manifests.

Keep the returned instance ID. Poll `vastai show instance INSTANCE_ID` until it
is running, then verify the actual rate and hardware. Obtain its SSH URL with
`vastai ssh-url INSTANCE_ID`. If the registered key is rejected, attach the
local `.pub` key by passing its public-key text to `vastai attach ssh` and retry
after a short delay. Vast may provide both proxy and direct SSH addresses; the
direct address is preferable for large copies and can change.

## 3. Transfer exact code and set up Python

Prefer a committed revision. Record `git rev-parse HEAD` in the run manifest. A
remote clone/pull is convenient **only if it can fetch that revision**; a private
repository needs a narrowly scoped deploy credential. Do not copy a personal
GitHub private key to a rental. Alternatively, package the local source and send
it over SSH, recording the archive hash. This is necessary when work is still
uncommitted. A source archive is a one-time copy: later edits in VS Code on the
VM or on the laptop do not synchronize automatically. Avoid uploading `.venv`,
all of `artifacts`, local credentials, or unrelated files.

On the machine, extract to `/root/liars_poker`, create an isolated environment,
install project requirements, and verify imports. The current machine uses
`/root/liars_poker/.venv/bin/python`; the repository's `requirements.txt` covers
the project packages. Check `torch.cuda.is_available()` and run a tiny operation
on CUDA if GPU work is intended. Also run one tiny project iteration through the
selected traversal path before starting an expensive run. A rented image's name
does not guarantee that its Python environment has PyTorch installed.

## 4. Launch and monitor

Create the run directory **before** piping output to `tee`:

```bash
cd /root/liars_poker
mkdir -p artifacts/RUN_NAME
tmux new -s RUN_NAME
set -o pipefail
.venv/bin/python -u scripts/EXPERIMENT.py --output-root artifacts/RUN_NAME 2>&1 | tee -a artifacts/RUN_NAME/train.log
```

Detach from `tmux` with `Ctrl-b`, then `d`. Reattach with `tmux attach -t RUN_NAME`.
For the 18-claim **CPU** runner, prefix the Python command with
`CUDA_VISIBLE_DEVICES=""`; it intentionally refuses to run when CUDA is visible.
Set each process's PyTorch/BLAS thread count when running several CPU arms in
parallel so their total does not oversubscribe the machine. GPU arms should be
profiled for VRAM before parallel execution.

Use the script's real checkpoint/resume options. Save policies, metrics, and
checkpoints during the run, not only at the end. A `tmux` process survives an SSH
disconnect, **not a host or container restart**. After a restart, inspect the
last valid checkpoint and logs and resume from them. Check progress, disk space,
memory, GPU use, and the account's ongoing cost periodically. Never infer that
the job is healthy solely because the instance says `running`.

## 5. Retrieve and verify results

Copy run logs, manifests, evaluation tables, figures, snapshots, and any
checkpoints needed for future continuation to a local `artifacts` directory.
Use `scp`/`rsync` over direct SSH for large transfers, or `vastai copy`:

```text
vastai copy INSTANCE_ID:/root/liars_poker/artifacts/RUN_NAME/ local:artifacts/RUN_NAME/
```

The [Vast data-movement guide](https://docs.vast.ai/guides/instances/storage/data-movement)
describes these options and notes that proxy SSH can be slow for large copies.
Compare file counts/sizes and open the summaries and plots locally. For a long
run, copy important outputs periodically so a host failure does not lose the
entire experiment. Record the instance ID, code revision/archive hash, command,
package versions, machine details, and any interruptions in the run manifest.

Keep large model files and raw logs under ignored `artifacts/`. Commit curated
experiment documents, small data extracts, and figures under `docs/` when they
are ready for review. Git is for source and reproducible explanations, not a
replacement for artifact storage.

## 6. End the cycle: stop, then report

After verifying the local copy, stop the rental and check its status:

```text
vastai stop instance INSTANCE_ID
vastai show instance INSTANCE_ID
```

Report what completed, where local results live, the checkpoint to resume from,
the instance ID, and whether it is stopped. Storage charges continue while it
exists. **Do not call `vastai destroy instance` without the user's explicit
instruction to destroy that instance.** If a run fails before results can be
retrieved, preserve its files by stopping it and report the recovery path.

Current example (September 2026): instance `53176196` is the 50 GB EPYC 7763 /
RTX 4060 Ti 16 GB rental. Its proxy SSH host is `ssh9.vast.ai:16196`, using the
local `arena_key`. Its price was about `$0.4006/hour` when checked; recheck its
status and rate rather than treating these details as permanent.
