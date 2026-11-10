# Running experiments on rented machines

**10 November 18:01 UTC: GPU B saved round30; evaluation research running.**
B58333403 at179.255.115.6:41237 finished round30 and saved, and remains paused
(`artifacts/pbs55_seat_B_20261110/PAUSE`, explicitly user requested). The tmux
`pbs_rollout_controls_v2` job holds the existing GPU lock, froze round30
with SHA256 verification, passed GPU parity and swept cheap hybrid rollouts,
then runs256 pilot and512 independent confirmation trajectories per seat.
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
