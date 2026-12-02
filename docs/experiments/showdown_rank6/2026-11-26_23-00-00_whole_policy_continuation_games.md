# Whole-policy test of learned continuation games

Status: **running since 26 November 2026, 23:33 UTC**, on research VM61054688 (one RTX5090). Existing production evaluations remain paused. [Live dashboard](http://localhost:18113/games).

## Question

Does replacing one continuation matrix with a small two-sided continuation game improve a complete policy, once we supply representative training data at every frontier claim?

The motivating result was **one claim**, with varied ranges: fresh-real weighted RMSE fell from 0.16518 for a refitted single M to 0.12978 for the 2×2 game. This is predictive evidence, not a policy-strength result. See [the architecture study](2026-11-26_18-00-00_systematic_pbs_continuation_architecture.md).

## Two matched arms

* **Single M:** exact CALL versus one newly fitted continuation matrix.
* **2×2 game:** exact CALL, A, or B for the player to act; the opponent chooses hidden X or Y by their own hand. Four bounded payoff matrices encode AX, AY, BX, BY. The opponent does not observe A/B. Both latent choices are updated with the outer CFR+ iterations, with no nested solve at every leaf.

Matrices are fixed during each policy solve. Strategies in the small leaf game respond to both ranges. All payoffs are bounded to [-1,1], and both value heads come from the same zero-sum game.

## Data and fitting

1. Audit the actual frontier claims of the full four-ply opening and subsequent solver.
2. Build empirical range banks from saved PBS inputs. Historical fixed-profile targets are **not** reused as optimized labels.
3. Mix and tilt those ranges, independently solve each resulting PBS, and retain both per-hand value vectors. Canonicalize the seats using the symmetric game's player-to-act convention.
4. Start with **128 training PBSs per claim**, then expand to **512**. Keep validation anchor histories separate and retain unperturbed held-out ranges as an additional check. Explicitly report claims with too few empirical anchors.
5. Teachers: two initial plies plus 16,384 selectively added edges, 512 CFR+ updates. Check selected batches at 1,024 updates. Teacher action sets are selected from training inputs, never from validation targets.
6. Fit both arms from the original projected M: Adam 0.0003, gradient clipping 5, regularizer 0.001, and equal contributions from supported-hand and posterior-weighted squared error. Initial fit 8,000 updates per claim; expanded fit 32,000. The game fit solves its small leaf game for 64 inner updates and checks selected models at 256.

The loss differentiates payoffs at the solved profile; it does not differentiate the equilibrium strategies. This matches the promising prototype. Mode separation is measured, not enforced with an arbitrary diversity penalty.

## Complete policies

* Uniform **four-ply opening**, **8,192 CFR+ updates**, linear own-reach averaging.
* Commit to the covered tree until its frontier. No re-solving at an intermediate covered decision.
* Subsequent solves: two plies plus 4,096 edges, two growth stages with 16 selection updates, then 512 final updates.
* Existing root gadget, alpha 1, and terminal cutoff retained.
* Both players' latent best responses must be included in the new game's exported handoff bounds.
* Cache each frozen opening once. Store losslessly compressed playable plans; do not retain multi-GiB opening training buffers.

## Evaluation and progression

Own D1 (N=0) and minimum-raise twice then own D1 (N=2), in both seats. Publish an initial 16 trajectories per seat/panel, then 64. After both data stages, top up to 128 and 256. Use the existing private-hand integration and hybrid-policy control variates. Report P1 and P2 win rates and their confidence intervals separately, alongside gap and paired differences. For N=0, also cache exact opening integration and replay suffix-only controls; subsequent precision top-ups reuse this work. N=2 keeps the standard integrated-hand estimator.

The queue progresses through initial collection → fits → opening builds → evaluation, then expanded collection → fits → builds → evaluation. Each data batch and finished game is durable. A failed stage must not advance to the next one. No old queue resumes automatically.

## Efficiency and resource gates

* GPU fused latent-choice kernels, grouped matrix contractions, CUDA graphs, bounded export memory.
* Check against an unfused reference, including both seat conventions, zero-sum consistency, BR bounds, and export/reload identity.
* Sweep full-opening leaf batches through 65,536 and teacher batches on the high side before choosing production settings.
* Before implementation the VM had only **559 MiB free**. The user explicitly approved deleting the obsolete Call/M opening checkpoint and four raw C2/C4 opening-attacker caches. Exactly those five files were removed, releasing about **9.7 GiB of nominal file bytes**. No other artifacts were deleted. The launch gate measured **9.06 GiB free** after smoke artifacts.
* Four new compressed playable openings are budgeted at roughly 1 GiB each, plus compact fits and labels. Only one rotating optimizer checkpoint per arm/data stage is retained. Disk guards run before each stage, with a 2 GiB minimum before opening export; a guard waits visibly rather than discarding artifacts.

## Work log

### 23:00–23:10 UTC — integration

Implemented a separate 2×2 frontier engine. Each iteration updates A/B and X/Y alongside the real public actions. Export explicitly includes latent best responses for **both** players; the old single-M export only needed a frontier best response for the acting player.

Small GPU checks and full-size timing are in progress. No strength result yet. The first check found a missing `metrics` field in the test fixture, before export comparison; the fixture was corrected.

### Validation and efficiency results before launch

The full opening contains **1,024,235 edges**, with neural-free continuation-game frontiers at **65 claims, 3–67**. This is the actual production size, not a miniature timing extrapolation.

| Component | Measured choice | Result |
|---|---|---|
| Single-M opening | 16,384 leaf rows/batch | 0.05908 s/update; 8.1 min for 8,192 updates; 9.06 GiB peak |
| 2×2 opening | 8,192 leaf rows/batch | 0.08754 s/update; 12.0 min for 8,192 updates; 13.68 GiB peak |
| Teacher, claim 8 | 96 PBSs/batch | 0.482 s/label estimated at 512 updates; 27.13 GiB peak |
| Teacher, claim 26 | 96 PBSs/batch | 0.445 s/label; 23.44 GiB peak |
| Teacher, claim 48 | 128 PBSs/batch | 0.378 s/label; 22.69 GiB peak |
| 2×2 fitting | 64 independent claims together | 26.64 ms/group update, versus 3.42 ms for one claim: **8.2× throughput per claim** |
| Single-M fitting | 64 independent claims together | 0.711 ms/group update: **17× throughput per claim** |

Opening sweeps covered 8,192–65,536 leaf rows; teacher sweeps covered 16–128 PBSs. Early 128-PBS batches exceeded the projected memory budget and were skipped. Teacher inspection previously materialized all node/Q/BR arrays; it now reuses a value workspace and retains only the two root value vectors and root BR values. This enabled much larger batches without changing targets. The fitting speedup comes from grouped matrix operations and CUDA-graph Adam; claim parameters and optimizer states remain independent.

Correctness checks passed for both actors, eager versus fused kernels, graph versus eager execution, zero-sum consistency, latent best responses, handoff bounds, export and reload. Maximum normalized value differences were **1.79e-7** and **4.21e-6** for the two actor conventions. Grouped fitting matched the reference to **1.62e-6**. These are float32 tolerances, not bitwise requirements across different kernels.

The end-to-end smoke built and reloaded a full-size opening, then completed N0 and N2 games in both seats, including genuine later protected solves. Exact-opening precision replay also passed. A real claim-26 fit was saved and resumed with Adam state and CUDA RNG restored. Smoke scores are excluded from the production dashboard and cannot support a strength claim.

### Label quality and coverage

At claim 26, continuing the teacher from 512 to 1,024 updates changed target values by **0.00272 posterior-weighted RMSE**; the mean local solved-game gap fell from **0.000626 to 0.000217**. The first production check at claim 3 gave target drift **0.00276**, with gap **0.00310 → 0.00125**. These checks address convergence inside the approximate teacher tree, not the accuracy of its continuation model or full-game exploitability.

Initial collection requests **14,366 PBS labels**: 8,320 training positions, 4,160 validation positions, and 1,886 real-range checks. Expansion reuses these and adds 24,960 training positions, for **39,326 labels total**. Each label has two vectors of 246 values. Claim 3 has only one empirical public history, so its perturbed validation ranges do **not** establish generalization across histories. The remaining claims have broader anchor banks. Split provenance is retained in `data/manifest.json`.

The teacher has a fixed original-M continuation, whereas the student will be used in a changed policy. Consequently, better held-out error alone is not sufficient: the own-D1/N2 comparisons are the decisive next evidence. The 512-data fits restart from the same original initialization, so they compare larger datasets/fitting budgets without inheriting the initial fit's optimizer history.

### 23:33–23:38 UTC — production launch

Supervisor364278 launched collector364279. The first production claim completed, then claim4 advanced; GPU utilization was100% at the live check. All previously paused production queues remain paused. The staged supervisor contains38 tasks: initial collection/fits/builds/16-then64 scoring, expanded collection/fits/builds/16-then64 scoring, then128/256 precision top-ups for both arms and both data stages. It stops after those scheduled panels; no unrelated old run resumes.

Allow roughly **2–3 hours to the first policy scores**, based on the measured label throughput plus fitting and opening builds. This is a planning estimate: tree construction, terminal claims and variable-length evaluation games affect elapsed time. The expanded collection adds several more hours; scoring time is especially dependent on later resolves.

The local dashboard tunnel was restored. Browser checks passed for live data, labelled axes, zoom retention across refreshes, narrow-screen layout and absence of JavaScript errors. Production strength panels remain empty until genuine evaluations finish.

## First production results — 27 November, 04:00 UTC

The128-training-PBS stage has completed collection, both fits, both8,192-update openings, and64 trajectories per seat on each attacker. The512-training-PBS expansion is running. There are **20,318 saved labels of39,326** at this review; the collector's sequential-pass counter undercounted already-saved initial-stage labels at later claims. The dashboard label card now counts retained files instead. GPU100%, disk6.52GiB free. The research queue itself is unchanged.

### Prediction: a broad improvement, not just the original single-claim result

These are mean per-claim posterior-weighted RMSEs of the selected checkpoints, evaluated with256 inner updates. They are not frequency-weighted errors over played games.

| Evaluation set | Single M | 2×2 game | Relative reduction |
|---|---:|---:|---:|
| Perturbed validation ranges,65 claims |0.09095|0.07960|12.5%|
| Unperturbed saved ranges,64 claims with independent histories |0.15405|0.13639|11.5%|

The game wins on63/65 validation claims and60/64 independent real-range test claims. Both acting-player and other-player predictions improve. Thus the one-claim result transfers broadly within this benchmark. It does not isolate the benefit of strategic structure from the game's fourfold parameter count.

There is still a material distribution mismatch: prediction error on unperturbed saved ranges is about70% higher than on perturbed validation ranges for both models. This may partly reflect intrinsically harder/narrower beliefs; it is not proof that perturbations cause the error. But it motivates mixing untouched observed ranges into training, rather than assuming more of the same mixed/tilted ranges will solve everything.

The2×2 game selected the final8k checkpoint on57/65 claims, versus35/65 for single M. Its claims3–66 validation curve still fell0.08378→0.08108 from6k to8k, while single M was nearly flat0.09441→0.09432. More fitting remains plausible; it is not guaranteed to yield proportional playing-strength gains. Increasing the small game's evaluation solve64→256 changed mean validation RMSE only0.07954→0.07960, so inner-solver underconvergence is not the apparent bottleneck.

### Whole-game scores

64 trajectories per seat/panel. N0 uses exact opening integration and suffix controls; N2 uses integrated private hands and rollout controls. All figures below are percentages, with95% sampling intervals; gap is in percentage points.

| Model | Attack | P1 win% [CI] | P2 win% [CI] | Gap pp [CI] |
|---|---|---|---|---|
| Single M | Own D1 |48.267 [47.088,49.447]|50.505 [50.253,50.757]|1.228 [0.022,2.434]|
|2×2 game|Own D1|48.876 [47.949,49.804]|50.676 [50.402,50.950]|0.447 [−0.520,1.415]|
| Single M | Minraise twice, then D1 |51.483 [48.418,54.549]|48.484 [45.925,51.042]|0.033 [−3.960,4.026]|
|2×2 game|Minraise twice, then D1|51.139 [49.434,52.843]|48.970 [46.261,51.679]|−0.108 [−3.309,3.092]|

The ordinary-D1 point estimate favors2×2 by0.780pp of gap, but the difference remains unresolved. The paired standard-estimator changes are P1+1.539pp[−0.613,+3.690], P2+0.251pp[−1.320,+1.821]. These paired differences use the standard estimator and must not be presented as differences of the exact-opening table's point estimates. N2 has no meaningful separation yet.

Only4/6 sampled P2 suffix observations contribute to the game/dense N0 exact-opening residual estimates; the narrow-looking P2 intervals need confirmation with top-ups. Negative gaps are possible against these restricted attackers and sampling estimators; they do not prove Nash equilibrium. No claim of improvement over C4/G100 follows from this small matched comparison.

### Actual time spent

| Stage | Measured elapsed |
|---|---:|
| Initial collection after reboot/resume |81.0min, plus pre-reboot work|
| Single-M fit |20.5s|
|2×2 fit|4.47min|
| Single-M opening build/export |8.64min|
|2×2 opening build/export|12.54min|
| Both models, N0/N2,64/seat including startup |31.6min|
| Both exact-opening precision replays |43.9s|

Thus data collection dominates; fitting is already cheap enough to test longer schedules without a new data run. Richer leaves have not made whole-policy evaluation substantially slower in this sample.

### Overnight recommendation — discussion, not an additional launch

1. Finish the already-running512-PBS/32k-fit stage and its policies. Then finish the scheduled128/256-per-seat top-ups for both data sizes. This is roughly5–7h of useful remaining work from this review, with most uncertainty in evaluation duration. The larger stage changes both data size and fitting steps, so its improvement alone cannot identify which helped.
2. A cheap follow-up is128-PBS fitting to32k on the same saved data. It isolates extra fitting from extra data. Preserve the8k bank and policy. This requires roughly15–20min for fitting, plus an opening/evaluation only if we choose to test the resulting policy.
3. The next substantive data arm should mix untouched observed training-anchor PBSs with perturbed ones, keeping validation/test histories separate. Independently label those original training ranges; do not recycle old incompatible labels or train on the held-out real test set. Keep the same2×2 architecture initially. This targets the largest visible data-quality warning.
4. Once a leaf bank earns a credible win, test it with C4-style opening expansion. Bigger trees now would confound the leaf comparison and use more storage.

Raw review, per-claim results and stage timings: [saved review JSON](../../data/pbs_continuation_review_20261127.json). No new training arm or queue change was launched during this review.

## Reproduction and saved evidence

### 27 November: final-policy queue supersedes blanket top-ups

The user approved finishing the expanded comparison and then constructing one
large G50 candidate automatically. See the [final candidate plan and engineering
log](2026-11-27_04-40-00_final_continuation_g50_candidate.md). The queue was paused
for validation, retaining completed collection rows. The old blanket top-ups
are replaced by bounded architecture selection, a uniform-four-ply +2M-edge
opening at8192updates, and final N0/N1/N2/G50/H152 evaluation. The richer leaf
engine requires pinned-host average accumulators at this size; its measured
8192-update cost is about3.1h. Both architectures and all old playable policies
are preserved. The approved obsolete-artifact cleanup reclaimed20.285GiB.

### 27 November, 00:53 UTC — reboot recovery

The dashboard outage was accompanied by a VM reboot around23:50UTC: all old worker/server processes were absent, with no Python failure recorded. Restarted the dashboard and this experiment's supervisor. **All1,382 completed labels survived**; only claim10's in-flight96-PBS batch needs recomputation. Verified a fresh128-update event and100% GPU utilization. Browser checks again passed for live data and preserved zoom. No unrelated experiment was restarted and no files were deleted. The earlier wall-clock ETA moves back by the interruption.

* Output directory: `artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126` on the VM.
* Local [validation/timing receipt](../../data/pbs_continuation_games_20261126.json): tolerances, full sweeps and production code hashes.
* `data/manifest.json`, per-claim `inputs.pt`, `tree.json`, per-row labels and selected `stability.json`: collection provenance and resumability.
* `fit128` / `fit512`: curves, selected per-claim matrices, compiled banks and rotating resumable fitting state.
* `policy128` / `policy512`: compressed openings, policy identities, atomic game records, standard scores and exact-opening precision caches.
* `queue.json`, `worker.json`, `events.jsonl` and per-task logs: live ownership and progress. Completed stages are durable; a failed stage does not silently advance.
