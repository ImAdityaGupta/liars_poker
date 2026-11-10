# PBS18: balanced value training and search-induced data

## Follow-up: convergence diagnosis

This recipe is paused after round03. The fixed-model256-update test finished at
22.5554% gap, versus20.2597% at64 updates. Subsequent work found substantially
better results by preserving local search blocks and increasing their depth;
targeted value-learning refinements are also running. See the
[convergence audit](2026-11-03_15-49-25_pbs18_convergence_audit.md) for the current
method, independent verification and limitations. The original results below
remain historical evidence, not the settings currently being pursued.

## 15:47 UTC update: first completed optimized refinement

Round03 finished at15:30 UTC with67,584 training states. The resumed job took
13.30 minutes: roughly4.2 minutes building labels across all33 groups,
46 seconds fitting, and8.3 minutes constructing/evaluating the16-seed policy.
Logged label-solve time alone was234.57 seconds; policy construction alone
489.41 seconds. Requests were already collected before this restart, so this
does not include fresh request collection. The earlier approximately54-minute
refinement cost has fallen substantially; evaluation is now the larger component.

| Round | Exact gap,16-seed policy | Validation weighted RMSE |
|---|---:|---:|
|00|30.9278%|0.16653|
|01|19.3138%|0.14573|
|02|19.4075%|0.13871|
|03|20.2597%|0.13400|

Round03 seat win rates against their respective exact best responses are
47.0496% for P1 and32.6907% for P2. Accuracy on the fixed validation distribution
continues improving, but policy exploitability does not. These are exact BR
calculations for the finite hidden-seed mixture, not sampled game estimates.

The queued fixed-model comparison (256 rather than64 search updates) is running;
12/16 seeds were complete at15:46 UTC. No final comparison yet. Subsequent
refinement rounds remain queued automatically. The separate5v5 VM is still
unavailable on its host; the local recovery worker continues its bounded retries.

## 15:14 UTC speed upgrade

Round02 finished before profiling:16-seed exact gap19.4075%, validation
RMSE0.13871 (round01:19.3138%,0.14573). Lower value error did not produce
another improvement in policy gap.

The terminal teacher now has a validated fused GPU implementation, about9–11×
faster on matched warmed batches. Local policy construction skips unused value
backups/BR calculations: one identical-scoring whole-policy replay improved
39.20→30.49seconds. Expected full-round time13–16minutes versus about54minutes
is a projection, not yet a completed-round measurement. No target gap relaxation.
The fused solver is used for all beliefs; sparse off-support targets can differ
under arithmetic-dependent tie breaking, so this is not bit-identical supervision.
Twelve tests and converged actual-range comparisons passed.
See [speed measurements and sparse-label caveat](2026-11-03_15-11-39_pbs18_gpu_solver_optimization.md).
New launcher/session:`start_pbs18_fused_queue.sh` / `pbs18_fused_20261103`;
isolated smoke gates resuming labels03 and the existing overnight plan.

## Recovery and first refinement: 3 November14:20 UTC

Research VM58333403 became available and PBS resumed from saved state, in
`pbs18_credit_resume_20261103`. The credit outage interrupted labels02 near
08:11UTC; completed group caches and round01 results survived. The first
refinement had produced a substantial improvement, though still a weak policy:

| Metric | Initial fit | First refinement |
|---|---:|---:|
| Exact16-seed policy gap |30.9278%|19.3138%|
| P1 win against exact BR |38.1437%|45.3217%|
| P2 win against exact BR |30.9285%|35.3645%|
| Fixed-validation weighted RMSE |0.16653|0.14573|
| Fixed-validation early RMSE |0.24413|0.22247|

These matched-policy evaluations use64 local updates, depth2 and the same16
hidden seeds. Improvement supports continuing data aggregation, but does not
establish convergence or safety. The stronger256-update comparison has not
run yet. The unused7.37h of the scheduled window was restored after the credit
outage, with the previous plan preserved; the new no-new-round cutoff is
21:42:28UTC. The5v5 host remains unavailable independently.

## Credit interruption: 3 November13:47 UTC

The user reported depleted credits and topped up. Both retained VMs were
exited/stopped; restart requests were accepted only as queued because host
resources were unavailable. Consequently no newer PBS result can yet be
confirmed beyond the earlier live checks below. Do not interpret the missing
reviews as evidence that training did not progress: the scheduler failed
independently of the GPU experiment.

A bounded local recovery worker retries the existing allocations every120s
for2h. Once PBS is accessible it saves round metrics/evaluations locally,
checks for explicit training failures, and resumes the original/extension
pipeline as appropriate. It restores only unused scheduled wall time lost to
the outage, preserving the old plan. It leaves old meta work paused and rents
no replacements. Local recovery evidence: `artifacts/credit_recovery_20261103/`.

## Latest status: 3 November07:34 UTC

The current run is healthy and generating the first refinement's labels.
Initial fit completed; full16-seed hidden-policy exact evaluation:

| Measurement | Initial fit (round00) |
|---|---:|
| P1 win against its exact BR |38.1437%|
| P2 win against its exact BR |30.9285%|
| Sum-of-seat deficit / exact gap |30.9278%|
| Held-out weighted value RMSE |0.16653|
| Held-out early-claim RMSE |0.24413|
| Training weighted value RMSE |0.11069|

This is still a weak policy. There is both training error and a generalization
gap, especially at early claims. It is too early to conclude whether the
search-induced data/refit loop fixes this. Scores are exact for the finite
16-seed mixed policy, not sampled game estimates. Each evaluation seed took
about39.3seconds: approximately10.5minutes for a complete evaluation.
The PBS GPU was99% busy with111GiB free. The separate5v5 GPU was100% busy,
26GiB free and continuing towards publication26,000; it was not changed.

### Authorized overnight continuation

The user authorized additional work for eight hours. A separate VM-side queue
waits for the original process's owner lock and verifies that round03 completed:

1. Evaluate the frozen round03 model using256 local CFR+ updates rather than64,
   keeping the same16 seeds, depth2 and exact-tail rule. This isolates the effect
   of search compute; save separately under `search256/round03`.
2. Continue rounds04 onwards using the original64-update search recipe, adding
   16,896 terminal-solve labels, refitting8000steps and exactly evaluating the
   16-seed policy each round. Preserve the original validation set and all models.
3. Start no further round after15:33:57 UTC, finishing any round already started;
   maximum round12. The cutoff therefore is not a hard GPU termination time.

The256-update comparison is provisionally about40minutes, inferred from the
measured64-update cost. Teacher retry costs make refinement duration variable.
The earlier1–2hour estimate for the entire initial schedule was too optimistic.
No promise that the learning curve improves: this extends the test of data
aggregation and separately tests insufficient local solving.

Queue: `scripts/queue_pbs18_overnight.py`, launcher
`scripts/start_pbs18_overnight.sh`, tmux `pbs18_overnight_20261103`.
Within the existing iterative artifact directory: `overnight_plan.json`,
`overnight_status.json`, `overnight.log`; create `STOP_OVERNIGHT` to prevent the
next stage/round. The original config is hash-checked and remains unchanged;
the extension is explicitly recorded in the separate plan. It exits visibly
if the original run fails instead of silently proceeding with incomplete data.
Python/shell syntax and source-config/checkpoint preflight passed. Future
handoff and extended rounds have not run yet. All numerical operations reuse
the existing tested pipeline; no active training source was replaced.

The local Codex review scheduler is disabled:06:53 failed in its wrapper,
07:02 failed because the UI conversation already had an active writer.
Neither scheduled review ran. This VM-side queue does not depend on that
scheduler or on the laptop staying connected.

## Why this run

The first PBS pilot had only3628 training examples, sometimes just two random
range examples per early claim/actor group. Its small fixed dataset did not
cover the ranges searched by CFR. Hidden-seed evaluation helped substantially,
but the resulting policies were still weak. Those results do not establish
that PBS value learning is ineffective.

This run expands coverage and repeatedly adds newly searched ranges. It uses
the ordinary18-claim game: four ranks, four suits, two cards each, no EXACT.
Only research VM58333403 is used. The5v5 run is untouched.

## Schedule

| Stage | Configuration |
|---|---|
| Fixed validation |64 fresh PBSs per reachable latest-claim/actor group;2112 total |
| Starting training set |512 per group;16,896 total |
| Initial fit |256-wide, two-hidden-layer centred-residual value network;12,000 Adam steps |
| Refinement |Three rounds, up to512 newly collected ranges per group plus fresh supplements;16,896 labels per round |
| Each refit |8000 steps on the accumulated data |
| Final labelled training rows |67,584 |
| Fit batches / LR |1024; cosine decay from0.0003 to0.00003 within each fit |
| Local search |64 CFR+ iterations, two public actions deep |
| Exact tail |If at most four raises remain, expand to terminal calls instead of querying the network |
| Whole-game evaluation |Exact full BR against16 independently private search-seed policies, with intermediate seed-count scores |

There are33 groups: latest claim0 with P2 acting, and latest claims1–16 with
either actor. The final claim has a forced exact call and needs no learned
target. Random-range coverage is balanced across these groups, including early
ones. Some arbitrary range examples are deliberately off the actual play
distribution; the purpose is to cover counterfactual ranges that search can use.

The experiment is bounded to the initial fit and three refinement rounds.
It does not resume old meta jobs, rent another VM, or modify5v5 training.

## How the labels are obtained

Each requested PBS gets a full remaining-tree tabular CFR+ solve with exact
terminal payoffs. Start at256 iterations; retry only roots whose measured gap
exceeds0.02 percentage points, with four times more iterations, up to16,384.
An unresolved root causes a reported failure, not silent removal of a difficult
early group. The gap is an average exploitability certificate for that PBS;
it is not a uniform bound on every rare-hand value.

We use each hand's exact BR value against the converged opposing strategy as
the approximate equilibrium target. This also assigns meaningful targets when
that hand has zero own reach, where the averaged teacher's action row can be
arbitrary. The posterior-weighted sum of the two BR targets equals the teacher's
signed NashConv. Remove half that small residual from each player's values and,
only if needed, scale both vectors together into[-1,1]. This preserves weighted
zero sum. At the0.02pp gap threshold, the centring correction is at most0.0002
in signed utility. The finite-iteration teacher is not an exact equilibrium.

Label generation uses no Monte Carlo outcomes and no predicted value targets.
The old model is used only to decide which additional ranges to label.

Starting ranges include broad, concentrated and sparse random vectors, plus
perturbed reference-policy ranges. Validation uses independent random ranges
and never contributes training rows. The old pilot's labels are not directly
mixed into the new training set.

## The iterative collection loop

1. Fit the network on current terminal-solve labels. Balance minibatch sampling
   across claim/actor groups, preventing late positions from dominating.
2. Construct and evaluate the repeated-search policy from the actual opening.
   Collect root and boundary PBSs at four intermediate CFR iterates, including
   counterfactual branches. These are search-induced data, not solely states
   reached in sampled self-play games.
3. Also search independent perturbed PBSs to broaden coverage. Bound collection
   per source/seed, remove numerical duplicate ranges and ranges already in the
   training pool. Record actual unique search counts per group; where there are
   too few, fill with fresh broad/perturbed ranges and label them honestly as
   supplements.
4. Obtain new full-terminal targets, measure the old network on these new labels
   **before fitting**, then append them and refit.
5. Repeat evaluation and collection. Compare whole-game gaps at the same seed
   count, alongside fixed validation error and fresh-search-distribution error.

Each PBS has ten conditional hand values per player. Twenty outputs do not
turn one PBS into twenty independent range examples. Training steps repeatedly
sample the accumulated data; they are not counted as newly generated positions.

This is supervised iterative dataset aggregation in a small solvable game.
It does not yet implement bootstrapped ReBeL self-play training. Nor does it
establish a safety guarantee for the seed-conditioned belief handoff.

## Search and evaluation details

Depth2 means P1 acts, then P2 acts, then the value boundary (or vice versa).
Every legal action is expanded at those plies. CALL is exact. Resolve again at
the next actual decision. Independent local root instances now sample CFR
iterations independently, rather than sharing one iteration across a GPU batch.
Iteration sampling has linear weights. The existing0.01% legal-action mixture
defines otherwise unsupported histories and is part of the evaluated policy.

Each player privately selects a complete search RNG seed independently. The
equivalent behavioral policy weights seeded action rows by that player's own
prior action reach. Exact BR attacks that mixture without observing the seed.
The16-seed result is exact for this finite policy; it approximates unrestricted
fresh search randomness. Seed-count curves expose some sensitivity, but there
are no game-sampling confidence intervals. No scores are averages of best
responses that were told the private seed.

The new exact-tail rule, increased search iterations and independent root draws
mean this is a revised recipe, not a controlled data-only comparison to the first
pilot. Within this run those settings remain fixed across training rounds.

## Correctness and speed

The original dataset passed a fresh zero-sum audit (maximum discrepancy below
4e-7 signed utility) and checked targets agreed with independent re-solves.
Nine tests pass on the VM: scalar-reference full BR; terminal solve and batching;
exact-boundary and reach scaling; value-head invariants; independent hidden-seed
realization equivalence and BR bounds; per-root sampled iterates; handwise BR
target identity; collection quotas. A complete small two-round smoke run gates
the real launch. Smoke labels use separate artifacts and are never training data.

Measured full-terminal64-update sweep (includes setup/evaluation):

| Latest claim | Batch | Seconds | Roots/s | Peak allocated GPU GiB |
|---|---:|---:|---:|---:|
|0|4|2.269|1.76|0.65|
|0|32|4.549|7.03|4.16|
|0|64|7.949|8.05|8.10|
|0|128|15.691|8.16|15.79|
|6|512|1.358|377|1.30|
|6|1024|2.090|490|2.33|
|6|2048|3.673|558|4.09|
|6|4096|7.192|570|8.08|

Teacher batches are limited by16,777,216 public nodes times roots, capped at4096
roots. Thus early trees use128-root batches when enough requests exist; later
trees can use larger batches. Labels are cached by group and completed groups
are reused on restart. Save values/ranges, not the large full teacher strategies.
Whole-game evaluations checkpoint their realization accumulator after every seed.

## Tracking and artifacts

The full two-round smoke test passed (labels, fitting, hidden BR, collection,
relabel and refit). The real run started at approximately05:54 UTC and was
verified building its independent validation labels at100% GPU utilization.
No new full-run policy result yet. Rough planning estimate is1–2 hours for the
complete schedule, depending on teacher retries and measured search timings;
this is not a completed runtime measurement.

- Runner: `scripts/run_pbs18_iterative.py`.
- Launch: `scripts/start_pbs18_iterative.sh`, tmux`pbs18_iterative_20261103`.
- Remote root: `/root/liars_poker/artifacts/pbs18_20261103/iterative/`.
- `events.jsonl`, `status.json`, `run.log`: stages, labels, fitting and scores.
- `validation.pt`, `initial.pt`, `trainingXX.pt`: data and provenance by round.
- `requestsXX.json`: unique search versus fresh supplement counts per group.
- `roundXX/model.pt`: selected value model and validation/training metrics.
- `roundXX/evaluation.json`: whole-game scores at each hidden seed count.
- `roundXX/policy.pt`: playable realization-equivalent policy.
- `roundXX/evaluation_resume.pt`: resumable accumulator and collected ranges.

The learned-value and policy artifacts are small compared with the old
continuation-table experiments. The VM had111GiB free before this run.

## Overnight reviews

At the user's request, a local scheduler is set to review results every30 minutes,
starting **3 November06:53 UTC**, ending by14:23 UTC or after its completed-run
review. It resumes the same Codex conversation using the supported CLI. The
laptop must stay awake and connected; GPU training is independent of this watcher.

Automatic approval rejected an initial version that also allowed unattended
repairs. The installed version is strictly **read-only**: fixed SSH commands
fetch logs/resources; Codex runs with`--sandbox read-only` and
`approval_policy=never`. It assesses progress and recommends actions, without
changing training or launching work. The read-only version was approved and
its process/status file verified. The connection and CLI probe passed; its first
scheduled model invocation remains pending until06:53 UTC.

Code:`scripts/watch_pbs18_reviews.py`. Local status, per-review evidence and
responses:`artifacts/pbs18_20261103/reviews/`. The combined review report is
`overnight_reviews.md` in that folder. Create`STOP_REVIEW` there to cancel future
checks. Normal Codex usage applies. No cloud scheduling or VM-local agent was
installed, and no credentials were copied.

### 07:00 UTC correction and continuation authorization

The06:53 timer fired and fetched remote evidence, but the PowerShell wrapper
failed before Codex started. No review actually occurred. The earlier
connection/CLI-help probe had not tested prompt delivery, which missed this bug.
The launcher now invokes Node and the Codex entrypoint directly; an actual
ephemeral model invocation returned the expected probe response successfully.

The user requested reviews that can continue work rather than read-only reviews.
Automatic approval accepted restarting the watcher with `--approve-for-me`:
normal sandboxing and automatic approval review, without a permission bypass.
The replacement process was verified scheduled at07:00:38 UTC, first catch-up
at07:02:38, then every30 minutes until15:00 UTC or a completed-run review.
It may inspect results, repair concrete issues and continue the already-approved
PBS experiment. It must preserve data, leave5v5 alone and not rent/shut down VMs,
delete artifacts, train on the laptop or extend the three-refinement schedule.
Broader experiments remain proposals. The first repaired scheduled continuation
is pending; the actual launcher integration probe has passed.

Status remains `artifacts/pbs18_20261103/reviews/watcher.json`; the new launcher
log is `watcher_continuation.log` in that folder. Per-review logs and the combined
`overnight_reviews.md` remain there. Laptop must remain awake and connected.
