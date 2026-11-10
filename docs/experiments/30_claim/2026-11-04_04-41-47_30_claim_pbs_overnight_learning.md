# Thirty claim PBS learning with repeated local search

## Purpose

Test whether additional training improves a repeatedly resolving agent while
deployment search stays fixed. This scales the PBS18 block-learning work to
the historical five-rank, four-suit, three-card game: 30 claims, 35 rank-count
hands per seat, no EXACT action. All legal raises remain available.

The PBS18 diagnostic found that constructing a policy from only32 hidden
search seeds materially increased its measured full-BR gap. Here a finite
hidden-policy population constructs an approximate attacker, but scored games
use independent randomness from the actual online defender. We do not compile
the full30-claim policy or interpret a small population as the actual agent.

## Recipe

| Setting | Value |
|---|---|
| Local tree | Two public actions; repeat at block boundaries |
| Search |512 full alternating CFR+ updates, both seats per update |
| Deployment | Sample post-update iterate with weight proportional to iteration |
| Leaves | Shared value network; calls evaluated exactly |
| Initialization | Zero output layer; no oracle or blueprint supervision |
| Model | Rich PBS features, three512-wide SiLU layers, two35-hand outputs |
| Collection |16,384 starting trajectories per frozen-network round |
| Exploration | One selected player per block, uniform legal action probability0.25 |
| Fitting |2,000 Adam steps, batch1,024, initial LR0.00015 |
| LR within fit | Cosine decay to20% of initial rate, as in the18-claim recipe |
| Adam state | Persistent across rounds; restore matching moments if validation selects an earlier fit |
| Replay | Latest four rounds; half fresh and half older fit mass |
| Opening fit mass |5% within each fresh/older partition |

At a block boundary, hand-likelihood factors come from the selected strategy,
including hypothetical opponent actions. Actual deals retain their correlated
card-removal distribution. Exploration reaching an all-zero factor uses the
existing uniform fallback; its frequency is logged.

Targets are linearly averaged post-update hand values, including zero-own-reach
hands. The initial root is solved once, then its saved iterates supply many
sampled paths. Later searches are grouped by last claim and actor. PBS-group
validation splits are stable across rounds. Validation selects the model and
its corresponding Adam state together; this is not selection by exploitability.

## Evaluation

The lazy D1 attacker evaluates CALL exactly. For each raise it queries the
defender's response distribution and assumes CALL on its own following turn.
It replans at every actual decision. Each query integrates a fixed128-member
private search population using the defender's own-reach weights separately
for each hand. Beliefs and sampled policies remain matched across blocks.
Counterfactual queries share compatible batched GPU solves.

Games draw fresh deals and defender search choices independently of that
population. The attacker sees its hand and public history, never the actual
defender's hand or private search seed. Thus an inaccurate particle estimate
can weaken the attacker, but its fresh-game score still measures an executable
attack against the randomized defender.

- Routine targets:2,048 games per defender seat,10-minute total evaluation budget.
- Final target:8,192 games per seat,30-minute evaluation budget.
- Each seat receives half the time budget. Completed game counts are explicit;
  budget-limited results must be treated as preliminary.
- Seat intervals:95% Wilson intervals. Gap interval combines two97.5% Wilson
  intervals conservatively. These describe game sampling, not attacker strength.
- Main measured gap:100% minus the two defender win rates. It is not exact
  exploitability and is not clamped to zero.
- Historical reference: the saved30-claim1110-minute O4 policy, evaluated with
  fresh defender randomness. These are head-to-head scores, not exploitability.

The small-game validation compares lazy probabilities against an explicit
own-reach mixture and compares D1 choices against an independent loop over
hands, actions and terminal outcomes. A separate test plays complete games.

## Schedule

Six measured training hours, saving every round. Evaluate around0.5,1,2,4 and6
training hours, plus an initial check. Training time excludes evaluation.
After training, evaluate the final network at512 updates, then compare256 and
1,024 updates and a512-particle attacker. Search comparisons keep the network
frozen. Actual total duration depends on completion counts and budget checks;
the intended allocation is approximately8–9 hours.

Checkpoints contain model, matching Adam moments, four-round replay, RNG states,
completed history and the next evaluation boundary. A PAUSE file stops between
rounds. Models, targets, scores and logs are retained; no old artifacts are
deleted. Training stops on an8-GiB disk guard.

## Efficiency findings

GPU correctness checks matched the existing solver's sampled policies and
post-update targets, including graph reuse with different input beliefs.

On a nonuniform root at claim index8,32 updates:

| Configuration | Simultaneous roots | Roots per second |
|---|---:|---:|
| Small strict-FP32 batch |8|125.6|
| Larger batch, TF32,8192-row inference chunks |256|540.3|
| TF32,65536-row inference chunks |1024|595.4|
| Same, reusing the redundant target backup |1024|865.1|

The sweep included up to2,048 roots and65,536 inference rows per chunk. Higher
root counts plateaued rather than continuing to improve. The short TF32 check
had maximum value difference1.13e-6 and strategy difference9.47e-5; these are
numerical comparisons, not policy-strength certificates.

Additional implementation changes:

- Reuse CUDA graphs for compatible search shapes and input buffers.
- Bound leaf inference chunks independently of the number of root solves.
- Chunk opening trajectory sampling instead of expanding16,384 full policies.
- Reuse the next iteration's first backup for the preceding iterate's target,
  eliminating an otherwise redundant third neural backup. A final backup
  supplies the last target, preserving the target sequence and weights.
- Cache constant truth-feature projections and lazy attacker history queries.

These rates are kernel measurements, not whole-training throughput estimates.
Final optimization timings and end-to-end round times are recorded in the run.

## Files and monitoring

- Research VM58333403, existing RTX5090; separate5v5 VM untouched.
- Run: `/root/liars_poker/artifacts/pbs30_20261104/main/`.
- Launcher: `scripts/start_pbs30.sh`; tmux session `pbs30_main`.
- Runtime: `scripts/pbs30_runtime.py`.
- Training: `scripts/pbs30_training.py`, `scripts/run_pbs30.py`.
- Attacker and fresh-game evaluator: `scripts/pbs30_evaluation.py`.
- Tests: `tests/test_pbs30.py`; GPU gate: `scripts/check_pbs30_final.py`.
- Dashboard: `scripts/monitor_pbs30.py`, port18808, read-only.
- `status.json`, `summary.json`, `events.jsonl` and `run.log` expose progress.

## Launch and final checks

Training started at **05:12 UTC on4 November**. Round1 began with15,435 live
continuations after sampling16,384 opening trajectories. No learned-policy
conclusion yet; the earlier128-trajectory,8-update smoke was a mechanics check.

Six tests passed, including own-reach policy integration, independent D1
action calculations, complete game play, persistent Adam resume, backup reuse,
and duplicate-belief reuse. The saved historical opponent's batched action
probabilities also matched its original policy interface on a CPU check.

GPU atomic reductions initially caused tiny differences between equivalent
search implementations. With deterministic arithmetic, the optimized backup
reuse matched the reference **bitwise for policies and values**. Performance
mode retains ordinary GPU reductions and TF32; numerical equality is not
promised in that mode.

An additional exact-input optimization groups identical belief factors,
solves them once, and selects each original request's sampled iteration from
the trace. No approximate belief merging is used. A128-request duplicate-PBS
test took0.369sec without reuse and0.117sec with reuse (**3.16x**). Its maximum
policy probability difference was0.00269 in performance mode, reflecting
batch-shape/rounding differences. This specialized speedup should not be
multiplied by6.89x and presented as an overall training speedup.

The initial evaluation was deliberately limited to128 games per seat and120
seconds total. P1 exhausted its half-budget before completing a batch; P2
completed128 games. Thus the initial gap is missing, not zero. Routine checks
have600 seconds, final checks1,800 seconds. Completed game counts and missing
results are displayed. Wall-time-truncated samples are preliminary; their
Wilson intervals describe the completed games, without correcting for
time-dependent stopping or finite attacker strength.

Overnight recovery runs in `pbs30_supervisor`: at most three retries from the
last completed checkpoint, preserving model, Adam, replay and RNG state. It
respects deliberate pauses, the8-GiB disk guard and normal completion. There
were108GiB free and ample host RAM at launch. No old artifacts were deleted.

Dashboard: [localhost:18808](http://localhost:18808).

### First complete round, 05:15:58 UTC

Round1 completed and saved a30-MiB resumable checkpoint; round2 started
automatically. Collection took216.36sec for16,326 PBS targets from16,384
starting trajectories. Fitting took10.64sec; total measured training227.00sec.
Thus target generation was about95% of this first round. GPU utilization was
100% during sampled collection checks, with about11GiB VRAM used.

Held-out target RMSE fell from0.88675 to0.34526. Validation selected fit step500
and its matching Adam moments from the2,000-step fit. This measures target
fitting, not improved exploitability. Early/middle/late RMSE was
0.55900/0.27196/0.30822. There were2,732 zero-range exploration fallbacks and
no duplicate-belief rows reused in this collection round; the duplicate
optimization's benchmark gain should not be attributed to this round.

## Sampler failure and correction, 4 November 05:43–05:49 UTC

The first overnight launch was **not reliable**: round2 hit an all-zero action
distribution in `torch.multinomial`. CUDA reported a device-side assertion.
Three automatic retries encountered the same error and stopped; only round1
had been saved. This was not a disk or VRAM failure.

### Fundamental cause

The reused PBS18 sampler checked that each player's range was nonempty, but
did not check the joint mass `sum_xy d(x,y) r0(x) r1(y)`. In the18-claim game,
each player has two cards and every pair of rank-count hands is compatible
with four copies per rank. In the30-claim game, each has three cards: some
hand pairs require five or six copies and therefore have zero deal probability.

Uniform-action exploration can select an action outside the compatible support
of the reference policy. Updating the two factors from that reference strategy
can then leave both nonempty while their joint mass is exactly zero. The next
conditional action distribution is undefined. The initial broad policy did not
expose this; the first trained network produced narrower supports. The initial
smoke and one completed round were insufficient validation for overnight use.

`scripts/diagnose_pbs30_joint_support.py` reproduced the error using the actual
saved `round0001.pt`. Within512 sampled openings it found a last-claim22 state:
P1's only supported hand had rank counts `[0,3,0,0,0]`; P2 supported
`[0,3,0,0,0]` and `[0,2,0,1,0]`. Both individual ranges summed to approximately
one, but every pairing needed at least five rank-2 cards. The legacy CPU
sampler raised the same invalid-multinomial error even with a valid uniform
local policy; the corrected sampler discarded the impossible branch.

### Fix and checks

- Isolate the corrected collector in `scripts/pbs30_sampling.py`; do not alter
  the historical PBS18 code or its saved results.
- Check joint support before sampling and before emitting a boundary request.
  Use FP64 for the small marginal/support calculation to avoid confusing tiny
  positive mass with exact impossibility.
- Drop and count exploratory branches with zero joint mass. Do not fabricate
  a uniform joint belief. Existing zero-individual-factor fallback behavior is
  unchanged, and its count remains separately logged.
- Reject any other invalid action distribution explicitly before invoking the
  CUDA sampler; no general uniform-policy fallback hides genuine policy bugs.
- Nine tests pass, including the18-vs30 compatibility distinction, reproducing
  the old failure, corrected handling, and rejecting a malformed policy at a
  compatible PBS.
- Audit saved round1 targets: all16,326 have positive joint support and finite
  values, so the completed checkpoint remains usable.

Round2 completed at05:49:45 UTC:241.53sec collection,9.16sec fitting,
11,124 targets,25 discarded impossible branches out of16,384 starting
trajectories. Validation selected fit step2,000; persistent Adam step2,500.
Held-out target RMSE0.27181. Round3 started automatically. These are training
and reliability observations, not exploitability results.

Evidence files: `main/joint_support_reproduction.json` and `.pt`;
read-only audit script `scripts/audit_pbs30_saved.py`.

### Compatibility-check efficiency

`scripts/benchmark_pbs30_support.py` measured the joint-support calculation
at about0.17ms per batch for128,1,024 and2,048 PBSs, including host
synchronization and contention with the running training job. The35x35 deal
matrix has45 impossible entries out of1,225; these already have zero weight.
Dense batched multiplication is appropriate at this size. This check runs
during sampled traversal, not inside every CFR update. Zero own-policy reach
alone is not a reason to delete a hand from counterfactual search targets.

At05:54 UTC, round3 also completed:266.70sec collection, about10.49sec fit,
14,916 targets and11 discarded impossible exploratory branches. Held-out target
RMSE0.21419; Adam step4,500. All42,366 saved targets across rounds1–3 passed
the finite-value/positive-joint-support audit. Round4 is running; checkpoint,
dashboard and bounded recovery are active. This validates repeated training
after the fix, without guaranteeing the absence of unrelated future failures.

## Overnight training complete; evaluation still running (4 November, 13:22 UTC)

The six-hour training budget completed61 rounds and1,088,740 collected PBS
targets. Target generation used5.836 hours; fitting used10.25 minutes. Late
rounds took roughly6–7 minutes, almost all supplying search targets. The saved
model has116,500 retained Adam steps. Disk usage remained44/150GiB, with107GiB
free. All planned final evaluations remain queued; no extra training launched.

The repaired incompatible-belief sampler did not recur in subsequent error
logs. It discarded1,036 impossible exploratory branches across the saved
rounds. There was one further process interruption during the round23
evaluation at08:19 UTC: no Python traceback or explicit kill reason appears
at that point in the run log. The supervisor resumed from the completed
round23 checkpoint; that interrupted evaluation was not included in results.
Do not describe the entire night as interruption-free.

### Value-target fitting

| Round | Measured training hours | Held-out target RMSE |
|---:|---:|---:|
|1|0.06|0.34526|
|7|0.51|0.16775|
|13|1.02|0.12005|
|24|2.17|0.08123|
|42|4.05|0.06835|
|61|6.01|0.05149|

Final early/middle/late RMSE is0.03803/0.08386/0.06883. These are changing
bootstrapped targets on changing replay distributions, not a fixed oracle
benchmark. Better target fitting alone does not demonstrate lower exploitability.

### Evaluation bottleneck and limits

Routine D1 checks were badly unbalanced by seat. Their equal wall-time budgets
usually completed0–48 games with the learned agent in P1, versus976–1,472 in
P2. Building the P2 attacker's hypothetical response queries against a P1
resolver was much slower. Consequently, the reported two-seat gap intervals
are too broad to establish improvement; negative point estimates do not imply
a better-than-equilibrium policy.

| Round | P1 games vs D1 | P1 wins | P2 games vs D1 | P2 wins |
|---:|---:|---:|---:|---:|
|7|0|unavailable|1360|44.632%|
|13|16|43.750%|1472|49.592%|
|24|16|56.250%|1120|50.625%|
|42|48|52.083%|976|45.287%|
|61|16|56.250%|1056|47.538%|

For round61, the routine gap estimate was-3.788 percentage points with the
very broad interval[-30.038,25.426]. This is inconclusive. Against the saved
historical30-claim O4 policy, round61 scored50.260% as P1 (384 games) and49.500%
as P2 (400 games); these small samples also do not establish superiority.

The larger final check was still running at13:22 UTC. Its P1 half-budget
completed160 games; P2 had exceeded3,000. The next priority is more efficient,
adequately sampled attacker evaluation before drawing a learning-versus-compute
conclusion or spending more on training. Local result snapshot:
`artifacts/pbs30_overnight_summary.json`.

## Dashboard repair and evaluation optimization (4 November, 13:26–13:42 UTC)

The dashboard's data endpoint was current, but its served JavaScript had a
syntax error: Python interpreted a newline escape inside the embedded script.
The earlier test incorrectly extracted JavaScript directly from Python source
and therefore missed the rendered-page error. The HTML template is now raw;
`check_pbs30_dashboard.js` tests Python-rendered or HTTP-served HTML. It rejects
the saved broken page and passes the repaired live page, including partial
results, axis changes and zoom configuration. No claim of visual browser
inspection is made.

The historical opponent was verified against the archived selected best
30-claim1,110-minute O4 policy. The laptop archive and VM `blobs.npz` hashes
all match `f476ac7c775b9ec2b30c2d4879133cfe1431b1a99bb945a4fefb92aea6969d9a`.
Its documented exact exploitability is0.017200; this is a reference opponent,
not an exact best-response evaluator of the new policy.

`scripts/pbs30_batched_eval.py` batches action sampling, true-hand policy
gathers, belief updates and terminal scoring. Search requests remain grouped
by public tree shape and retain independent private defender iteration draws.
No search-depth or iteration-count reduction was made. The D1 population now
skips local solves for particles with zero defender own reach for **every**
hand, preserving their slots, seed draws and zero contribution. It does not
discard particles merely because an individual hand has zero reach.

Twelve tests pass, including exact expected outcomes for a known uniform-vs-call
policy, full games with actual search/D1, and equality of mixture probabilities
and attacker choices with/without dead-particle pruning.

### End-to-end fixed-opponent sweep

All measurements used the frozen round61 model,512 search updates, fresh
defender randomness and the historical opponent in both seats. Trial game
counts differ, so these are operational throughput measurements rather than
paired timing experiments.

| Concurrent games | Completed games, both seats | Seconds | Games/second |
|---:|---:|---:|---:|
|64|512|75.34|6.80|
|256|512|38.60|13.26|
|1,024|2,048|96.18|21.29|

The selected batch is1,024. The old fixed-opponent checks produced roughly
2–3 games/second; this is about an8x operational improvement. Larger batches
than1,024 have not yet been timed. D1 speedup is not established by this sweep.

At13:42 UTC the replacement queue started8,192 games **per seat** against the
historical policy, followed by a512-game-per-seat D1 check with128 particles
and dead-particle pruning. These have wall budgets1,800/1,200 seconds, with
actual counts recorded. The old remaining search-budget comparisons were
stopped/deferred to prioritize useful evaluation; training is complete and
all completed evaluation records remain saved.

Queue: `scripts/run_pbs30_eval_followup.py`, tmux `pbs30_eval`, same owner lock.
Log: `main/fast_eval.log`; tuning: `main/batched_eval_tuning.json`. Completed
scores append to the existing dashboard summary and evaluation records.

The old larger final D1 check completed before replacement: P1 won50.625%
(160 games), P2 won48.8883% (4,048 games), discovered gap0.4867 points with
interval[-9.9790,10.9876]. It remains too imprecise to claim a low gap.

## Larger evaluations and interpretation (4 November, 14:03 UTC)

The batched round61 match against the verified historical best completed in
783.98 seconds, with8,192 independent live games in each seat:

| New resolver seat | Win rate | 95% game-sampling CI |
|---|---:|---:|
| P1 |48.9502%|[47.8684%,50.0330%]|
| P2 |48.7793%|[47.6977%,49.8621%]|

The historical reference has a modest head-to-head advantage. These are wins
against a fixed opponent, **not exploitability measurements**. The current
D1 gap remains inconclusive because earlier P1 samples were tiny. Falling
held-out bootstrap-target RMSE establishes improved prediction of the generated
targets; it does not establish accurate equilibrium values or a falling gap.
Earlier checkpoints will now face the same reference with adequate samples,
so we can see whether training improved actual play.

### Queued work

`scripts/run_pbs30_eval_precision.py` waits for the existing evaluator's owner
lock, reloads its completed results, then runs the following jobs serially.
No training is resumed and no completed result is overwritten.

| Policy round | Opponent | Requested games per seat | Total wall cap |
|---:|---|---:|---:|
|61|Fresh-randomness D1,128 attacker particles|8,192|120 minutes|
|61|Historical best|65,536|150 minutes|
|1,13,24,42 separately|Historical best|8,192 each|30 minutes each|

Before these jobs, an end-to-end fixed-opponent sweep tests batches1,024,
2,048 and4,096 and selects the highest completed-game throughput. Each trial
must finish both seats to qualify. D1 uses256 concurrent games and keeps its
attacker/population caches alive across batches; it does not rebuild the
attacker for each game. The search policy stays at512 alternating CFR+ updates
with independently sampled private iterates. Forced final-claim CALL nodes
now return their exact policy/value without unnecessary CFR iterations; this
optimization is restricted to the evaluation search wrapper.

With full counts near50% wins,65,536 games give about ±0.38 percentage points
per-seat95% sampling error;8,192 give about ±1.08 points. D1's finite-particle
approximation and search limitations are **not** included in those intervals.
Timeouts publish actual counts and mark incomplete jobs explicitly. Completed
batches also save partial counts/CIs in separate JSON files, so progress remains
inspectable even before the two-seat evaluation completes.

Thirteen correctness tests pass locally and on the VM, including exact
forced-CALL equivalence for both actors. Dashboard rendered-JavaScript checks
include the new queue display. The confirmed fixed-opponent throughput is
about21 games/second versus roughly2–3 previously; the higher-batch sweep is
pending. **Do not apply this8x speedup to D1:** its hypothetical local solves
remain the expensive part. Dead-particle pruning has so far removed only a
small fraction of those queries.

Monitor: <http://localhost:18808>. Sessions `pbs30_eval` then `pbs30_precision`;
queue plan `main/precision_queue.json`; log `main/precision_eval.log`.

## Precision results and range-evaluation follow-up (4 November, 16:33 UTC)

The completed round61 D1 check used 8,192 games per seat and 128 attacker
particles: P1 wins48.5596% [47.4782%,49.6423%], P2 wins47.7417%
[46.6614%,48.8242%]. Discovered gap3.6987 percentage points, reported interval
[1.2226%,6.1704%]. Runtime3,623.67sec. This is an approximate attacker score;
the sampling interval does not cover finite-particle attacker approximation.

The 65,536-per-seat historical match then completed: P1 wins49.7543%
[49.3716%,50.1371%], P2 wins48.6496% [48.2670%,49.0323%]. Runtime4,567.20sec.

At that completed-job boundary the queue temporarily yielded to the
[range-scoring benchmark](2026-11-04_16-30-00_30_claim_range_evaluation.md).
It integrates the actual private-hand posterior during scoring, without
changing the resolver's beliefs or revealing private seeds to D1. Eighteen
correctness tests pass. The earlier-checkpoint historical evaluations resume
automatically after the bounded benchmark, including if it fails.

## Corrected evaluation queue (4 November, 20:53 UTC)

The completed earlier-checkpoint historical matches showed a substantial early
learning gain, followed by much smaller changes. These are the **previous
numerical protocol's** results; they are retained as observations, rather than
pooled with the corrected evaluations below.

| Round | P1 win vs historical best [95% CI] | P2 win vs historical best [95% CI] |
|---:|---:|---:|
|1|47.263% [46.700, 47.827]|38.903% [38.288, 39.518]|
|13|49.666% [49.241, 50.091]|48.130% [47.678, 48.582]|
|24|50.135% [49.712, 50.557]|48.364% [47.923, 48.805]|
|42|50.071% [49.669, 50.473]|48.832% [48.378, 49.286]|
|61|49.754% [49.372, 50.137]|48.650% [48.267, 49.032]|

Rounds1/13/24/42 used8,192 range-scored public trajectories per seat; round61
used65,536 binary game scores per seat. Their intervals account for their
different estimators. Fixed-opponent performance is not exploitability.

Following the [D1 implementation and numerical audit](2026-11-04_17-35-00_30_claim_integrated_d1_response_service.md),
a new queue evaluates the frozen checkpoints with **512 linearly weighted
local CFR+ iterates, deterministic reductions, canonical numerical batch64,
and GPU belief updates**. The actual defender retains hidden fresh iteration
draws. D1 integrates its fresh local mixture exactly and uses64 conditional
samples for earlier hidden states. Eight-way concurrent queries are disabled.

| Order | Frozen round | Opponent | Target trajectories per seat | Total time budget |
|---:|---:|---|---:|---:|
|1|61|Corrected own D1|4,096|60min|
|2|61|Historical best|8,192|20min|
|3|1|Historical best|8,192|20min|
|4|24|Historical best|8,192|20min|
|5|24|Corrected own D1|2,048|45min|

Budgets are divided equally between seats and checked between completed
blocks; a final block can overrun the budget. D1 starts with64 trajectories
per seat for an early result and then uses256; historical matches use1,024.
All scores integrate the true private-hand distribution and blockers along
each sampled public trajectory. CIs use trajectory-level variance. The
reported D1 gap is100% minus the two defender win rates; it is a discovered
attack gap, not exact exploitability. Intervals exclude attacker approximation.

Construction and scoring use independent seeds. The final policy's saved
attacker cache is reused, but none of the previous smoke-test scores are
included. Completed blocks and all-hand attack decisions persist across
restarts. Each block updates the existing dashboard, including numerical
scores and CIs. Old results remain under their old labels; the corrected win
chart does not join different numerical protocols into one curve.

Runner: `scripts/run_pbs30_corrected_evaluation.py`; session
`pbs30_corrected_eval`; dashboard <http://localhost:18808>.
Artifacts: `artifacts/pbs30_20261104/main/corrected_eval/` and
`main/corrected_eval.log`. A `PAUSE` file inside `corrected_eval/` stops the
queue at the next block boundary. Original evaluations remain paused and no
training is resumed.32 correctness tests cover the underlying scorer/service
and pooled block statistics, including duplicate rejection and partial seats.
