# 5v5: fixed-seat value networks, deeper search and modified CFR-AVG

## Purpose and current state

Two independent, indefinite learning runs replace the completed cold-feature
run and paused hybrid trainer. The user requested fixed global P1/P2 outputs,
no square-root likelihood features, comparable evaluation frequency, and
simpler dashboards. No extra machine was rented.

| Branch | Machine | Main change | Dashboard |
|---|---|---|---|
| A | 55757575, former hybrid GPU | Shared full four-ply opening; adaptive deeper later blocks; current-belief CFR+ | [18805](http://localhost:18805) |
| B | 58333403, research GPU | Two-ply modified CFR-AVG, including finite-difference leaf values and average-belief handoff | [18810](http://localhost:18810) |

Run directories are `artifacts/pbs55_seat_A_20261110` and
`artifacts/pbs55_seat_B_20261110`, under `/root/liars_poker` on their respective
machines. There is **no elapsed-time or round-count deadline**. Checkpoints,
disk guards and explicit PAUSE files remain in force.

## Completed reference: cold round28

The old run finished its final evaluation before the research GPU was reused.
These are matches against frozen hybrid74k, **not exploitability**.

| Seat | Win rate | 95% sampling CI |
|---|---:|---:|
| P1 | 50.840% | [49.942, 51.737]% |
| P2 | 48.049% | [47.450, 48.648]% |
| Balanced | 49.444% | [48.905, 49.984]% |

512 public trajectories per seat, private hands integrated, independently
calibrated action controls; 25.73 minutes evaluation. The run produced
339,734 new labels over 28 rounds. Source:
`pbs55_cold_features_20261109/eval_r0028_final_r0028/result.json`.

## Common network and initialization

Both branches start with the **same model, Adam state and 200k-position replay**.
Changing feature ordering and removing square roots does not permit an exact
copy of the previous network's first layer. A common representation migration
therefore fits round28's predictions on its saved PBSs. The replay itself keeps
the original search labels; teacher predictions are used only for migration.

The 512-wide, three-hidden-layer network has **1,602 inputs**:

| Inputs | Count |
|---|---:|
| Latest claim, including empty opening | 70 |
| Player to act, one-hot | 2 |
| P1/P2 likelihood factors | 492 |
| Deterministic hand summaries | 54 |
| Full blocker-corrected P1/P2 marginal distributions | 492 |
| Exact immediate-CALL values for every hand and both seats | 492 |

There is **no actor-relative swap** and **no square-root feature**. Output rows
0–245 always represent P1; rows246–491 always represent P2. The output is an
exact CALL baseline plus a learned residual, followed by the bounded zero-sum
projection. The current player determines the CALL sign, not output ordering.

The first 16k migration updates reduced held-out teacher RMSE from0.4281 to0.1092.
An extension selected a further42,400 updates, reaching **0.08681** (early0.05284,
middle0.09865, late0.08992). This remains an approximation, **not an identical
policy or a playing-strength guarantee**. Both branches share it so their
starting representation is consistent. Adam is then persistent during learning.

Common source: `artifacts/pbs55_seat_common_20261110/initial.pt`.
The transferred lossless bundle is466,391,983 bytes, SHA-256
`bf3ea9ee21f14343ef567cd7c3ad7986b2a27d4c5f343a33308fabd5ceb35ece`.

## A: shared deeper search

The empty public root is solved once per collection or scheduled evaluation.
All trajectory iteration draws are assigned beforehand. As CFR reaches a
requested iteration, that strategy plays the corresponding trajectories through
the block; only their boundary states are retained. We do not store hundreds
of full four-ply strategies or solve the identical opening once per game.

| Public position | Depth | Update budget |
|---|---:|---:|
| Empty opening | 4 | 512 |
| More than16 raises remain, after opening | 2 | 1,024 training;4,096 evaluation |
| 9–16 raises remain | 4 | 512 |
| At most8 raises remain | Up to6; terminal when fewer remain | 512 |

All legal raises remain available. Depth depends on the public position, never
the actual private hand. Odd terminal depths also execute the final forced CALL,
so surviving block boundaries retain the correct player to act.

The generic deeper engine groups CALL computations by claim and chunks neural
inference. It never materializes one hand-pair matrix per leaf. Each half-step
has a separate residual cache; exact CALL values, blocker masses and the
zero-sum projection remain fresh on every update. Residual refresh interval4.

Targets follow the existing convention: the linear average of current-iterate
root value vectors. Sampled play uses the selected current iterate throughout
the block and its induced boundary beliefs.

## B: modified CFR-AVG

Each local solve still has two plies and full legal action support. It keeps
separate linear strategy averages for the two alternating update phases.
At depth two each player acts once, so their own prior reach cancels from
the local strategy average. This shortcut must not be generalized to deeper
trees without own-reach weighting.

The network is queried at the **average-policy leaf PBS**. Let `Qbar_t` be its
counterfactual leaf vector, including the average opponent reach, and let
`W_t=t(t+1)/2`. The regret update uses

```
Qeffective_t = (W_t Qbar_t - W_(t-1) Qbar_(t-1)) / t
             = ((t+1)/2) Qbar_t - ((t-1)/2) Qbar_(t-1).
```

These effective vectors are not clipped to[-1,1]. Their difference can exceed
the utility range. Exact terminal CALL branches use their current exact
counterfactual values. Residual refresh4 remains an approximation in this
branch too; current masses and CALL terms are recomputed every half-step.

Deployment draws iteration `t` with probability proportional to`t`, plays
that **current** pre-update strategy, and passes the corresponding **average**
strategy's belief at the observed boundary to the next solve. Sampling actual
actions and updating modeled beliefs are separate operations. Match scoring
continues to condition the actual joint hand distribution on actual actions.

**Target convention is explicit:** B labels the root using the final averaged
local policy with fresh average-belief neural leaves. It does not train on
unbounded finite-difference gradients or silently reuse A's mean-gradient label.
Thus this is an experimental modified CFR-AVG bootstrap implementation, not a
claim that every detail equals the released ReBeL code. The reference code uses
current-strategy leaf queries in its CFR implementation; the alternative is
discussed in the [ReBeL appendix](https://arxiv.org/html/2007.13544v2#A9).

## Learning and evaluation recipe

- 2,048–4,096 self-play trajectories per round; uniform legal exploration0.25
  on one sampled exploring player's actions.
- B uses2,048 opening updates and1,024 ordinary training updates. Evaluation
  uses4,096. A's deeper budgets are shown above.
- Internal-query labels receive up to35% of collection time; older replay-label
  refresh receives10%, including held-out groups without moving them to training.
- Replay200k; retain50k recent positions; fresh/recent/older sampling shares
  25/50/25%. Existing labels are refreshed as the new method generates data.
- Persistent Adam, LR1e-4, batch1,024, belief-weighted Huber with10%
  counterfactual coverage; up to16k fitting updates with held-out selection.
- First check:128 trajectories/seat after45 minutes of completed training.
  Thereafter256/seat each approximately2 training hours. Checks occur at round
  boundaries. Hybrid74k is used only for evaluation.
- Private hands are integrated; independent public trajectories and fixed
  control coefficients give sampling CIs. A shares its expensive opening across
  the entire scheduled evaluation. Results are never called exploitability.

Only completed rounds advance the training-hours/label counters. The live stage
shows current collection claim, local-search progress, fitting updates or
evaluation trajectories. Both dashboards have numerical score tables, useful
axis titles, major/minor grids and zoom that persists across refreshes.

## Validation and timing evidence

CPU checks cover fixed seat ordering, exact CALL with a cached residual,
refresh1 parity, linear-average handoff, terminal CFR parity, and finite-difference
telescoping with fixed continuation values. A separate evaluator regression
compares claim-order and turn-order scheduling.

Actual5v5 GPU checks cover both actors, nonzero neural residuals, sparse ranges,
CUDA graph versus eager parity, query capture, self-play collection, and complete
matches. No playing-strength conclusions are drawn from the eight-game smoke.

| Timing check | Result |
|---|---:|
| Four-ply opening,4 updates, batch1 | 1.38s;23.05GiB measured peak |
| Four-ply opening,64 updates, collection integration | 17.60s solve;21.98s including setup/traversal |
| Later depth4,16 updates, batch1 | 0.46s |
| Later depth6,32 updates, batch4 | 0.56s |

The batch sweep included8 through256 at early positions,16 through512 in the
middle, and64 through1,024 late. Larger was not uniformly faster; the highest
early/middle candidates ran out of memory. Chosen early/middle/late caps:
**A8/16/256**, **B8/16/64**, further reduced for small groups. These are solver
batch caps, not the number of trajectories collected.

During integration, fixes addressed CUDA graph construction of the actor
feature, a duplicate launch-configuration key, and a forced-CALL evaluator
boundary. B applied the latter at its first saved round boundary and
automatically resumed round 2. A similarly picks up earlier release of unused backup arrays
and evaluation-opening sharing at its first saved boundary. Training data is
preserved. A GPU allocation retry warning motivated the memory-lifetime fix.

## Hybrid pause and verified laptop backup

The published policy is **152,000 updates**. Training had already advanced when
the request arrived; its clean resumable checkpoint is **152,517 updates**.
The old hybrid queue remains paused and is not resumed by either research job.

Local archive:
`artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst`

- 2,963,688,217 bytes (**2.760GiB**),753 files.
- Includes the152k standalone policy, compressed latest resumable checkpoint,
  logs, evaluation summaries, configuration and source needed for resumption.
- Excludes historical policy snapshots and raw game trajectories.
- Whole-archive SHA-256 and every member's size/hash verified on the VM and
  again on the laptop, using bounded-memory streaming.
- SHA-256:`9dba8baa57834e2444c10537d95ee9d8498dac76d8351eb7cd5572bcc27e6357`.
- Receipt and `.verified.json` sit next to the archive. No old experiment
  artifacts were deleted and neither VM was destroyed or stopped.

## Code and operations

### First live learning evidence,00:53UTC

B completed round1 in **19.09 training minutes** and automatically resumed
round2 after installing the validated evaluator fix. It generated6,188 new
labels:3,083 self-play PBSs and3,105 internal-query labels, plus389 refreshed
older labels. Breakdown:12.90min collection,4.55min query labels,1.30min older
label refresh,0.28min fitting. The fit selected1,300 updates; held-out weighted
RMSE fell0.13491→0.13310, and fresh-row RMSE0.12095→0.11012. This establishes
that collection, fitting, checkpointing and resumption work; it is not yet a
playing-strength result. First evaluation is due after45 training minutes.

A subsequently completed round 1 in **41.60 minutes**: 1,032 self-play labels,
286 new query labels, plus 124 refreshed older labels. Collection took 28.30
minutes, query labelling 10.13 minutes, refresh 2.87 minutes, and fitting 14
seconds. The fit was accepted; fresh-target RMSE fell 0.18185 to 0.16740.
Its saved-boundary code update completed and round 2 resumed normally.

The original dashboard misleadingly called query-label counts an evaluation
pool (showing `50 / undefined`) and displayed only completed-round totals.
The monitor now distinguishes the two query passes, includes current-round
labels and elapsed time, and measures event age using the VM's clock. GPU A's
clock offset of approximately 16 minutes is displayed explicitly. Only the
dashboard processes were restarted for this correction; training continued.
Both GPUs are active. Free disk: approximately14GiB on A and81GiB on B.
New runs use bounded replay and rolling checkpoints; no historical artifact
cleanup was needed.

Core modules: `pbs_fixed_seat.py`, `pbs_seat_search.py`, `pbs_adaptive_seat.py`,
`pbs_seat_collection.py`; driver:`run_pbs_seat_dual.py`;
dashboard:`monitor_pbs_seat_dual.py`; launcher:`launch_pbs_seat_vm.py`.
Shared evaluator:`pbs69_claim_order_eval.py`.

Each run keeps one rolling resumable checkpoint, compact model snapshots,
scores and logs. Root data lives in bounded replay rather than accumulating
large per-round exports. The8GiB disk guard leaves checkpoint-write headroom.
Pause by placing`PAUSE` in the run directory; restart the launcher after removing
it to resume. A supervisor waits for an existing worker's ownership lock rather
than launching a competing learner. SSH disconnection does not stop training;
host shutdown or exhausted rental credits still require the VM to be restarted.

Local evidence: `artifacts/pbs55_seat_probe_20261110.json`,
`artifacts/pbs_seat_dashboard_check/result.json`, and the backup verification
receipt. Dashboard browser checks passed on both ports, including drag-to-zoom
and JavaScript-error checks. No new playing-strength result is claimed yet.

## Overnight results: 10 November, approximately 09:33 UTC

Both runs remain active, with no recipe changes made during this review.
A has completed 11 rounds / 7.51 training hours / 31,618 new labels; B has
completed 16 rounds / 7.69 hours / 163,289 new labels. Evaluation accounts for
approximately 10.6% and 13.5% of their completed active time, respectively.

All scores below are against **frozen hybrid74k**, not the archived152k policy
and not an exploitability measurement. The balanced score averages the two
seat win rates. The early checks use128 trajectories per seat; other checks
use256, integrating private hands and using the independently calibrated
control variates. Intervals are95% sampling intervals.

| Arm / round | Training hours | P1 wins | P2 wins | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|
| Previous cold28 | 10.34 | 50.840% | 48.049% | 49.444% [48.905,49.984] |
| A / 2 | 1.43 | 50.631% | 49.153% | 49.892% [48.700,51.083] |
| A / 4 | 2.62 | 51.121% | 47.760% | 49.441% [48.521,50.360] |
| A / 6 | 4.03 | 50.349% | 48.658% | 49.504% [48.522,50.485] |
| A / 9 | 6.11 | 52.122% | 46.734% | 49.428% [48.466,50.390] |
| B / 3 | 1.31 | 51.182% | 48.506% | 49.844% [48.797,50.891] |
| B / 5 | 2.32 | 51.452% | 49.035% | 50.243% [49.390,51.097] |
| B / 9 | 4.18 | 52.991% | 47.885% | 50.438% [49.574,51.301] |
| B / 13 | 6.21 | 51.211% | 49.998% | 50.604% [49.635,51.574] |

Interpretation:

- B has the more encouraging balanced trend, but its latest interval includes
  50%. It is not yet a demonstrated balanced win over hybrid.
- A's apparent P1 gain is offset by weaker P2 results; deeper search has not
  shown an overall gain in these checks.
- B produces about5.2 times as many new labels in comparable training time.
  A's deeper later searches are costly in the current implementation; this is
  also a data-quantity comparison, not an isolated test of the CFR-AVG formula.
- B accepted every fit through round16. Its reported held-out weighted RMSE
  moved from0.1349 before its first fit to0.1084 after its latest fit. A rejected
  rounds4 and5, and its latest RMSE is0.1410. Targets and replay composition
  change, and the arms train against different targets: these RMSEs do not
  establish which model is closer to true game values. B's repeated within-fit
  improvements do show that its network continues to learn its supplied labels.

### Observed latency for one game

No new GPU benchmark was run. The following uses **evaluation groups containing
exactly one PBS**, so batch throughput is not being misreported as user latency.
Timings include local solve setup; model loading, network transport, and an
interactive game interface are not included. These are existing5090 timings.

| Fresh block solve | A | B |
|---|---:|---:|
| Shared empty opening, whole evaluation preparation | 197–201s,512 updates/depth4 | about4.3s per pool,4096 updates/depth2 |
| Early later block, latest claim index<20 | median2.38s;23 observed cases | 3.56–3.85s;only2 observed cases |
| Middle block, claim index20–51 | median1.97s;50 cases | median2.02s;45 cases |
| Late block, claim index52+ | median6.99s;33 cases;range0.002–22.15s | median1.82s;29 cases;range0.08–2.54s |

These indices are zero-based. Near-terminal forced CALLs explain some tiny
timings. A uses512 updates at its deeper blocks and4096 at two-ply evaluation
blocks; B uses4096. Individual policies sample a private linearly weighted
iterate, so a single later solve can stop at its sampled iterate. The opening
timings include preparing/advancing many sampled profiles, rather than a
dedicated single-user opening benchmark.

A's four-ply opening supplies each seat's first two decisions, and later deep
blocks can also supply several decisions. Within an already solved block,
choosing an action is a lookup/sample rather than another search. The fixed
root can be prepared before a game. The evaluator already shares it across
games; a persistent interactive opening cache is not implemented here. Such a
cache must preserve the private iterate mixture and associated block policies
and beliefs, rather than silently substituting one deterministic final iterate.

Evidence: local`pbs55_seat_A_results_latest.json`and`pbs55_seat_B_results_latest.json`
under`artifacts/`, plus the corresponding`*_timing_report.json`files. Read-only
timing extraction:`scripts/report_pbs_seat_live.py`.
