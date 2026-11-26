# Cold SoG-inspired learning with broader supervision and full teacher batches

## Objective

The first SoG-inspired run improved target fitting but did not reduce the own-D1
gap over 18 rounds. User authorized pausing it, testing a better data/compute
recipe, and launching a new indefinite run with an untrained network.

The old run is preserved at `artifacts/pbs_sog_20261120`: round 18 completed and
its checkpoint was saved. A PAUSE marker stopped the worker before further
evaluation. No old artifacts were deleted. Existing unrelated suspended jobs
remain untouched.

## Hypotheses to distinguish

1. Too few distinct relevant PBSs, with repeated inputs consuming teacher work.
2. Tiny realized teacher batches despite a configured cap of 64.
3. Expensive teachers may be unnecessarily expensive, but cheaper labels can
   also be misleading: measure their differences before choosing a budget.
4. Better fit to approximate targets alone may not improve play. Maintain
   actual-policy D1 and fixed-opponent evaluations, including an untrained
   reference. Do not train against hybrid152k or the evaluation attacker.

## Proposed changes, pending finite measurements

- Fresh `augmented_density` network, random hidden weights and zero correction
  output. Initially it represents the exact CALL baseline; no A011 weights or
  previous replay enter production training.
- Capture more **distinct actual frontier inputs** from each growing solve,
  including opening frontier PBSs. Preserve public ply, source, model version
  and ancestry metadata. Do not fabricate hand ranges to fill batches.
- Deduplicate before solving. Persistent queues group by latest claim and actor;
  schedule sufficiently populated groups and use bounded aging to avoid starving
  rare positions. Log realized batches and new versus refreshed labels.
- Prevent cheap terminal positions from dominating the supervision quota.
  Give early frontiers explicit representation without selecting by claim number
  as a substitute for public ply. Claim index still determines batching cost.
- Compare grown teachers at 128/256/512 updates and refresh1/4 on real saved
  PBSs. Compare against longer targets, including a 1,024-update reference.
  Also check a cheaper unexpanded teacher to measure the cost of removing growth.
- Keep the behavioral-policy average, root gadget semantics and actual-policy
  D1 interface. Changes to teacher budgets are algorithmic approximations, not
  claimed bit-identical optimizations.
- Larger replay and more fitting are inexpensive, but monitor baseline error,
  posterior-weighted error, and early-PBS error as well as raw RMSE.

## Required gates

1. Existing terminal/backward-pass, gadget and batch tests remain passing.
2. Training feature/value path matches the fused search inference path.
3. Fresh network is genuinely fresh and returns its stated baseline initially.
4. Deduplication, queue fairness, exact-input holdout and actor/ply metadata tests.
5. Teacher-label bounds, finite values, zero-sum diagnostic and budget comparison.
6. GPU sweep including 128 where memory permits; no CPU fallback.
7. Complete collection → labels → fit → H152/D1 smoke; checkpoint and fresh-process
   resume, with partial phases preserved.
8. Final recipe, timing estimate, disk headroom and live advancement recorded
   before declaring the long run launched.

## Work log

- Old learner PID237136 exited gracefully; its dashboard and artifacts remain.
- Finite pilot `scripts/probe_pbs_sog_v2.py` uses the old replay only for timing
  and target comparisons. It does not seed production data or train a model.
- Corrected the pilot launcher to set the repository working directory explicitly
  before resolving artifact paths. The first attempt exited before GPU work.
- New production recipe and pilot results will be appended below.

## Finite measurements and decisions

The historical checkpoint is used **only for these diagnostics**, not to initialize
the new learner. Sixteen saved PBSs per group were compared with independent
512-update, refresh-1, grown teachers. Differences below are posterior-weighted
value RMSE, on utility scale [-1,1], rather than playing-strength measurements.

| Latest claim | 512-update reference time | 256 updates / refresh 1: time, target difference | 256 / refresh 4: time, difference | 128 / refresh 4: time, difference |
|---|---:|---:|---:|---:|
| 10 | 37.50s | 20.67s, .0433 | 15.67s, .0490 | 9.80s, .0791 |
| 30 | 23.68s | 13.47s, .0352 | 10.36s, .0323 | 6.83s, .0559 |
| 48 | 16.29s | 9.13s, .0036 | 7.41s, .0079 | 4.84s, .0152 |

At claim 30, extending 512 to 1,024 updates still changed targets by .0239.
Removing growth was very fast, but changed the claim-30 target by .0721.
Refresh 4 also substantially worsened the early frozen-leaf-game solve residual.
Decision: retain grown 512-update, refresh-1 teachers before claim 40; use
256-update, refresh-1 teachers after that. This cutoff is a compute/target
stability heuristic from a small pilot, not a statement about strategic ply.

Actual early-tree GPU sweep (claim 10, 256 updates, two growth passes):

| Batch | Seconds | PBS/s | Peak allocated GPU memory |
|---:|---:|---:|---:|
| 16 | 20.55 | 0.779 | 2.81 GiB |
| 32 | 33.19 | 0.964 | 4.91 GiB |
| 64 | 58.29 | 1.098 | 9.50 GiB |
| 128 | OOM | — | — |

These capacity tests repeat real input rows where necessary; repetitions do not
enter training. Allocator reservations and an unrelated suspended job consume
additional memory beyond the reported allocated peak. Batch 64 completed but
required an allocator retry. Production therefore uses 32 before claim 16 and
64 elsewhere. A late-position sweep reached 128 successfully, illustrating why
one global batch size is misleading; that result does not validate 128 everywhere.

## Important coverage change

The old collector sampled the frontier of the **final average strategy**. During
CFR, the network sees different ranges at the individual iterates. The new
collector additionally records those actual inputs at eight points through the
final fixed-tree search phase. It captures a subset of real seat-0 half-step
queries; it does not claim exhaustive coverage of both alternating half-steps
or of the short tree-selection phases. Capturing does not alter search RNG,
policies, regrets, or gadget values. CPU and real-model CUDA policy/target
comparisons are bit-exact with capture enabled versus disabled.

Each recorded input is subsequently labeled by its **own ungadgeted solve**.
Internal gadget values or values from the final average policy are not silently
substituted for that teacher. Public-history ancestry is retained when batched
teachers produce additional frontier inputs.

Sampling mixes 75% joint reach with 25% uniform positive-reach frontier coverage,
without replacement. Exact-input duplicates are removed before expensive
labeling. A persistent queue waits for useful batch occupancy; small groups can
age through after two rounds. Target allocation aims at 45% ply <=4, 35% plies
5–8, and 20% later, subject to availability. Terminal teachers are capped at
20% of a round's label budget. These are supervision heuristics, not an unbiased
estimate of the self-play visitation distribution.

## New production recipe

- Fresh 2,664-input, width-512 `augmented_density` network; random hidden layers,
  zero correction head, exact CALL baseline, fixed global P1/P2 outputs.
- No A011 parameters, old optimizer state, or old replay.
- Played policy: 4,096 opening updates, 512 later updates, two 16-update growth
  passes, 4,096 additional edges, refresh 1, terminal solve at <=10 remaining
  claims. Root-gadget semantics and average-policy construction unchanged.
- 32 public self-play trajectories per round, with compatible private hands
  integrated. Eight intermediate captures per final-phase search, plus final
  average-frontier and visited-anchor inputs.
- Up to 4,096 newly labeled distinct PBSs per round; 32,768 pending candidates;
  65,536 replay rows. Short rounds report the actual count explicitly.
- 2,000 fitting updates, batch 512, persistent Adam at 1e-4, same weighted Huber
  objective. This also changes fitting budget/LR; the restart is a recipe test,
  not a one-factor causal comparison.
- **History-grouped validation:** all captured range variants sharing one public
  history are held out together. Report raw error, posterior-weighted error,
  CALL-baseline error, and errors by ply band. The holdout population still grows
  and changes, so error curves alone do not establish improving play.
- H152: 16 public trajectories per seat every round. Actual-policy D1: 32 per
  seat every two rounds. Both also evaluate the untrained round -1 reference.
  These remain noisy screening panels, with 95% CIs and the established rollout
  controls; H152 is never a training opponent.
- Indefinite loop, phase-aware atomic checkpoint, compact model exports, bounded
  replay/queue, 2 GiB disk guard. Completed evaluation trajectories are retained
  individually. Periodic saves during collection/labeling limit lost work on
  interruption; no existing artifacts are deleted.

Training-vs-fused-inference numerical gate passed in float64 (maximum CF error
8.14e-20) and float32 (3.28e-11). Counterfactual values include small compatibility
masses: the earlier 1e-12 absolute tolerance was too strict for float32. This
was not evidence of different value functions.

Code: `scripts/run_pbs_sog_v2.py`, `scripts/pbs_sog_data.py`,
`scripts/pbs_sog_v2_search.py`. Finite GPU checks:
`scripts/check_pbs_sog_v2_gpu.py`. New dashboard: port **18812**.
End-to-end smoke and launch receipt will be recorded below when verified.


### 2026-11-21 12:51 UTC

Cold learning recipe:

```json
{
  "smoke": false,
  "out": "artifacts/pbs_sog_cold_20261121",
  "updates": 512,
  "opening_updates": 4096,
  "teacher_updates": 512,
  "late_teacher_updates": 256,
  "selection_updates": 16,
  "passes": 2,
  "extra_edges": 4096,
  "refresh": 1,
  "chunk": 16384,
  "terminal_cutoff": 10,
  "games": 32,
  "labels": 4096,
  "batch": 64,
  "min_batch": 16,
  "capture_points": 8,
  "capture_rows": 64,
  "pending_capacity": 32768,
  "replay": 65536,
  "fit_steps": 2000,
  "fit_batch": 512,
  "eval_games": 16,
  "eval_every": 1,
  "d1_games": 32,
  "d1_every": 2,
  "seed": 2026112103,
  "lr": 0.0001
}
```


## Validation and launch receipt

- CPU data/scheduling/capture tests passed, including unchanged policies and
  targets, queue aging, exact-input deduplication, distinct history holdout,
  and ancestry preservation through batched teachers. Existing solver tests
  also passed locally; CUDA-specific invariance was checked on the VM.
- Real-model GPU float32/float64 feature parity and bit-exact capture passed.
- Complete smoke round 0: cold initialization, two public games,128 labels,
  fitting, H152 and actual-D1 scoring. A **new process** then resumed the saved
  optimizer/replay/pending queue and completed round1 and its scheduled scoring.
- Resumed smoke round1:128 additional labels, replay256;66 early/53 middle/9 late;
 54 average-frontier/51 intermediate-search/23 teacher-frontier labels.
  This verifies coverage plumbing, not strength. Its one-trajectory scores and
 20-step fits are deliberately not used as performance evidence.
- Production learner **246759** launched at approximately12:51 UTC on VM61054688;
  dashboard **246842**, port18812. Output `artifacts/pbs_sog_cold_20261121`.
  Initial action is the round -1 untrained-policy evaluation, followed
  automatically by collection, labeling, fitting and scheduled evaluation.
- Disk headroom7.4GiB at launch. Compact initial checkpoint8.2MiB in the smoke;
  replay/queue dominate later checkpoints but are bounded. Atomic writes require
  temporary space; the2GiB guard remains active. No old artifacts were removed.

### Expected timing and interpretation

The batch microbenchmarks do **not** establish a 10x whole-round improvement.
We are deliberately spending the gains on more labels and better coverage.
At512 updates, early teachers can still take roughly1â€“2 seconds per PBS; later
teachers are cheaper. A provisional round budget is roughly45â€“90 minutes plus
evaluation, dependent on the observed claim/ply mix and re-solving during games.
The first full round will replace that estimate. The new dashboard reports
actual batch occupancy, budget-specific PBS/s, training errors and own-D1 gap.

The restart changes initialization, collection, label scheduling and fitting
together. It tests whether this combined recipe learns useful policies. It
cannot by itself assign any eventual gain to one component, and it does not
guarantee monotonic improvement or exact safety with approximate leaf values.


Live verification: browser check rendered all five interactive plots without JavaScript errors; worker246759 is alive and its 4,096-update untrained opening is advancing on CUDA.

## 21 November 13:06 UTC: paused for smaller learning studies

User requested a pause and discussion of smaller, diagnostic experiments before
committing to another long run. The worker saved its checkpoint and exited.
No artifacts were deleted and no replacement experiment was launched.

Round0 had completed18/32 public trajectories in205.3 seconds, capturing6268
distinct pending inputs:3354 at ply<=4,2894 at plies5-8,20 later. Sources:
3703 intermediate-search,2556 average-frontier,9 visited-anchor. These are
correlated search inputs, not6268 independent games. Labeling and fitting had
not started. The candidate queue is available for small matched experiments.

The untrained round-1 own-D1 panel completed in274.9 seconds, excluding its
shared opening. P1 wins43.235% [41.643,44.828]; P2 wins45.742%
[40.520,50.964]. The corresponding gap is11.023 percentage points, with a wide
approximately5.46pp95% half-width assuming independent seat panels. This is a
screening reference, not proof of improvement over the earlier learner.

Proposed discussion: reuse this collection for a bounded target-stability and
cold model-capacity screen, then run small repeated learning cycles only for
the promising variants. Compare strength per unit time, retain history-grouped
holdout, and distinguish fitting to approximate teachers from actual-policy
own-D1 improvement. No settings for these follow-ups are committed yet.


### 2026-11-21 12:58 UTC

Round -1, H152:

```json
{
  "round": -1,
  "opponent": "H152",
  "seconds": 259.3283282662742,
  "scores": {
    "P1": {
      "n": 16,
      "win_percent": 47.014185434654465,
      "ci95": [
        45.21501444060434,
        48.813356428704594
      ]
    },
    "P2": {
      "n": 16,
      "win_percent": 49.192160581274706,
      "ci95": [
        47.77378361577229,
        50.610537546777124
      ]
    }
  }
}
```


### 2026-11-21 13:03 UTC

Round -1, D1:

```json
{
  "round": -1,
  "opponent": "D1",
  "seconds": 274.8580576730892,
  "scores": {
    "P1": {
      "n": 32,
      "win_percent": 43.23522735605042,
      "ci95": [
        41.64267031251412,
        44.827784399586726
      ]
    },
    "P2": {
      "n": 32,
      "win_percent": 45.742036544623964,
      "ci95": [
        40.52007638253471,
        50.96399670671321
      ]
    }
  }
}
```
