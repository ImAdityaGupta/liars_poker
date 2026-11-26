# Half-mixture follow-up: matched scores and broader teachers

## Status

**Complete at15:36 UTC on15 November**, after97.8 minutes. GPU B is idle;
old training remains paused. Both GPU parity checks passed with exactly zero
policy difference. The model tested was **round4**, saved09:59, at512 updates
and128 evaluation trajectories per seat per arm.

The local mirror stopped receiving fresh files during the run; this was a
monitoring failure, not a stalled GPU calculation. At23:02 UTC the remote
worker was confirmed complete. The97KiB results/report/figure archive was
downloaded and its SHA256 verified. The live dashboard shows complete:
<http://localhost:18810>. No additional training was automatically queued.
The earlier overnight results are in the [overnight review](2026-11-15_11-50-00_5v5_half_mixture_overnight_review.md).

## Question 1: did learning improve this particular search policy?

Freeze the latest **completed** compact model from
`artifacts/pbs_half_learning_20261115/model_r*.pt`, recording its hash and round.
Compare it with the identical model whose learned correction is exactly zero.
Both retain the half immediate-CALL / half best-action-against-CALL baseline,
bounded output composition, public beliefs, and blockers.

Both arms use 512 updates, refresh 4, the same tuned batches, a four-ply opening,
two-ply early/middle search, four plies at 13–20 remaining raises, and complete
terminal search at at most 12 remaining raises. Private iterates retain linear
sampling and the existing average-policy belief handoff. This removes the
depth-schedule confound in the comparison with the four-ply CALL benchmark.

Evaluate 128 independent public trajectories **per seat per arm** against
hybrid152k. Integrate compatible private deals exactly, and use the existing
independent hybrid-rollout action controls with a predeclared coefficient of 1.
Report individual P1/P2 win rates and 95% CIs first, with paired differences as
supporting evidence. These are fixed-opponent scores, not exploitability.

The zero-correction arm skips dense inference using an exact zero-output
module. It retains feature construction and output composition to isolate the
correction. CPU value parity and GPU policy parity must pass before scoring.

## Question 2: can the same teacher budget cover more actual frontier queries?

Freeze the latest saved capture; do not spend another collection round first.
Compare the existing sampler with two breadth-first variants, each nominally
300 seconds with the existing 50/30/20 source allocation. Teacher depth and
updates, frozen model, and captured query pool remain the same.

The old sampler shuffles public `(last, actor)` groups, then exhausts one group
before moving on. Under a wall-time cap this can label very few groups. The new
sampler precomputes a queue which visits each available group once before
revisiting any. Within a group, uniform and reach-based queries alternate.
Group ordering uses the captured frequencies with equal total weight for the
two query types. This deliberately trades some frequency weighting for coverage.

We test initial batches of 8 and 32, subject to the existing safe batch caps.
This measures the cost of rebuilding solver graphs and sacrificing batching;
broader sampling is not automatically faster or better. Time limits remain
soft for an as-yet-untimed batch. The log records actual time and overshoot.

Report, separately by source: rows, distinct public histories, distinct
`(last, actor)` groups, largest-group fraction, query ply, and query type.
Repeated captures of one history are not counted as additional histories.
No training sampler is changed until this real GPU comparison is reviewed.

## Execution and artifacts

- Finite worker: `scripts/run_pbs_half_followup.py`.
- New sampler: `scripts/pbs_diverse_supervision.py`.
- Output: `artifacts/pbs_half_followup_20261115/`.
- Each evaluation arm and teacher arm is saved independently; partial cohort
  scores also survive interruption. Restart skips completed arms; it rebuilds
  an interrupted arm rather than silently treating its partial scores as new data.
- The previous learner remains paused, preserving its checkpoint and buffers.
- CUDA is mandatory; no research workload falls back to the laptop.
- A GPU lock and zero-shortcut policy gate precede evaluation.

Expected work is roughly an hour or more, dominated by the learned shared
opening and subsequent searches; this is a planning estimate, not a new timing.
The teacher pilot adds about 15 minutes plus measured batch overshoot. Results
will be appended here by the finite worker. Further training should depend on
whether the matched policy scores and supervision coverage justify it.

<!-- LIVE FOLLOWUP RESULTS -->

## Measured results

These are fixed-opponent win rates against hybrid152k, **not exploitability**.

| Policy | P1 wins, 95% CI | P2 wins, 95% CI | Minutes |
|---|---:|---:|---:|
| latest_correction | 49.603% [49.046, 50.159] | 40.040% [39.140, 40.940] | 36.2 |
| zero_correction | 49.050% [48.505, 49.594] | 39.538% [38.541, 40.535] | 35.1 |

### Teacher sampling

Same frozen queries, weights and teacher settings; nominal wall-time budget per arm.

| Sampler | Total rows | Opening rows | Opening public histories | Opening `(last, actor)` groups | Largest opening group | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| original | 143 | 64 | 62 | 1 | 100.0% | 537.5 |
| breadth8 | 240 | 120 | 120 | 17 | 6.7% | 531.4 |
| breadth32 | 424 | 240 | 237 | 10 | 13.3% | 505.2 |

More groups is evidence of broader supervision, not yet evidence of a stronger trained policy.

![Matched individual-seat win rates with 95% confidence intervals](../../figures/pbs_half_matched_followup_20261115.png)

## Interpretation after completion

1. **The correction did not create the large P2 weakness.** With the exact
   same search schedule, zero correction already scores39.54% as P2, versus
   round4's40.04%. The half-mixture cutoff and/or this depth schedule already
   produce the deficit. The historical four-ply CALL benchmark also changes
   middle-game depth, so this test does not separate those two causes.
2. **Learning helped modestly.** Paired gains are+0.553pp P1 (95% CI
   [-0.116,1.221]) and+0.502pp P2 ([-0.116,1.120]); the seat-balanced gain
   is+0.528pp ([0.072,0.983]). Individual-seat gains remain uncertain.
3. **The supervision concentration is real and fixable.** Breadth8 covered
   17 opening groups and120 distinct histories versus one group and62
   histories, at essentially the same actual total runtime (531s versus538s).
   Breadth32 produced more labels but less breadth. This changes the teacher
   mix:152/240 and288/424 labels are terminal solves, versus0/143 originally.
   Higher label count is therefore not a matched-label throughput comparison.
   Neither new sampler has yet been used to train and evaluate a policy.
4. **The time guard remains too loose.** All arms requested300s but took
   505–538s because an untimed batch could overrun its stratum's allowance.
   Smaller initial batches or calibrated costs are needed before a long run.

Evaluation took36.2 minutes for round4 and35.1 for zero correction. Action
controls cost only27.8/26.8 seconds and reduced per-seat variance by21.4x/8.8x
and25.1x/7.1x. The zero-correction implementation retains feature construction
and the same search machinery; this is not a speed benchmark for a fully
optimized analytic solver. These are fixed-opponent scores, not exploitability.
