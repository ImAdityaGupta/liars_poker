# 2v3: fresh four-move hybrid CFR+

## Question

Does learning the first two decisions of **each** player tabularly improve on
the neural 2v3 plateau? The parked neural baseline's latest D1 gap is
**0.816% [0.714%, 0.918%]** at update 12,500. This is a restricted-attacker
measurement, not certified exploitability.

## Policy and training

- Same six-rank, four-suit, 2v3 game: 69 claims, no Exact.
- Moves 1–4 alternate P1/P2/P1/P2. Each uses its own trainable tabular regrets
  and average strategy. Neural regret/average networks handle subsequent moves.
- **Fresh default network initialization**, empty replay, zero table regrets
  and average sums. Zero-regret/unvisited rows use uniform legal play. No
  transfer from the parked 2v3 policy, B, M or R.
- All four early decisions and both neural suffixes train together. Preserve
  full first own-decision expansion, then the ordinary 8/8 action-sampling
  schedule. Opponent actions retain the existing sampled traversal.
- Tabular sampled regret increments include inverse sampling-path correction;
  accumulate the entire iteration before clipping. Normalize by own-seat
  traversal count. Average records come from opposing-seat traversals and use
  that traversal count and the existing linear iteration weighting.
- Neural suffix recipe remains the current early D8M-derived setup: unit regret
  records, LR 0.001, 24 regret fitting steps and 6 online average fitting steps.
  O4 fits the **suffix**; publication preserves the tabular averages exactly.

| Completed updates | Intended edges per next update | Publication interval |
|---|---:|---:|
| 0–499 | 1M | 500 updates / 500M intended edges |
| 500–1,499 | 2M | 500 updates / 1B intended edges |
| 1,500 onward | 4M | 500 updates / 2B intended edges |

The ramp depends on this run's own update count, not the age of the queue.
Actual traversed edges can differ from the controller's intended budget.
O4: 5,000 fitting steps, batch 16,384. Evaluate each publication with the
tensor D1 evaluator, 1,048,576 games per seat, both seat scores and gap CIs.

## Storage and implementation

There are 21 own-hand types for P1 and 56 for P2. Increasing public histories
use a combinatorial index; only legal action slots are packed. The four tables
contain **52,632,349 float32 entries**, about **201 MiB per array**. This fresh
implementation needs three training arrays (regrets, pending increments,
average sums), about **602 MiB**, plus indexing and temporary tensors. It does
not retain a fourth seed-policy array. Saved resumable state contains regrets
and average sums; pending increments are empty between updates.

- `liars_poker/training/hybrid_prefix.py`: packed tables, updates and published
  model wrapper. The saved neural policy has a `hybrid_prefix.pt` sidecar.
- The ordinary policy loader attaches that sidecar. Both reference and tensor
  D1 evaluations query the complete hybrid, including its induced ranges.
- Evaluation fingerprints include the table file, preventing accidental reuse
  of scores belonging to a different prefix.
- Standard checkpoints include prefix state. The existing warm batch sweep
  consequently resumes the hybrid too.

## Checks and launch status

**Passed:** exhaustive small-spec packed-index uniqueness/coverage; uniform
legal fallback; aggregate-before-clip; average traversal normalization;
saved hybrid tensor/reference whole-game agreement; actual neural-plus-table
traversal routing; checkpoint resume; O4 publication and policy reload.
The hybrid and rotation test suites passed on the VM CPU while 3v3 continued.

**Scheduled, not yet started at write-up:** the insertion supervisor waits
until the existing 3v3 visit's 75-minute deadline, then requests a clean
checkpoint and restarts the queue with this order:

**3v3 -> 2v3-hybrid -> 2v4 -> 4v2**, repeating, 75 minutes per visit.

Before the hybrid's first training visit, its preflight runs real 2v3 GPU
traversal/publication/evaluation checks, tunes tensor evaluation batches, and
sweeps production traversal batches up to the useful work/VRAM limit. Training
is gated on those checks. It also retunes traversal batches after the first
publication. No GPU smoke or speed result is claimed before that preflight.

VM: 58022207. Root:
`artifacts/showdown_rank6_rotation_20261028/2v3-hybrid`.
Supervisor status: parent `hybrid_insertion.json`; GPU checks:
parent `hybrid_smoke/passed.json`; tuning: parent `tuning_2v3-hybrid`.
Config: `configs/neural_cfr_plus/showdown_rank6_2v3-hybrid.json`.
Dashboard: **http://localhost:18804**, select **2v3-hybrid**. The old 2v3 run
remains parked and selectable. Rho is unaffected.

No hybrid performance result yet. Compare its fresh-run curve with the saved
neural baseline, accounting for training compute and sampling uncertainty.

## First GPU preflight and dashboard correction, 29 October

The insertion succeeded after 3v3's visit, but GPU preflight failed before hybrid
training: the smoke harness had reduced regret capacity to 500,000 records and
the traversal required 992,062. The queue logged this failure and continued to
2v4. No hybrid policy was trained or published by that failed attempt.

The harness now retains production replay capacity. The cold batch sweep also
bounds its fixed root workload using observed regret records per root rather
than forcing a minimum workload that could overflow the buffer. These changes
will be exercised on the next hybrid visit; GPU success is still pending.

The monitor now follows the active allocation by default, retaining explicit
game selection, and shows failed preflights instead of presenting them as merely
queued. Monitor tests passed. 2v4 continued advancing with its scheduled
LR 0.0003, 120 regret-fit steps and 30 strategy-fit steps; it was not paused.

## Immediate switch and successful GPU preflight, 29 October 01:19

At the user's request, 2v4 was subsequently checkpointed and paused. It is now
excluded from the active rotation, which repeats **3v3 -> 2v3-hybrid -> 4v2**.
No checkpoints were deleted. The hybrid visit started at 01:16:32 UTC and has
75 minutes before the next allocation.

The corrected production-capacity smoke passed. Tensor/reference D1 trajectory
scores differed by at most **3.18e-9**. Evaluation batch32,768 was fastest of
2,048 / 8,192 / 32,768, at about134,787 game-seat trajectories/s in this small
smoke. This is a startup benchmark, not a mature-policy throughput claim.

The cold traversal sweep compared256 / 512 / 1,024 / 2,048 batches, bounded by
the useful1,259 roots/seat workload. It selected **1,024**. Actual fresh training
was verified at update152: ~0.62s/update,1M intended edges/update, about12.3GiB
peak allocated GPU memory. The planned ramp and500-update publications remain.

Dashboard18804 now overlays the parked **neural2v3 baseline (25 publications)**
on the hybrid's gap and P1/P2 score charts, including95% sampling CIs. Both use
their own update counts or cumulative sampled edges under the existing axis
selector. Cumulative edges are the more useful compute comparison; equal
updates need not mean equal work. Browser checks passed for all four x-axis
modes. Hybrid results will appear after its first O4 publication/evaluation;
the preflight measurements are not policy-strength results.

## Early matched-compute review, 29 October 01:55

The hybrid is genuinely behind the neural baseline at similar sampled-edge
counts; this is not merely comparing a new run with the baseline's final policy.

| Updates | Hybrid sampled edges | Hybrid D1 gap | Neural sampled edges | Neural D1 gap |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 0.479B | 46.818% | 0.470B | 9.908% |
| 1,000 | 1.471B | 13.490% | 1.463B | 4.962% |
| 1,500 | 2.470B | 6.974% [6.876%, 7.072%] | 2.463B | 3.505% |

At1,500 updates hybrid P1 wins41.216% versus neural43.225%; hybrid P2
wins51.810% versus neural53.270%, each against its own fresh D1. Both seats
lag, although the hybrid gap is falling quickly. Training was advancing around
update1,832 at4M edges/update and1.06 seconds/update, with batch4,096 selected
by the automatic warm sweep. No training or evaluation failure was observed.

A read-only CPU scan of published average tables found all move1 and move2
rows visited,99.16% of move3 rows, and78.84% of move4 rows by update1,500.
The fourth table has2,934,064 hand/history rows; unvisited averages use uniform
legal play. Coverage is an unweighted count, not a measure of game reach or
how accurately visited rows were learned. It does not establish the cause of
the score gap.

Plausible explanation: the neural baseline shares information across histories
and hands, whereas fresh tables must learn each row separately. The average
also retains earlier weak strategies. Unlike the old4v4 fully trainable hybrid,
this run was not seeded with M10/R06 early policies. These are hypotheses;
the measurements do not yet prove a coverage or averaging bottleneck, nor that
the hybrid will eventually overtake neural. Keep the planned next publications
before changing the recipe. Script: `scripts/inspect_showdown_hybrid_coverage.py`.

## Dedicated hybrid training, 29 October03:30

At the user's request, cleanly checkpointed the active4v2 run and changed the
active allocation list to **2v3-hybrid only**. Other games retain their
checkpoints and remain paused/parked. The existing hybrid resumed rather than
reinitializing; observed updates3295->3300 confirm actual progress. Its current
recipe remains4M intended edges/update and O4/evaluation every500 updates.
The scheduler can repeat its75-minute visits, but every visit now runs this
same hybrid. Dashboard18804 and neural2v3 baseline overlays remain available.
