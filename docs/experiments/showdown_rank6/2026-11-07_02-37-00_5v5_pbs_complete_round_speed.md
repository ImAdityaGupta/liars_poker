# 5v5 PBS: complete-round timing with compact values and shared work

## Purpose and status

The user authorised the enabling step and immediate optimisations from the
[next-experiments plan](2026-11-07_02-26-57_pbs_next_experiments_and_compute_scaling.md),
including measuring actual speed across training rounds.

**Completed 7 November at 03:25:56 UTC on research VM 58333403**, following a
02:37 launch. The original round-59 training run remains paused. This is a finite comparison, with isolated
checkpoints under `artifacts/pbs55_round_speed_20261107`. No original policies,
targets or checkpoints are replaced. The existing
[dashboard 18810](http://localhost:18810) has a complete-round comparison panel.

## Changes under test

1. The previously fitted compact 616-input value network replaces the wide
   35,494-input model. It retains full hand-range factors and blocker-corrected
   summary features. Details and prior measurements are in the
   [first speed report](2026-11-07_01-30-00_5v5_pbs_value_search_speed.md).
2. Compatible masses computed for network features are reused to form the
   counterfactual leaf values. Normalised masses are rescaled by the original
   raw-factor sums; zero raw factors still give zero counterfactual mass.
3. During an alternating update, omit the other player's backup when it is
   unused. Training still computes both players' values where required for
   target accumulation. Match evaluation needs only the updating player's
   backup. Both neural output heads remain necessary for output centering.
4. Cache the root compatible masses within each solve.
5. Sweep fixed numerical batches 8, 16, 32, 64 and 128, then select using a
   padding-aware estimate from observed root-group sizes. The opening retains
   batch one. Numerical batch does not depend on a particular query's size.

This is a focused optimisation of the existing two-action solver, not yet a
complete specialised tensor solver. Sparse transforms and stale neural leaf
refreshes are not enabled here. All searches retain 512 CFR+ updates, exact
CALLs, the same private linear iterate sampling and block handoff rules.

## Correctness checks

Four local tests passed before launch. They cover both actor orientations,
sparse ranges, zero factors, tiny factors, exact terminal continuations, padded
batches, solver reset, sampled iterates and 64-update traces in double precision.

GPU checks compare complete 512-update solves at early, middle and late roots.
The full-backup and single-seat-backup versions use the same shared-mass model;
their sampled policies and targets must match bit for bit. Comparisons against
the old compact path separately report differences from mass rescaling.

Mass rescaling is an exact identity in real arithmetic, but changes floating-
point rounding relative to multiplying raw factors directly. Policy and value
differences are therefore measured, rather than described as bit-identical.

Implementation:

- `scripts/pbs_compact_runtime.py`
- `scripts/run_pbs55_round_speed.py`
- `scripts/start_pbs55_round_speed.sh`
- `tests/test_pbs_compact_runtime.py`

## Complete training rounds

Each branch runs three rounds with:

- 128 collection trajectories per round;
- 512 alternating search updates at every solved PBS;
- 2,000 fitting updates, batch 1,024, the existing learning-rate schedule;
- four rounds of replay and persistent Adam within the branch;
- separate saved policies and a rolling resumable checkpoint.

The wide branch starts from production round 59, including its Adam state and
replay. The compact branch starts from the compact model fitted in the previous
screen, with fresh Adam and the same initial replay. This preserves a realistic
wide continuation and measures a plausible compact transition, but it is not a
matched-initialisation architecture-learning study.

Collection, fitting, checkpoint writing, total time, target counts, batch and
peak memory are recorded separately. The same episode counts and per-round
seeds are used. Resulting trajectories and numbers of PBS targets can differ
because the policies differ; per-target throughput is reported alongside the
whole-round speed ratio. The current production round uses 640 trajectories,
so also report the finite screen's smaller collection size explicitly.

## Playing-strength screen

After the rounds, evaluate both final policies against the frozen 74k hybrid,
with 256 public trajectories per seat, exact private-hand integration, matched
public random streams and the existing independently fitted control coefficients.
Report each seat's score and the paired compact-minus-wide difference with 95%
confidence intervals.

This is a short screen for an obvious regression. Wide intervals cannot establish
equal playing strength. Neither these matches nor fitting RMSE measure exact
exploitability. Evaluation wall time is reported separately from training speed.

## Outputs and completion behaviour

Remote directory: `artifacts/pbs55_round_speed_20261107`.

- `summary.json`: settings, microbenchmarks, rounds and evaluations.
- `events.jsonl`, `runner.log`, `status.json`: progress and failures.
- `wide/`, `compact_shared/`: independent round policies, checkpoints and scores.
- Original run's `round_speed_experiment.json`: small dashboard payload.

The finite runner exits after the comparison. The original `main/PAUSE` remains
in place; no automatic production adoption is scheduled. Results and figures
are below.

## Initial results: all six timing rounds complete

**Timing results first recorded 7 November at 03:13 UTC.** All three rounds on
each branch finished before the match screen. The final small evidence file is saved
[here](../../data/pbs55_round_speed_20261107.json).

![Complete collection and fitting round timings](../../figures/pbs55_round_speed_20261107.png)

| Per-round mean, three rounds | Original wide | Compact + shared work |
|---|---:|---:|
| Collection | 445.52 s | 61.48 s |
| Fitting, 2,000 attempted updates | 11.26 s | 11.43 s |
| Total including saving | 457.34 s | 72.98 s |
| PBS targets collected | 182.7 | 153.7 |
| Maximum recorded allocated GPU memory | 6.79 GiB | 4.38 GiB |

Measured whole-round speedup is **6.27x**. Collection is **7.25x** faster by
elapsed time, or approximately **6.10x** faster per collected PBS target. The
branches generate different trajectories and target counts, so the latter is
a useful additional comparison. It still does not match the distribution of
tree sizes exactly. All rounds use 128 trajectories; production used 640.

Most of the improvement comes from the compact representation and its
streamlined inference. The added shared-mass and unused-backup changes improve
matched compact solves by another **1.16-1.21x** at the roots tested. Full
versus single-seat backup produces bit-identical sampled policies and targets.
Mass rescaling itself changes GPU rounding: at the early test root, target
RMSE difference was 0.0141 and sampled-policy mean TV was 9.0%, falling to
0.000049 and 0.0155% at the late test root. These TVs compare sampled iterates,
not complete averaged policies, and do not measure a loss of playing strength.

The batch sweep included 8, 16, 32, 64 and 128. Batch 8 won the estimate for
these small collection groups after accounting for padding and graph setup.
This is not a conclusion that batch 8 is best for a much larger collection.

### Learning limitation discovered in this screen

**Every fit selected step zero on validation, on both branches.** Each fit
really performed its 2,000 updates, but restored the pre-fit model and matching
Adam state because no checked fitting checkpoint improved held-out aggregate
RMSE. Thus these are measured collection-and-fitting cycles, not evidence of
three accepted learning improvements. The final match policies retain their
respective starting weights.

This does not invalidate the speed measurement. It does mean the next learning
recipe needs to address why the validation-selected updates are rejected.
Do not compare the branches' per-round RMSE as if they used identical labels:
their newly collected targets and replay mixtures differ. The previous screen's
matched-data representation comparison remains the relevant RMSE comparison.

## Completed match screen

Both branches completed 256 public trajectories per seat against the frozen
74k hybrid, with exact private-hand integration and independently calibrated
control coefficients. Brackets below are nominal 95% sampling intervals.

![Playing-strength comparison](../../figures/pbs55_round_speed_quality_20261107.png)

| Search/value path | P1 win | P2 win | Evaluation time |
|---|---:|---:|---:|
| Original wide | 51.452% [49.956, 52.947] | 45.321% [43.967, 46.675] | 18m 29s |
| Compact + shared work | 49.102% [47.558, 50.646] | 45.322% [43.868, 46.776] | 2m 13s |

Paired compact-minus-wide differences:

- **P1: -2.350pp [-4.563, -0.137].** This small screen flags a possible loss.
- **P2: +0.002pp [-1.656, +1.659].** No established difference.

Measured match throughput improved **8.35x** at the same trajectory count.
The policies reach different trees, so this also is an end-to-end measurement,
not a claim of identical numerical work.

The original wide network and compact network have different fitted weights,
representations and training histories. The compact path also changes the
floating-point mass calculation. This bundled screen does not isolate the
cause of the P1 difference or prove that the compact architecture is inherently
weaker. The result does establish that equal playing strength cannot simply
be assumed from faster execution. Additional fitting on suitable data and
stronger search are candidates; their effect remains unmeasured.

All fits restored their starting weights, so the match comparison evaluates
the starting wide and compact functions through their respective runtime paths.
It is not a comparison of three successful policy-improvement rounds. A short
investigation of the fitting rejection and training/validation distributions
should precede a long continuation of this learning recipe.
