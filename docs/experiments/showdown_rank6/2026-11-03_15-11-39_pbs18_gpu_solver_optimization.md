# PBS18: fused terminal teachers and cheaper policy construction

## Why it was slow

The teacher already batched independent beliefs and captured CFR iterations in
CUDA graphs. Nevertheless, each iteration repeatedly gathered/scattered large
PyTorch tensors for reaches, values, regrets and strategy normalization. High GPU
utilization did not establish efficient memory traffic.

The earliest teacher (latest claim0) has131,072 public nodes. A128-belief batch
therefore contains16.8million public-node instances, each with10 private-hand
entries. This is a full remaining-tree solve, not a single shallow decision.

Recorded timings before optimization:

| Component | Initial fit | Refinement1 | Refinement2 |
|---|---:|---:|---:|
| Label solve batches |40.62min|41.68min|43.48min*|
| Labels at claims0–2 |34.94min|34.22min|36.38min*|
| Network fit |1.79min|1.21min|0.73min|
|16-seed policy construction/evaluation |10.48min|10.50min|10.36min|

*Refinement2 includes work repeated after the credit interruption. These are
logged component seconds, not wall time including downtime or all orchestration.
Validation labels cost another7.04minutes once. Above80% of label solve time
was at the earliest claims.

## Changes

1. `scripts/pbs18_terminal_gpu.py` implements terminal-only alternating CFR+
   with Triton kernels. Group nodes by depth and latest claim; fuse the backward
   value calculation, regret update and normalization. Keep linear own-reach
   strategy averaging and the original edge ordering.
2. Continue using the independent existing PyTorch evaluator for exact BR and
   handwise targets. Every accepted teacher still satisfies the unchanged
   **0.02 percentage-point gap** threshold; difficult roots still retry through
   16,384 iterations. No fewer labels, relaxed tolerance or reduced iterations.
3. Local solves used only to choose actions no longer compute unused averaged
   leaf values or local exact BR results. This removes an extra neural backup
   per iteration and unused terminal evaluations. Complete-policy exact BR stays.
4. Remove duplicate final evaluation inside ordinary terminal `Tree.solve`.

Backend is explicit in startup and label events. `PBS_TERMINAL_BACKEND=fused`
is enabled in both launchers. `reference` retains the original tensor path;
`hybrid-fused` is an optional sparse-reference fallback, not the deployed setting.
All completed datasets/models remain; the scientific config is unchanged.

## Measured throughput

Same64-update workload, same GPU; warmed compiled kernels:

| Latest claim | Beliefs/batch | Original | Fused | Speedup |
|---|---:|---:|---:|---:|
|0|128|15.078s|1.412s|10.68×|
|6|1024|2.043s|0.225s|9.08×|

Early-claim sweep also tested32/64/256/512. Batch64 took0.767s;
256/512 hit memory limits, so the original128-root early cap is retained.
Middle-game batch4096 took0.693s. The first early32-root call cost24.42s,
including23.54s of setup/JIT compilation; do not present that as warmed speed.
Previously unseen shapes can incur more compilation, including rare one-root
retries. No promise of a10× whole-pipeline improvement.

Matched whole-policy replay, round02 seed1:

| | Original | Optimized |
|---|---:|---:|
|Seconds|39.195|30.491|
|Exact gap|36.18054962%|36.18054962%|
|P1 defender win|40.96633148%|40.96633148%|
|P2 defender win|22.85311890%|22.85311890%|

This is a one-seed correctness/timing check, not the16-seed policy result.
The evaluation-stage speedup is1.29×. Projected steady-state refinement cost is
roughly13–16minutes instead of54minutes; full-round timing remains to be measured.

## Correctness and sparse beliefs

Twelve tests pass: the original independent exact-BR and hidden-mixture tests,
plus policy-only output/collection equivalence, fused backup/regret arithmetic
on sparse/pure beliefs, and exact fused graph/eager agreement.

Additional comparisons used36 real full-support and36 real sparse early-game
requests at claims0/1. Both backends independently reached the same acceptance
threshold. Average posterior-weighted target differences were8.6e-6–1.5e-5
for full support, and1.7e-5–6.2e-5 for sparse requests.

**These are not bit-identical teachers.** Raw64/256-iteration strategies can
select different tied actions after small arithmetic differences. A sparse
diagnostic had a0.124 difference in an unsupported hand's BR value despite
matching total gap. Among converged actual sparse requests, maximum individual
hand differences reached0.0331 while weighted differences remained small.
The exact-gap certificate is not a uniform per-hand error bound.

Initially we considered falling back for every sparse belief. The user correctly
questioned treating reproduction of the old solver's tie choice as correctness.
Direct sparse update checks and independent gap evaluation passed, so the fused
backend is enabled for all beliefs. This establishes the tested CFR arithmetic
and acceptance criterion, not unique off-support labels or a guarantee of equal
downstream neural training. Old labels are retained, new labels identify backend.

That target ambiguity is relevant to value learning: the current loss gives10%
weight to uniform hands, including unsupported ones. Speed work has not changed
that objective. It is a separate possible reason for noisy supervision.

## Policy quality and deployment

Before these changes, the16-seed exact gaps were30.9278%,19.3138%,19.4075%
for rounds00/01/02. Round02 validation RMSE improved to0.13871 despite its
gap not improving. Faster solving alone does not resolve that learning issue.

Paused original trainer273 while building labels03; completed groups, models
and evaluations were preserved. New tmux`pbs18_fused_20261103` runs a separate
two-round smoke under`fused_smoke`, then resumes the existing iterative run and
its authorized overnight extension. The deadline/max-round plan stays unchanged.
Launcher:`scripts/start_pbs18_fused_queue.sh`.

Evidence: local/remote `artifacts/pbs18_20261103/fused_profile/` contains
`check.json`, `sweep.json`, `actual.json`, `sparse.json`, `search.json`;
`events_profile.jsonl` locally records the pre-change timing evidence.
Numerical debug cases are retained in`debug.json`. The isolated smoke is not
training data. The5v5 VM was not changed by this optimization.

**Production verification,15:17UTC:** the separate two-round smoke completed.
The real run resumed as PID4684, constructing labels03 with backend`fused` at
100% GPU utilization. Its first128-root/256-update claim0 batch took5.54s,
then4.82s for the next128 roots, versus56.24/56.37s before the pause.
The second directly matched batch is therefore **11.70× faster** in production.
These are iteration-budget batch timings; failing roots still require retries
before acceptance. The end-to-end refinement estimate remains unmeasured.
