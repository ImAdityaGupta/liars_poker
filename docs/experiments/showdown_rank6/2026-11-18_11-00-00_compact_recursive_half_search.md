# Compact hands and recursive HALF0 search

## Purpose

Implement and measure a search engine combining compact private-hand supports,
recursive public-tree expansion, and current-belief HALF0 leaf values. No learned
correction is used. Existing frozen comparison scores remain separate.

## Results and recommendation — 18 November, 11:40 UTC

**Implementation and finite GPU screens completed:** 124 configurations, 19
CPU/CUDA regression cases, and four whole-game integration checks. All passed.
The earlier handoff comparison and precision workers remain suspended with
their progress retained. No learning run was started. All performance tests
used the rented RTX 5090; “local” in the initial plan meant code/unit checks.

### What is now implemented

- Separate P1/P2 hand dimensions throughout CFR+, so 33 versus 16 retained
  hands uses a genuine 33-by-16 game rather than padding both sides to 246.
- Recursively expandable public trees with mixed 2/4/6 or 4/6 frontiers.
  Every legal action remains available at each expanded node.
- Selection by ordinary reach, optionally reserving 25% of the added-edge
  budget for approximate unilateral-deviation reach. This uses public beliefs,
  never the actual deal or the evaluator's hidden scoring distribution.
- Current-belief HALF0 leaves, alternating CFR+, cached public topology,
  CUDA graphs, and no allocator clearing between growth passes. Changed trees
  still need graph construction; complete elimination of that cost is not claimed.
- Full external beliefs and legal fallback policy rows for omitted hands.
  The sampled iterate and its belief policy are lifted together. The selected
  block is followed to its boundary, including branches that extend to six plies.

### What the measurements say

**Compression works, but hand-pair savings are not runtime savings one-for-one.**
With a 0.01% discarded-joint-mass budget, the concentrated example retained
33-by-16 hands instead of 246-by-246. Its 512-update full-four-ply solve fell
from 5.94s to 4.22s; root policy TV from the same uncompressed solver was only
0.0037%. On the harder early example, it retained 207-by-196 hands, reduced
42.86s to 37.95s, and changed root policy TV by 0.1444%. Tree operations and
many small GPU kernels remain important. This is a conditional-PBS sensitivity
check, not a whole-game safety proof.

**Batching has substantial throughput potential.** The two-ply, 64-update
reused-graph test went from 0.341s for one early PBS to 4.477s for 128 copies:
9.7 times the solves per second. The later PBS improved from 0.134s for one to
0.330s for 128: 52.1 times throughput. These repeat the same PBS to isolate
kernel capacity; they are not end-to-end gains for 128 different adaptive
trees. Distinct-PBS batched arithmetic is checked by the regression suite,
but a scheduler for many independently grown ragged trees remains future work.

Packing HALF0 matrix work also helped the early two-ply kernel (0.838s to
0.353s at 64 updates). Packing everything was slower for the large four-ply
case (4.73s to 6.30s). The new path therefore chooses packing by workload size.
This grouping changes GPU execution, not which game actions are legal.

**Four selection updates are not a universal replacement for 64.** At the
harder early PBS, increasing selection from 4 to 32–64 updates brought the
root policy closer to the saved full-four-ply reference (roughly 10.5% TV to
5.9–6.8%). The other earlier PBS already agreed within about 1% after four
updates. The late case grows to the same six-ply tree at every tested budget.
These distances diagnose sensitivity; closeness to four plies does not prove
that a six-ply policy is stronger.

**Both deeper-tree structures are feasible.** Total wall seconds below include
three 16-update selection passes, setup and 512 final CFR+ updates. Mixed
selection reserves 25% for approximate deviations and allows 16,000 added edges.

| Encountered PBS | Two ply | Full four ply | Selective 2/4/6 | Selective 4/6 |
|---|---:|---:|---:|---:|
| 0, latest claim 26 | 3.55s | 38.46s | 14.80s | 54.02s |
| 2, latest claim 32 | 2.26s | 19.81s | 12.96s | 30.28s |
| 5, latest claim 56 | 1.14s | 2.17s | 3.76s | 3.98s |
| 6, latest claim 48, concentrated hands | 1.36s | 4.27s | 6.43s | 7.47s |

Reach-only selection spent the early root's 16k budget widening to four plies;
mixed selection included six-ply branches. The 64k added-edge variants also
completed. Claim numbers here identify the examples and explain tree size;
they are not a proposed measure of strategic importance.

### What I would carry forward

Use compact supports and the new engine, initially with a **0.01% mass budget**.
Keep **16 selection updates as a starting point**, with 32 worth testing where
early branch choice remains unstable; use 4–8 when the resulting topology is
already stable. Compare 2/4/6 against 4/6 using whole-game scores before choosing
between them. The mixed selector is a useful candidate, not a demonstrated win.

The four integration games verified actual play in both seats, including full
belief handoff and block commitment, against the unchanged D1(N006). They are
deliberately **not reported as strength estimates**. The existing own-D1 service
assumes fixed-depth blocks and has not been validated for these new variable
trees. The frozen opening was reused in these checks; a new deep opening has
not been deployed by this experiment.

Artifacts: `artifacts/pbs_recursive_20261118`, with per-case JSON, saved root
policies, source hashes for the later screens, event logs and final test output.
Implementation: `pbs_rectangular_search.py`, `pbs_recursive_growth.py`, and
`pbs_compact_block_search.py` under `scripts/`.

## Contract

- Keep full beliefs between blocks; compress a copy at each new block root.
- Measure discarded blocker-corrected joint chance mass. Keep supports fixed
  during a solve. Use a defined full-support fallback for omitted policy rows.
- Retain every legal action at expanded nodes. Unexpanded frontiers use HALF0.
- Select topology before drawing the played iterate. Follow its entire block.
- Preserve alternating CFR+, realization-weighted linear averages, pre-update
  private iterate sampling, and the corresponding average-policy beliefs.
- HALF0 is recalculated at current beliefs. It is not a frozen payoff table.
- Complete-game compression bounds are conditional on the stated root PBS;
  approximate leaves and whole-game safety require separate checks.

## Staged measurements

1. Validate rectangular backups, sampling, compression/lifting, and recursive
   topology against the existing solver and explicit small-game calculations.
2. Use saved encountered 5v5 PBSs. Compare selection budgets 4, 8, 16, 32, 64;
   reach-only versus reach plus approximate unilateral-deviation reach.
3. Screen omitted joint-mass budgets 0, 0.0001, 0.001, 0.005.
4. Measure 4-to-6 and 2-to-4-to-6 trees, separating topology, selection, graph
   setup, and final solve time. Avoid a full factorial sweep.
5. Select configurations on cost and local quality before whole-game evaluation.

## Implementation log

### 11:00 UTC — start

The preceding 64-stream handoff comparison remains active. Build isolated code
and run local CPU correctness checks first. No running source is overwritten.
The old growth path rebuilt Python topology, CUDA graphs and allocator state
on every pass; the replacement will cache public topology metadata, avoid
cache clearing inside growth, and use rectangular private-hand algebra.

### 11:02 UTC — user authorized using the GPU immediately

Paused coordinator 30932 and worker 31200 with SIGSTOP. The original precision
jobs 11478/11611 were already suspended. GPU tests then used this machine with
no competing research worker. The pause preserves all prior progress.

### 11:10 UTC

Completed smoke screen, 64 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 5 / 56 | legacy2 | [246, 246] | 1.62 | nan | 2.897% | 0.15 |
| 5 / 56 | rect2 | [246, 246] | 0.37 | 0.23 | 2.901% | 0.25 |
| 5 / 56 | rect4 | [77, 82] | 0.49 | 0.33 | 1.302% | 0.22 |
| 5 / 56 | grow246 | [77, 82] | 1.59 | 0.46 | 0.858% | 0.36 |
| 5 / 56 | grow46 | [77, 82] | 1.97 | 0.46 | 0.858% | 0.48 |
| 0 / 26 | legacy2 | [246, 246] | 2.93 | nan | 19.733% | 0.51 |
| 0 / 26 | rect2 | [246, 246] | 1.28 | 0.94 | 19.714% | 0.97 |
| 0 / 26 | rect4 | [207, 196] | 6.33 | 4.59 | 26.495% | 3.30 |
| 0 / 26 | grow246 | [207, 196] | 4.17 | 1.42 | 19.864% | 1.08 |
| 0 / 26 | grow46 | [207, 196] | 15.58 | 4.96 | 26.713% | 3.66 |


### 11:13 UTC

Completed leaf screen, 64 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | band1_depth2 | [207, 196] | 1.91 | 0.84 | 18.971% | 0.32 |
| 0 / 26 | band1_depth4 | [207, 196] | 6.35 | 4.73 | 26.515% | 2.69 |
| 0 / 26 | band2_depth2 | [207, 196] | 1.01 | 0.71 | 18.971% | 0.31 |
| 0 / 26 | band2_depth4 | [207, 196] | 7.49 | 5.89 | 26.532% | 2.69 |
| 0 / 26 | band4_depth2 | [207, 196] | 0.66 | 0.44 | 18.971% | 0.34 |
| 0 / 26 | band4_depth4 | [207, 196] | 7.35 | 5.83 | 26.532% | 2.72 |
| 0 / 26 | band8_depth2 | [207, 196] | 0.57 | 0.37 | 18.971% | 0.39 |
| 0 / 26 | band8_depth4 | [207, 196] | 7.37 | 5.95 | 26.510% | 2.77 |
| 0 / 26 | band16_depth2 | [207, 196] | 0.52 | 0.35 | 18.971% | 0.45 |
| 0 / 26 | band16_depth4 | [207, 196] | 7.73 | 6.30 | 26.510% | 2.83 |
| 5 / 56 | band1_depth2 | [77, 82] | 0.34 | 0.20 | 2.535% | 0.47 |
| 5 / 56 | band1_depth4 | [77, 82] | 0.49 | 0.33 | 1.302% | 0.50 |
| 5 / 56 | band2_depth2 | [77, 82] | 0.28 | 0.18 | 2.535% | 0.53 |
| 5 / 56 | band2_depth4 | [77, 82] | 0.53 | 0.31 | 1.302% | 0.56 |
| 5 / 56 | band4_depth2 | [77, 82] | 0.23 | 0.15 | 2.535% | 0.59 |
| 5 / 56 | band4_depth4 | [77, 82] | 0.42 | 0.28 | 1.302% | 0.63 |
| 5 / 56 | band8_depth2 | [77, 82] | 0.29 | 0.13 | 2.535% | 0.65 |
| 5 / 56 | band8_depth4 | [77, 82] | 0.40 | 0.27 | 1.302% | 0.69 |
| 5 / 56 | band16_depth2 | [77, 82] | 0.21 | 0.13 | 2.535% | 0.72 |
| 5 / 56 | band16_depth4 | [77, 82] | 0.43 | 0.28 | 1.302% | 0.75 |


### 11:16 UTC

Completed batch screen, 64 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | batch_1 | [207, 196] | 1.29 | 0.34 | 18.971% | 0.20 |
| 0 / 26 | batch_2 | [207, 196] | 0.59 | 0.43 | 18.971% | 0.29 |
| 0 / 26 | batch_4 | [207, 196] | 0.64 | 0.50 | 18.971% | 0.38 |
| 0 / 26 | batch_8 | [207, 196] | 1.44 | 1.03 | 18.971% | 0.56 |
| 0 / 26 | batch_16 | [207, 196] | 1.52 | 1.16 | 18.971% | 0.80 |
| 5 / 56 | batch_1 | [77, 82] | 0.27 | 0.13 | 2.535% | 0.31 |
| 5 / 56 | batch_2 | [77, 82] | 0.28 | 0.14 | 2.535% | 0.35 |
| 5 / 56 | batch_4 | [77, 82] | 0.22 | 0.14 | 2.535% | 0.40 |
| 5 / 56 | batch_8 | [77, 82] | 0.23 | 0.15 | 2.535% | 0.49 |
| 5 / 56 | batch_16 | [77, 82] | 0.25 | 0.15 | 2.535% | 0.63 |


### 11:22 UTC

Completed selection screen, 512 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | reach_4 | [207, 196] | 13.76 | nan | 10.514% | 0.58 |
| 0 / 26 | reach_8 | [207, 196] | 13.22 | nan | 10.073% | 0.71 |
| 0 / 26 | reach_16 | [207, 196] | 13.88 | nan | 7.879% | 0.84 |
| 0 / 26 | reach_32 | [207, 196] | 15.01 | nan | 6.049% | 0.96 |
| 0 / 26 | reach_64 | [207, 196] | 16.45 | nan | 6.539% | 1.09 |
| 0 / 26 | mixed_4 | [207, 196] | 13.09 | nan | 10.455% | 1.20 |
| 0 / 26 | mixed_8 | [207, 196] | 13.72 | nan | 9.769% | 1.34 |
| 0 / 26 | mixed_16 | [207, 196] | 14.66 | nan | 8.216% | 1.43 |
| 0 / 26 | mixed_32 | [207, 196] | 15.53 | nan | 6.806% | 1.43 |
| 0 / 26 | mixed_64 | [207, 196] | 16.86 | nan | 5.852% | 1.43 |
| 2 / 32 | reach_4 | [135, 158] | 10.31 | nan | 0.687% | 1.27 |
| 2 / 32 | reach_8 | [135, 158] | 11.74 | nan | 0.864% | 1.27 |
| 2 / 32 | reach_16 | [135, 158] | 12.49 | nan | 1.072% | 1.27 |
| 2 / 32 | reach_32 | [135, 158] | 13.10 | nan | 0.940% | 1.27 |
| 2 / 32 | reach_64 | [135, 158] | 14.10 | nan | 0.991% | 1.27 |
| 2 / 32 | mixed_4 | [135, 158] | 11.38 | nan | 0.814% | 1.27 |
| 2 / 32 | mixed_8 | [135, 158] | 12.24 | nan | 0.801% | 1.27 |
| 2 / 32 | mixed_16 | [135, 158] | 12.78 | nan | 0.715% | 1.27 |
| 2 / 32 | mixed_32 | [135, 158] | 13.27 | nan | 0.673% | 1.27 |
| 2 / 32 | mixed_64 | [135, 158] | 14.39 | nan | 0.834% | 1.27 |
| 5 / 56 | reach_4 | [77, 82] | 3.74 | nan | 0.014% | 1.11 |
| 5 / 56 | reach_8 | [77, 82] | 3.54 | nan | 0.014% | 1.11 |
| 5 / 56 | reach_16 | [77, 82] | 3.62 | nan | 0.014% | 1.11 |
| 5 / 56 | reach_32 | [77, 82] | 3.83 | nan | 0.014% | 1.11 |
| 5 / 56 | reach_64 | [77, 82] | 4.18 | nan | 0.014% | 1.11 |
| 5 / 56 | mixed_4 | [77, 82] | 3.62 | nan | 0.014% | 1.11 |
| 5 / 56 | mixed_8 | [77, 82] | 3.63 | nan | 0.014% | 1.11 |
| 5 / 56 | mixed_16 | [77, 82] | 3.73 | nan | 0.014% | 1.11 |
| 5 / 56 | mixed_32 | [77, 82] | 4.00 | nan | 0.014% | 1.11 |
| 5 / 56 | mixed_64 | [77, 82] | 4.30 | nan | 0.014% | 1.11 |


### 11:26 UTC

Completed compression screen, 512 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | mass_0 | [246, 246] | 42.86 | nan | 0.064% | 2.85 |
| 0 / 26 | mass_0.0001 | [207, 196] | 37.95 | nan | 0.161% | 2.32 |
| 0 / 26 | mass_0.001 | [191, 175] | 36.09 | nan | 0.380% | 2.12 |
| 0 / 26 | mass_0.005 | [173, 137] | 32.97 | nan | 1.064% | 1.74 |
| 2 / 32 | mass_0 | [246, 246] | 24.23 | nan | 0.014% | 1.79 |
| 2 / 32 | mass_0.0001 | [135, 158] | 19.73 | nan | 0.127% | 1.21 |
| 2 / 32 | mass_0.001 | [105, 129] | 18.03 | nan | 0.194% | 1.05 |
| 2 / 32 | mass_0.005 | [79, 106] | 16.61 | nan | 0.879% | 0.94 |
| 5 / 56 | mass_0 | [246, 246] | 2.33 | nan | 0.000% | 0.45 |
| 5 / 56 | mass_0.0001 | [77, 82] | 2.14 | nan | 0.001% | 0.44 |
| 5 / 56 | mass_0.001 | [60, 55] | 2.08 | nan | 0.001% | 0.47 |
| 5 / 56 | mass_0.005 | [54, 39] | 2.13 | nan | 0.032% | 0.50 |
| 6 / 48 | mass_0 | [246, 246] | 5.94 | nan | 0.000% | 0.73 |
| 6 / 48 | mass_0.0001 | [33, 16] | 4.22 | nan | 0.004% | 0.59 |
| 6 / 48 | mass_0.001 | [18, 11] | 4.18 | nan | 0.005% | 0.62 |
| 6 / 48 | mass_0.005 | [14, 7] | 4.14 | nan | 0.025% | 0.65 |


<!-- recursive-figures -->
## Live screen figures

![Selection update count versus cost and local policy distance](../../figures/pbs_recursive_selection_20261118.png)

![Hand compression cost and policy sensitivity](../../figures/pbs_recursive_compression_20261118.png)

![Cost breakdown of recursive tree shapes](../../figures/pbs_recursive_depth_20261118.png)

These are fixed saved-PBS screens, not independent whole-game strength results.
The reference is the earlier 512-update full four-ply solution; six-ply policies
can legitimately differ from it. Zero discrepancy is not the objective of deeper
search. Float64 regression tests check mathematical equivalence; float32 batching
can change tie-breaking and does not promise bit-identical CFR trajectories.

The compression plot compares to the **same new engine without compression**.
Policy TV weights each own hand by its blocker-corrected root probability; it
does not bound losses after an opponent changes that root distribution.

| PBS | Omitted budget | Hands | Actual omitted mass | Seconds | Speedup | Root TV |
|---|---|---|---|---|---|---|
| 0 | 0% | 246 x 246 | 0.00000% | 42.86 | 1.00x | 0.0000% |
| 0 | 0.01% | 207 x 196 | 0.00901% | 37.95 | 1.13x | 0.1444% |
| 0 | 0.1% | 191 x 175 | 0.09440% | 36.09 | 1.19x | 0.3707% |
| 0 | 0.5% | 173 x 137 | 0.48023% | 32.97 | 1.30x | 1.0704% |
| 2 | 0% | 246 x 246 | 0.00000% | 24.23 | 1.00x | 0.0000% |
| 2 | 0.01% | 135 x 158 | 0.00983% | 19.73 | 1.23x | 0.1198% |
| 2 | 0.1% | 105 x 129 | 0.09675% | 18.03 | 1.34x | 0.1860% |
| 2 | 0.5% | 79 x 106 | 0.47953% | 16.61 | 1.46x | 0.8704% |
| 5 | 0% | 246 x 246 | 0.00000% | 2.33 | 1.00x | 0.0000% |
| 5 | 0.01% | 77 x 82 | 0.00942% | 2.14 | 1.09x | 0.0010% |
| 5 | 0.1% | 60 x 55 | 0.09487% | 2.08 | 1.12x | 0.0011% |
| 5 | 0.5% | 54 x 39 | 0.45236% | 2.13 | 1.09x | 0.0320% |
| 6 | 0% | 246 x 246 | 0.00000% | 5.94 | 1.00x | 0.0000% |
| 6 | 0.01% | 33 x 16 | 0.00774% | 4.22 | 1.41x | 0.0037% |
| 6 | 0.1% | 18 x 11 | 0.08970% | 4.18 | 1.42x | 0.0054% |
| 6 | 0.5% | 14 x 7 | 0.38705% | 4.14 | 1.43x | 0.0255% |

<!-- /recursive-figures -->

### 11:36 UTC

Completed depth screen, 512 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | d2_2_0_reach | [207, 196] | 3.55 | nan | 14.801% | 0.19 |
| 0 / 26 | d4_4_0_reach | [207, 196] | 38.46 | nan | 0.161% | 2.32 |
| 0 / 26 | d2_6_16000_reach | [207, 196] | 14.00 | nan | 7.879% | 0.65 |
| 0 / 26 | d2_6_16000_mixed | [207, 196] | 14.80 | nan | 8.216% | 0.78 |
| 0 / 26 | d4_6_16000_reach | [207, 196] | 52.95 | nan | 1.227% | 2.89 |
| 0 / 26 | d4_6_16000_mixed | [207, 196] | 54.02 | nan | 1.195% | 3.01 |
| 0 / 26 | d4_6_64000_reach | [207, 196] | 62.06 | nan | 1.286% | 3.70 |
| 0 / 26 | d4_6_64000_mixed | [207, 196] | 63.46 | nan | 1.288% | 3.83 |
| 2 / 32 | d2_2_0_reach | [135, 158] | 2.26 | nan | 16.936% | 0.98 |
| 2 / 32 | d4_4_0_reach | [135, 158] | 19.81 | nan | 0.127% | 1.89 |
| 2 / 32 | d2_6_16000_reach | [135, 158] | 12.54 | nan | 1.072% | 1.27 |
| 2 / 32 | d2_6_16000_mixed | [135, 158] | 12.96 | nan | 0.715% | 1.27 |
| 2 / 32 | d4_6_16000_reach | [135, 158] | 29.61 | nan | 0.172% | 2.13 |
| 2 / 32 | d4_6_16000_mixed | [135, 158] | 30.28 | nan | 0.172% | 2.13 |
| 2 / 32 | d4_6_64000_reach | [135, 158] | 35.40 | nan | 0.305% | 2.55 |
| 2 / 32 | d4_6_64000_mixed | [135, 158] | 36.77 | nan | 0.280% | 2.55 |
| 5 / 56 | d2_2_0_reach | [77, 82] | 1.14 | nan | 0.072% | 1.09 |
| 5 / 56 | d4_4_0_reach | [77, 82] | 2.17 | nan | 0.001% | 1.10 |
| 5 / 56 | d2_6_16000_reach | [77, 82] | 4.01 | nan | 0.014% | 1.11 |
| 5 / 56 | d2_6_16000_mixed | [77, 82] | 3.76 | nan | 0.014% | 1.11 |
| 5 / 56 | d4_6_16000_reach | [77, 82] | 3.91 | nan | 0.014% | 1.11 |
| 5 / 56 | d4_6_16000_mixed | [77, 82] | 3.98 | nan | 0.014% | 1.11 |
| 5 / 56 | d4_6_64000_reach | [77, 82] | 3.85 | nan | 0.014% | 1.09 |
| 5 / 56 | d4_6_64000_mixed | [77, 82] | 3.96 | nan | 0.014% | 1.09 |
| 6 / 48 | d2_2_0_reach | [33, 16] | 1.36 | nan | 0.054% | 1.09 |
| 6 / 48 | d4_4_0_reach | [33, 16] | 4.27 | nan | 0.004% | 1.09 |
| 6 / 48 | d2_6_16000_reach | [33, 16] | 6.49 | nan | 0.019% | 1.10 |
| 6 / 48 | d2_6_16000_mixed | [33, 16] | 6.43 | nan | 0.019% | 1.10 |
| 6 / 48 | d4_6_16000_reach | [33, 16] | 7.37 | nan | 0.015% | 1.10 |
| 6 / 48 | d4_6_16000_mixed | [33, 16] | 7.47 | nan | 0.015% | 1.10 |
| 6 / 48 | d4_6_64000_reach | [33, 16] | 10.49 | nan | 0.079% | 1.15 |
| 6 / 48 | d4_6_64000_mixed | [33, 16] | 10.43 | nan | 0.079% | 1.15 |


### 11:36 UTC

Completed batch-high screen, 64 final updates. Reference root-policy distance is diagnostic, not playing strength.

| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |
|---|---|---|---|---|---|---|
| 0 / 26 | batch_32 | [207, 196] | 2.80 | 1.54 | 18.971% | 1.07 |
| 0 / 26 | batch_64 | [207, 196] | 2.96 | 2.47 | 18.971% | 1.90 |
| 0 / 26 | batch_128 | [207, 196] | 5.24 | 4.48 | 18.971% | 3.52 |
| 5 / 56 | batch_32 | [77, 82] | 0.33 | 0.18 | 2.535% | 0.66 |
| 5 / 56 | batch_64 | [77, 82] | 0.49 | 0.27 | 2.535% | 1.14 |
| 5 / 56 | batch_128 | [77, 82] | 0.54 | 0.33 | 2.535% | 2.05 |


### 11:38 UTC

Whole-game adapter smoke completed in both seats with both depth structures. Same frozen opening and D1(N006); these four selected games are correctness checks, not strength estimates.

- P1, base 2: 5 public actions, 11.43s.
- P1, base 4: 5 public actions, 17.02s.
- P2, base 2: 7 public actions, 9.86s.
- P2, base 4: 7 public actions, 22.23s.
