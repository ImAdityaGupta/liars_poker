# 5v5: consolidated frozen-policy matrix

All eight policies from the November 16 matrix, plus C2, C4, G100, G50, G0, **2x2_50**, and the two distinct saved six-ply averages **S6-2580 / S6-4685**. **H074, H152 and A011 are the first three rows and columns.**

Updated from the current evaluation feed at **2026-12-02 06:27:10 UTC**. The plot refreshes locally when a complete new score block is published; it launches no evaluations.

[Full-size PNG](../../figures/pbs_all_frozen_matrix_20261126.png) · [Zoomable SVG](../../figures/pbs_all_frozen_matrix_20261126.svg)

![All frozen policies: balanced head-to-head wins with 95% confidence intervals](../../figures/pbs_all_frozen_matrix_20261126.png)

## Reading the matrix

- Each cell is the **row policy’s balanced win percentage**, averaging its P1 and P2 scores equally.
- Brackets contain nominal 95% confidence intervals. Gray cells have no result; nothing is inferred through a common opponent. The diagonal is unscored.
- Reverse cells are complements, not independent observations. Colors show the estimate, not significance.
- Older and newer campaigns have different sampling budgets and scoring controls. Each retains its own reported interval; shared historical cells are included once. Historical values retain the source reports’ numerical precision.
- 2x2_50 is the new continuation-game candidate. Completed H152/G50/G100/G0/A011 cohorts are included as they arrive; queued cells remain blank until scored. C2 is retained historically but receives no more games.
- This is a comparison of complete frozen agents with different compute budgets, **not exploitability**.

- S6-4685 cells are provisional until the scheduled 128 residual paths per seat finish. Each seat uses its completed contiguous IID prefix; counts can differ during top-ups. Missing cells remain blank. Exact-prefix sampling counts are not comparable to ordinary full-game counts.
- Own-D1 and min-raise-D1 results stay in their experiment report: each attacker depends on its target, so it is not a single fixed opponent column.

## Policy keys

| ID | Policy |
|---|---|
| H074 / H152 | Hybrid policies at 74k / 152k training updates |
| A011 / L030 / B005 | Frozen earlier neural-search agents at their canonical deployed budgets |
| CALL4 | CALL-only leaves, four-ply blocks, 512 updates |
| HALF0 | Half-mixture leaves, no neural correction |
| N006 | Dense-data half-mixture learner, frozen fit 6 |
| C2 | Uniform four-ply opening, 4,096 updates; original M |
| C4 | C2 plus 1M opening edges |
| G100 | Refitted M, 3.12M-edge / 4,096-update opening; original later gadget |
| G50 / G0 | Same opening/M as G100; later gadget weights 0.5 / 0 |
| 2x2_50 | Richer 2-by-2 continuation game fitted on512 PBS/claim; 3,121,387-edge opening at8,192 updates; later64k extra edges/1,024 updates; G50 handoffs |
| S6-2580 | Uniform six-ply + 10M selected edges (164,617,244 total); update 2,580; played average 2,263–2,580 (318 updates); original 2×2 matrices, G50 |
| S6-4685 | Same fixed tree/matrices and later solver; update 4,685; played average 2,263–4,685 (2,423 updates). Not pooled with S6-2580 |

G100 is **not** the separate original-M 8,192-update policy. C1/C3/C5 and that original-M policy have attacker studies, but no head-to-head cells in these source matrices.

## Sources and live details

- [13 November canonical policies and historical comparisons](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md).
- [16–17 November baseline/neural extension](2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md).
- [26 November current matrix, seat-specific results and queue](2026-11-26_01-00-00_frozen_policy_matchup_matrices.md).
- [27 November 2x2_50 construction and evaluation](2026-11-27_04-40-00_final_continuation_g50_candidate.md).
- [1 December early six-ply snapshot and refitting study](2026-12-01_03-45-00_six_ply_frontier_refitting.md).
- [1 December current six-ply average evaluation](2026-12-01_18-30-00_current_six_ply_closeout_evaluation.md).
- [Machine-readable consolidated scores](../../data/pbs_all_frozen_matrix_20261126.json).

## Numerical matrix

Win % [95% CI]. `·` = no result; `—` = diagonal.

| Row / column | H074 | H152 | A011 | L030 | B005 | CALL4 | HALF0 | N006 | C2 | C4 | G100 | G50 | G0 | 2x2_50 | S6-2580 | S6-4685 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H074 | — | 49.73 [49.66, 49.80] | 49.24 [49.04, 49.45] | 49.38 [49.16, 49.61] | 49.20 [48.90, 49.49] | 50.23 [49.79, 50.67] | 49.05 [48.62, 49.48] | 49.40 [49.06, 49.75] | · | · | · | · | · | · | · | · |
| H152 | 50.27 [50.20, 50.34] | — | 49.30 [49.07, 49.53] | 49.73 [49.53, 49.93] | 49.75 [49.47, 50.03] | 50.43 [50.08, 50.78] | 49.47 [49.01, 49.92] | 49.87 [49.53, 50.20] | 49.36 [48.52, 50.21] | 49.26 [48.74, 49.79] | 48.99 [48.15, 49.83] | 48.54 [47.84, 49.24] | 48.28 [47.92, 48.64] | 48.90 [48.56, 49.24] | 48.63 [48.31, 48.95] | 48.54 [48.14, 48.95] |
| A011 | 50.76 [50.55, 50.96] | 50.70 [50.47, 50.93] | — | 50.10 [49.80, 50.41] | 50.40 [50.05, 50.74] | 51.33 [50.82, 51.84] | 50.37 [49.69, 51.05] | 50.40 [49.96, 50.84] | 50.47 [49.43, 51.51] | 49.90 [48.99, 50.81] | 49.51 [49.03, 49.98] | 49.18 [48.69, 49.67] | · | 49.14 [48.76, 49.53] | · | · |
| L030 | 50.62 [50.39, 50.84] | 50.27 [50.07, 50.47] | 49.90 [49.59, 50.20] | — | 50.15 [49.79, 50.51] | · | · | · | · | · | · | · | · | · | · | · |
| B005 | 50.80 [50.51, 51.10] | 50.25 [49.97, 50.53] | 49.60 [49.26, 49.95] | 49.85 [49.49, 50.21] | — | · | · | · | · | · | · | · | · | · | · | · |
| CALL4 | 49.77 [49.33, 50.21] | 49.57 [49.22, 49.92] | 48.67 [48.16, 49.18] | · | · | — | · | · | · | · | · | · | · | · | · | · |
| HALF0 | 50.95 [50.52, 51.38] | 50.53 [50.08, 50.99] | 49.63 [48.95, 50.31] | · | · | · | — | 50.50 [49.80, 51.20] | · | · | · | · | · | · | · | · |
| N006 | 50.60 [50.25, 50.94] | 50.13 [49.80, 50.47] | 49.60 [49.16, 50.04] | · | · | · | 49.50 [48.80, 50.20] | — | · | · | · | · | · | · | · | · |
| C2 | · | 50.64 [49.79, 51.48] | 49.53 [48.49, 50.57] | · | · | · | · | · | — | 49.06 [48.23, 49.89] | 49.86 [49.09, 50.64] | 49.11 [48.21, 50.01] | · | · | · | · |
| C4 | · | 50.74 [50.21, 51.26] | 50.10 [49.19, 51.01] | · | · | · | · | · | 50.94 [50.11, 51.77] | — | 49.66 [49.21, 50.11] | 49.71 [49.26, 50.16] | 49.13 [48.74, 49.52] | · | · | · |
| G100 | · | 51.01 [50.17, 51.85] | 50.49 [50.02, 50.97] | · | · | · | · | · | 50.14 [49.36, 50.91] | 50.34 [49.89, 50.79] | — | 49.57 [49.16, 49.97] | 49.83 [49.48, 50.18] | 49.61 [49.32, 49.89] | 49.82 [49.63, 50.00] | 49.72 [49.54, 49.91] |
| G50 | · | 51.46 [50.76, 52.16] | 50.82 [50.33, 51.31] | · | · | · | · | · | 50.89 [49.99, 51.79] | 50.29 [49.84, 50.74] | 50.43 [50.03, 50.84] | — | 49.83 [49.42, 50.25] | 49.94 [49.86, 50.02] | 49.74 [49.58, 49.90] | 49.74 [49.58, 49.90] |
| G0 | · | 51.72 [51.36, 52.08] | · | · | · | · | · | · | · | 50.87 [50.48, 51.26] | 50.17 [49.82, 50.52] | 50.17 [49.75, 50.58] | — | 50.01 [49.92, 50.09] | 49.71 [49.54, 49.88] | 49.71 [49.56, 49.87] |
| 2x2_50 | · | 51.10 [50.76, 51.44] | 50.86 [50.47, 51.24] | · | · | · | · | · | · | · | 50.39 [50.11, 50.68] | 50.06 [49.98, 50.14] | 49.99 [49.91, 50.08] | — | 49.92 [49.77, 50.08] | 49.94 [49.78, 50.10] |
| S6-2580 | · | 51.37 [51.05, 51.69] | · | · | · | · | · | · | · | · | 50.18 [50.00, 50.37] | 50.26 [50.10, 50.42] | 50.29 [50.12, 50.46] | 50.08 [49.92, 50.23] | — | 49.96 [49.87, 50.06] |
| S6-4685 | · | 51.46 [51.05, 51.86] | · | · | · | · | · | · | · | · | 50.28 [50.09, 50.46] | 50.26 [50.10, 50.42] | 50.29 [50.13, 50.44] | 50.06 [49.90, 50.22] | 50.04 [49.94, 50.13] | — |

## Six-ply additions: seat scores and progress

All entries below are the six-ply policy’s win percentages [95% CI]. The balanced cells above average these two seats equally.

| Policy | Opponent | As P1 | As P2 | Residual paths / seat | Status |
|---|---|---|---|---:|---|
| S6-2580 | H152 | 51.441 [51.121, 51.760] | 51.295 [50.741, 51.850] | 128 | complete |
| S6-2580 | 2x2_50 | 50.189 [49.990, 50.388] | 49.964 [49.735, 50.193] | 128 | complete |
| S6-2580 | G0 | 50.325 [50.093, 50.557] | 50.253 [49.996, 50.511] | 128 | complete |
| S6-2580 | G50 | 50.351 [50.146, 50.555] | 50.178 [49.933, 50.423] | 128 | complete |
| S6-2580 | G100 | 50.233 [50.011, 50.455] | 50.132 [49.834, 50.431] | 128 | complete |
| S6-4685 | 2x2_50 | 50.177 [49.995, 50.359] | 49.942 [49.684, 50.199] | 128 | complete |
| S6-4685 | H152 | 51.263 [50.928, 51.598] | 51.655 [50.917, 52.393] | 128 | complete |
| S6-4685 | G0 | 50.301 [50.104, 50.497] | 50.271 [50.023, 50.519] | 128 | complete |
| S6-4685 | S6-2580 | 50.069 [49.940, 50.198] | 50.009 [49.867, 50.151] | 128 | complete |
| S6-4685 | G50 | 50.240 [50.038, 50.443] | 50.278 [50.032, 50.523] | 128 | complete |
| S6-4685 | G100 | 50.305 [50.096, 50.514] | 50.245 [49.944, 50.547] | 128 | complete |

Refresh using `.venv/Scripts/python.exe -m scripts.refresh_six_matrix`; add `--follow` to update during the remaining closeout evaluation. No games are launched.
