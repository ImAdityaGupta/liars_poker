# Q/R common attacks and P2 selection for neural suffix training

Completed 25 October 2026. All scores below are **P2 win rates**; higher is better.

## Decision

Use **M10 for P1 and R06 for P2**, fixing their first two decisions and training both suffixes.
R05, R06 and R07 are nearly tied on this panel. R06 has a completed attack optimized specifically against it,
so it provides a better documented starting point than R07. This is a practical selection, not proof R06 is optimal.
Q08 is used because its optimized early attack was complete; this is not a claim that every possible Q09
comparison has been exhausted. Q changes P2's first decision and follows B afterward; R changes its first two
decisions and follows B afterward. All the comparison suffixes here are frozen B.

## Results

![Matched Q/R evaluation with sampling confidence intervals](cfr69_qr_common_attack.png)

Each cell uses 32,768 matched deals (seed 202610252). Brackets are 95% sampling CIs.
CALL is integrated exactly at each visited decision, and continuing raises are sampled.
The optimized attackers freeze both their optimized early actions and their subsequent D1 policy against their
original target. They are **the same attacker across defenders**. These cross-play columns are not fresh attacks
against every cell, nor exact exploitability measurements.

| P2 policy | P1 B | P1 J | P1 M10 | Q08 optimized attack | R01 optimized attack | R06 optimized attack |
|---|---|---|---|---|---|---|
| B | 50.310% [49.918, 50.701] | 53.649% [53.256, 54.042] | 50.055% [49.644, 50.466] | 44.766% [44.315, 45.217] | 45.969% [45.534, 46.404] | 47.562% [47.097, 48.028] |
| Q08 | 49.324% [48.935, 49.712] | 52.095% [51.707, 52.484] | 48.875% [48.477, 49.272] | 44.793% [44.326, 45.259] | 48.284% [47.833, 48.735] | 47.104% [46.624, 47.585] |
| R01 | 51.149% [50.754, 51.544] | 53.715% [53.319, 54.110] | 50.685% [50.268, 51.102] | 46.093% [45.643, 46.544] | 40.166% [39.739, 40.594] | 47.798% [47.334, 48.261] |
| R05 | 49.731% [49.345, 50.116] | 52.234% [51.849, 52.619] | 49.447% [49.050, 49.843] | 48.669% [48.207, 49.132] | 50.427% [49.983, 50.871] | 47.999% [47.522, 48.477] |
| R06 | 49.790% [49.406, 50.174] | 52.279% [51.895, 52.663] | 49.476% [49.080, 49.871] | 48.752% [48.290, 49.214] | 50.440% [49.997, 50.883] | 47.919% [47.442, 48.396] |
| R07 | 49.842% [49.457, 50.227] | 52.258% [51.873, 52.643] | 49.441% [49.044, 49.838] | 48.700% [48.237, 49.163] | 50.535% [50.091, 50.979] | 48.028% [47.550, 48.505] |
| R06_FIRST_B_SECOND | 49.968% [49.581, 50.355] | 52.911% [52.524, 53.298] | 49.562% [49.165, 49.959] | 45.036% [44.569, 45.503] | 47.649% [47.198, 48.101] | 47.407% [46.926, 47.888] |
| B_FIRST_R06_SECOND | 50.134% [49.746, 50.522] | 53.005% [52.615, 53.395] | 49.890% [49.482, 50.299] | 48.320% [47.873, 48.766] | 48.810% [48.380, 49.239] | 47.031% [46.569, 47.493] |
| Q08_FIRST_R06_SECOND | 49.265% [48.880, 49.650] | 51.563% [51.178, 51.949] | 48.811% [48.415, 49.207] | 48.352% [47.890, 48.814] | 50.850% [50.407, 51.294] | 47.602% [47.127, 48.078] |

## What this establishes

- R06 scores 48.752% against Q08's optimized attack, versus Q08's 44.793%: a 3.96 percentage point gain.
- R01's attractive fixed-opponent scores hide its weakness to its own optimized attack: 40.166% P2 wins.
- R06 versus M10 is 49.476%, compared with Q08's 48.875% and pure B's 50.055%.
  R therefore improves on Q in this matched comparison, while remaining below B against M10.
- Restoring B at R06's second decision drops the Q08-attacker score from 48.752% to 45.036%.
  The learned second decision is doing useful work. Its value cannot be inferred from J alone.
- On M10, R06's first decision with B's second scores 49.562%; adding R06's second gives 49.476%.
  Most of the fixed-M10 gap to B is therefore already present in the first reply. This ablation does not prove
  either component is independently optimal: changing the first reply also changes ranges at the second.
- The late R policies are close together. This panel supports moving to suffix learning, but does not establish
  whether more R meta iterations would eventually help.

The hybrid B-first/R06-second is useful diagnostically, but we have not generated its own optimized attacker.
Selecting it on these fixed columns would risk overfitting this evaluation panel.

## Behavior and reach

- B: first-reply CALL mass 29.41%; second-reply CALL mass on common contexts 62.77%; second P2 decision reached in 31.19% of sampled M10 games.
- Q08: first-reply CALL mass 27.47%; second-reply CALL mass on common contexts 62.77%; second P2 decision reached in 31.57% of sampled M10 games.
- R06: first-reply CALL mass 25.85%; second-reply CALL mass on common contexts 58.57%; second P2 decision reached in 32.90% of sampled M10 games.

First-reply contexts are weighted by M10 openings. Second-reply comparisons use the same M10+B-reached contexts,
so differences in CALL probabilities are policy differences rather than different input distributions.
The reach statistic uses each policy's own first reply. These are descriptive samples, not exact enumerations.

## Reproducibility

- Script: `scripts/compare_cfr69_q_r_policies.py`.
- Local and VM data: `artifacts/cfr69_qr_common_attack_20261025/full/`.
- `metrics.json` includes paired differences and action profiles; per-game win arrays permit paired reanalysis.
- Downloaded archive SHA256: `2ae923f2d8cb4d101ea467469b9975a8f3c222b14750107bd7ff37e574b23664`.
- R continuation building was paused at 286,336 / 864,501 roots in `column_d1_r07`; it remains paused for neural training.
