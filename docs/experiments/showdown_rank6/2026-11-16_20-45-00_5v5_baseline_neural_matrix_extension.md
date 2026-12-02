# 5v5: simple baselines and neural half-mixture against the strategy panel

**Status (17 November 17:12 UTC):** all ten matrix matchups complete. The bounded N006 D1 pilot has finished; dense-data training resumed automatically at 14:42 UTC.

## Policies and scope

| ID | Frozen policy | Online search |
|---|---|---|
| CALL4 | Immediate-CALL leaf baseline; no network | 4-ply whole blocks, 512 updates |
| HALF0 | Current-belief half CALL / half best-action-then-CALL; zero neural correction | 4-ply opening, 2-ply middle, 4 at <=20 remaining raises; terminal at <=12; 512 updates |
| N006 | Dense-data learner fit 6, frozen before this campaign | Same solver/depth/512-update schedule as HALF0 |
| H074 / H152 | Published hybrid policies at 74k / 152k training updates | Saved tables + neural suffix; no online solve |
| L030 / A011 / B005 | Canonical earlier search agents | Original 4096 / scheduled 4096-2048-512 settings; see historical report |

HALF0 is the **current-belief** zero-correction policy, not the earlier average-exact half-mixture. CALL4 differs in search horizon as well as leaf values. Each agent retains its whole sampled block; there is no restart on its second decision inside a four-ply block. Historical archived solver modules are namespace-isolated; unarchived dependencies and source hashes are recorded in the manifest.

## Evaluation plan

- 128 independent public trajectories **per seat and matchup**, compatible hands integrated exactly.
- All three new candidates against both cheap hybrid opponents, sharing each opening solve across those opponents.
- Then N006 vs HALF0, followed by N006, HALF0 and CALL4 vs A011. No full all-pairs rebuild.
- Independent 4096-rollout hybrid controls, coefficient fixed at one before scoring. Raw scores retained. Controls are for scoring only, never supplied to either playing agent.
- Private linear iterate draws and separate belief states for both search players. Original budgets retained: this is a comparison of the specified agents, not equal-compute search.
- Both seats and their 50:50 mean are reported. 95% normal CIs use trajectories as independent samples. No best responder is involved; these are **not exploitability estimates**.

## Updated matrix

**26 November navigation note:** the [new consolidated matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md)
includes every policy below plus C2, C4, G100, G50 and queued G0, with H074,
H152 and A011 first. It updates as current head-to-head score blocks finish.
The matrix below remains the historical eight-policy view. Attacker scores
are separate experiments and are never substituted for missing matchups.

Cells are **row policy balanced win % [95% CI]** against the column policy. `h` = historical 13 November result; `old` = previously scored candidate result pending fresh replacement; `p` = incomplete pool. Blank cells have not been scheduled or scored. Reverse cells are complements, not extra games.

| Row vs column | H074 | H152 | L030 | A011 | B005 | CALL4 | HALF0 | N006 |
|---|---|---|---|---|---|---|---|---|
| H074 | — | 49.73 [49.66, 49.80] h | 49.38 [49.16, 49.61] h | 49.24 [49.04, 49.45] h | 49.20 [48.90, 49.49] h | 50.23 [49.79, 50.67] | 49.05 [48.62, 49.48] | 49.40 [49.06, 49.75] |
| H152 | 50.27 [50.20, 50.34] h | — | 49.73 [49.53, 49.93] h | 49.30 [49.07, 49.53] h | 49.75 [49.47, 50.03] h | 50.43 [50.08, 50.78] | 49.47 [49.01, 49.92] | 49.86 [49.53, 50.20] |
| L030 | 50.62 [50.39, 50.84] h | 50.27 [50.07, 50.47] h | — | 49.90 [49.59, 50.20] h | 50.15 [49.79, 50.51] h | · | · | · |
| A011 | 50.76 [50.55, 50.96] h | 50.70 [50.47, 50.93] h | 50.10 [49.80, 50.41] h | — | 50.40 [50.05, 50.74] h | 51.33 [50.82, 51.84] | 50.37 [49.69, 51.05] | 50.40 [49.96, 50.84] |
| B005 | 50.80 [50.51, 51.10] h | 50.25 [49.97, 50.53] h | 49.85 [49.49, 50.21] h | 49.60 [49.26, 49.95] h | — | · | · | · |
| CALL4 | 49.77 [49.33, 50.21] | 49.57 [49.22, 49.92] | · | 48.67 [48.16, 49.18] | · | — | · | · |
| HALF0 | 50.95 [50.52, 51.38] | 50.53 [50.08, 50.99] | · | 49.63 [48.95, 50.31] | · | · | — | 50.50 [49.80, 51.20] |
| N006 | 50.60 [50.25, 50.94] | 50.14 [49.80, 50.47] | · | 49.60 [49.16, 50.04] | · | · | 49.50 [48.80, 50.20] | — |

## Proposed extension: 26 November, not yet scheduled

Retain H152 and A011 as the first two anchors. H152 links to the mature hybrid;
A011 tests whether gains transfer to a strong earlier search opponent. Avoid
rebuilding all pairwise cells or repeating the old H074 matches initially.

| Candidate | Why include it | Canonical identity |
|---|---|---|
| C2 | Uniform four-ply reference | 4,096 opening updates, 4k later extra edges / 512 updates |
| C4 | Additional opening expansion | Full four ply + 1M extra edges, 4,096 opening updates; same later budget as C2 |
| Large original 8192 | Latest original-M large-search recipe | 3.12M opening edges / 8,192 updates; 64k later extra edges / 1,024 updates |
| G100 refit | Required control for the handoff change | Saved refitted-M 4,096 opening; same large later budget |
| G50 | Regularized handoffs | Exactly G100's opening/M; 50/50 gadget/reference mixture later |

A manageable first tranche would score C4 and Large8192 against H152 and A011,
then G50 versus G100 directly. Add C2 against the same anchors to isolate the
opening-expansion comparison if that is the immediate research question.
G50 should also face H152/A011 before claiming broad superiority. C3 is a
useful subsequent addition for stronger later search; C1/C5 are lower priority
than these distinct comparisons.

Reuse only matches with identical frozen policy, solver/execution settings,
opponent and estimator identity. Keep both seat scores as well as their balanced
mean. Use the existing exact private-hand integration and independent hybrid
rollout controls; precision targets should be based on a pilot's variance and
cost. Reuse saved openings and top up promising or ambiguous cells, rather than
assuming a fixed trajectory count guarantees a desired CI. These comparisons
measure transfer and non-transitive matchups, not exact exploitability.

## Existing candidate seat scores

| Candidate | Opponent | P1 win % [95% CI] | P2 win % [95% CI] | Balanced % [95% CI] | N / seat | Source |
|---|---|---|---|---|---|---|
| N006 | H074 | 51.624 [51.028, 52.220] | 49.569 [49.232, 49.906] | 50.596 [50.254, 50.939] | 128 | fresh |
| N006 | H152 | 51.251 [50.760, 51.743] | 49.019 [48.563, 49.475] | 50.135 [49.800, 50.470] | 128 | fresh |
| HALF0 | H074 | 51.596 [50.925, 52.267] | 50.306 [49.770, 50.842] | 50.951 [50.522, 51.381] | 128 | fresh |
| HALF0 | H152 | 50.963 [50.159, 51.768] | 50.099 [49.670, 50.527] | 50.531 [50.075, 50.987] | 128 | fresh |
| CALL4 | H074 | 49.734 [49.489, 49.979] | 49.807 [48.964, 50.650] | 49.771 [49.332, 50.210] | 128 | fresh |
| CALL4 | H152 | 49.422 [48.992, 49.853] | 49.716 [49.158, 50.273] | 49.569 [49.217, 49.921] | 128 | fresh |
| N006 | HALF0 | 51.151 [50.384, 51.918] | 47.846 [46.680, 49.011] | 49.498 [48.801, 50.196] | 128 | fresh |
| N006 | A011 | 50.991 [50.253, 51.729] | 48.205 [47.734, 48.676] | 49.598 [49.161, 50.036] | 128 | fresh |
| HALF0 | A011 | 50.927 [50.016, 51.838] | 48.330 [47.328, 49.332] | 49.629 [48.952, 50.306] | 128 | fresh |
| CALL4 | A011 | 49.717 [49.382, 50.052] | 47.618 [46.651, 48.584] | 48.667 [48.156, 49.179] | 128 | fresh |

## Artifacts and interpretation

`artifacts/pbs_matrix_extension_20261116/`: frozen model, manifest, per-trajectory raw/control scores, partial pools, results, event log and status. Learner checkpoint remains in `artifacts/pbs_dense_data_20261116/`.

Historical reference: [13 November matrix](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md). The initial table reuses the already-scored CALL4/H152, N006/H152 and HALF0/H152 pools explicitly; fresh planned pools replace those entries without selecting on score. The older raw pools remain saved. New search-vs-search cells are the main test of whether hybrid-only rankings generalize. Differences between candidate scores against a common opponent are not direct head-to-head results.

## Execution notes

### 17 November afternoon review

The final CALL4–A011 matchup completed at 12:41 UTC on the replacement GPU.
CALL4 scored **48.667% [48.156, 49.179]** balanced across seats: P1
49.717% [49.382, 50.052], P2 47.618% [46.651, 48.584]. This is clear
evidence of a loss to A011 in this matchup. HALF0 and N006 remain closer to
A011, but their intervals include 50%. The learned N006 correction has not
established an advantage over the no-network HALF0 baseline.

The separate approximate D1 pilot used its two-hour budget and completed
11 trajectories per seat rather than the planned 16. Its controlled N006
win estimates were 35.388% as P1 and 49.291% as P2. These are descriptive
unfinished-pilot scores, not a reliable exploitability estimate; fixed-N
confidence intervals are deliberately omitted. The shared opening consumed
36.1 minutes. See the [D1 report](2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md).

Training resumed without a reset. At inspection it had reached 97,070 new
labels, 107,529 replay rows and 13 fits, versus 56,927 labels and seven fits
at migration. Latest held-out weighted target RMSE was 0.07318; fit 6 had
0.08136 on its earlier, smaller corpus. That is encouraging fitting progress,
but the validation corpus changes and no newer playing-strength evaluation
has completed yet. The matrix continues to refer specifically to frozen fit 6.

All 42,867 original workspace files passed migration verification. The old
GPU was stopped with its disk retained; the new GPU is training with roughly
66 GiB of free disk space.



### 17 November overnight review

Nine of ten scheduled matchups completed: seven additional cells since the previous chat update. Each has 128 trajectories per seat; 2,304 scored trajectories across the nine cells. The older historical cells remain labelled separately.

| Completed job | Minutes |
|---|---|
| hybrid_N006 | 44.6 |
| hybrid_HALF0 | 35.5 |
| hybrid_CALL4 | 20.4 |
| pair_N006_HALF0 | 117.7 |
| pair_N006_A011 | 135.6 |
| pair_HALF0_A011 | 117.5 |

The last completed matchup was HALF0–A011 at 04:39 UTC. The final CALL4–A011 job reached the end of its first opening pass at 05:11 UTC, with no completed trajectories saved. Its in-memory opening work must be recomputed. The six completed jobs will be skipped on resume.

**Interpretation:** HALF0 remains a strong no-network reference: 50.53% [50.08,50.99] against H152 and 49.63% [48.95,50.31] against A011. N006 scores 50.14% [49.80,50.47] against H152, 49.60% [49.16,50.04] against A011, and 49.50% [48.80,50.20] directly against HALF0. These data do not establish that the learned correction improves strength. Against H152, N006 is particularly weaker in its P2 seat (49.02% versus HALF0’s 50.10%); its P1 point estimate is slightly higher. CALL4 scores 49.57% [49.22,49.92] against H152. Different search horizons and budgets mean this is a comparison of complete agents, not an isolated baseline ablation.

**Interruption:** all experiment processes were absent when inspected. The container started at 09:19:58 UTC; the last experiment event was 05:11:36 UTC. The saved logs do not establish why it originally stopped. Both nvidia-smi and an actual PyTorch CUDA allocation failed after the restart. Disk has about 67 GiB free, so this is not the experiment’s disk-space guard.

**D1 and learning:** N006 D1 never began, including its queued GPU parity gate. There are no new D1 scores. Learning also never resumed: the saved checkpoint remains at 56,927 new labels, seven student fits, and one completed collection cycle plus partial progress in the next. No CPU fallback was started.

The intended remaining order is CALL4–A011, bounded N006 D1, then checkpoint resume of learning. Restoring a working CUDA device is required first.


![Balanced head-to-head matrix](../../figures/pbs_matrix_extension_20261116.png)
