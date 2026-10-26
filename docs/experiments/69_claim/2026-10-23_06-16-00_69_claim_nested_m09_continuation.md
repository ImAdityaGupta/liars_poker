# Continuing the 69-claim nested meta loop after M08

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

**Started 23 October 2026, 06:16 UTC**, on the existing RTX 5090 instance `55757575`. The P1 policy still uses its tabular opening and first-response rows, then follows B from its third decision onward. At each meta iteration, one fresh full-game P2 depth-one responder to the **final** previous P1 snapshot is added as a frozen continuation option at the three-claim cut. Existing continuation columns remain reusable because the P1 suffix remains B.

M09 builds R8 against `solve_m08/snapshot_04000`, not the intermediate 2,000-update snapshot. Its menu is B, J, immediate Call, and R1–R8. The R8 column covers the same 52,394 three-claim public histories and 14,160 legal ordered hand pairs as the earlier columns; it averages 16 suffix rollouts per entry, with eight parallel workers. The dashboard at [localhost:18789](http://127.0.0.1:18789/) now points to `leaf_table_r8_full_16`, `solve_m09`, and `evaluation_m09`. The laptop tunnel is provided by [`tunnel_cfr69_nested_dashboard.ps1`](../../../scripts/tunnel_cfr69_nested_dashboard.ps1).

## Growing CFR+ schedule

The [continuous launcher](../../../scripts/start_cfr69_nested_meta_continuous.sh) now uses the final snapshot of Mᵢ as the source for Rᵢ, increases CFR+ by 1,000 updates per meta iteration, and keeps five 32,768-deal microbatches per update after the first three 1,000-update blocks:

| Iteration | Source snapshot | CFR+ updates | Microbatch schedule | Sampled deals per player |
| --- | --- | ---: | --- | ---: |
| M08, completed | M07 `snapshot_02000` | 4,000 | `2x1000,3x1000,4x1000,5x1000` | 458,752,000 |
| M09, running | M08 `snapshot_04000` | 5,000 | `2x1000,3x1000,4x1000,5x2000` | 622,592,000 |
| M10, queued | M09 `snapshot_05000` | 6,000 | `2x1000,3x1000,4x1000,5x3000` | 786,432,000 |

Each solve checkpoints every 50 updates and saves playable snapshots every 200. The snapshot sweep uses eight 8,192-game depth-one samples per checkpoint. The final evaluation uses the established fixed B/J comparisons and a fresh depth-one responder over 64 × 8,192 games. The launcher automatically proceeds to the next meta iteration when these stages complete, subject to its existing 5 GiB free-disk gate. It leaves the VM running.

## Launch and checks

`bash -n` passed on the 5090. The launcher's no-work plan mode printed `M9: source=.../solve_m08/snapshot_04000, final=05000, sampling=--batch 32768 --microbatch-schedule 2x1000,3x1000,4x1000,5x2000`. The resumed loop runs in tmux session `cfr69_nested_meta_auto`. Process inspection confirmed the launcher, M09 dashboard, parallel R8 builder, and all eight R8 workers. The dashboard served M09 state on the VM and through the laptop tunnel; its R8 history count advanced from 5 to 85 during verification. GPU utilization was 66% with 23.3 GiB used during early column construction.

The prior M04–M07 transitions took about two hours each by final-evaluation timestamps. M08's CFR+ stage took 1,552 seconds; R7 column construction recorded 3,226 seconds of parallel work, with additional elapsed time during interruptions. M09 adds one menu option and raises the solve sampling budget by 36% over M08. Allow roughly 2–3 hours for M09, with the R8 value column expected to dominate. This is a planning range, not a deadline.

At launch, the VM had about 11 GiB free. An additional value column uses roughly 1.4 GiB and a completed M08 solve directory uses roughly 2.2 GiB. The current disk gate may stop the loop after a later iteration; no historical files were deleted or moved as part of this launch.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.


### Hypothesis and completed outcome

Adding fresh responders to the continuation menu should expose weaknesses in
the current early policy. Re-solving can then improve P1's first two decisions
while reusing all existing columns because its later policy remains B.
M09 and M10 both completed, using the final preceding snapshots and the growing
CFR+ schedule above. M training is now paused; M10 is the fixed P1 prefix used
by the later suffix experiments.

The table uses each round's saved **final whole-game evaluation**, all from
**P1's perspective**. It includes the preceding trajectory for context.
These are the original final-evaluator scores, not retrospectively substituted
scores from the later hybrid evaluator/seed. They should not be spliced into
one paired time series with those later measurements.

| Policy | Final snapshot | P1 wins against own fresh D1 [95% CI] |
|---|---|---|
| M02 | snapshot_01000 | 46.9272% [46.8206, 47.0338] |
| M03 | snapshot_02000 | 48.3185% [48.2032, 48.4339] |
| M04 | snapshot_02000 | 48.5859% [48.4788, 48.6930] |
| M05 | snapshot_02000 | 48.6349% [48.5237, 48.7460] |
| M06 | snapshot_02000 | 48.6705% [48.5487, 48.7922] |
| M07 | snapshot_02000 | 48.7172% [48.5975, 48.8369] |
| M08 | snapshot_04000 | 48.8676% [48.7273, 49.0078] |
| M09 | snapshot_05000 | 48.8737% [48.7369, 49.0106] |
| M10 | snapshot_06000 | 48.8246% [48.6899, 48.9593] |

The original final evaluations use 64 replicates of 8,192 games (524,288 games).
M01 and the within-round checkpoint curves are documented in the
[M-series comparison and trajectory report](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md).

M10's fixed-opponent evaluation (262,144 games per opponent) gives:

- Against B: **50.0871% P1 wins**, paired gain over the baseline **+0.2185 pp
  [0.0657, 0.3713]**.
- Against J: **52.7112%**, paired change **-0.7084 pp [-0.8571, -0.5598]**.
- Against always CALL: **61.0150%**, computed exactly over chance and openings.

### Interpretation and next step

The large gain occurred in the early menu expansions. The final M08-M10 scores
are close; these results do not establish a further improvement from the longer
M09/M10 solves. Fixed-J performance and fresh-D1 performance move differently,
so neither alone measures universal policy quality. Selecting M10 provides a
concrete completed prefix, not evidence that it strictly dominates every M08/M09
snapshot. Improving later play requires a different experiment because this
entire series retains B from P1's third decision.

The [hybrid screen](2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md) tests that later-play problem.
