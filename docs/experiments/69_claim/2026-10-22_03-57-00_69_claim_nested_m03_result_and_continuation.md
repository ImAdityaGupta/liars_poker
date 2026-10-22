# 69 claims: M03 result and automatic continuation

**22 October 2026.** M03 solves P1's opening and first response with the B, J, immediate Call, R1, and R2 continuation menu. P1 follows B after its first response. R2 is the full depth-one P2 responder frozen against M02. The R2 value column used 16 suffix rollouts per leaf. The M03 CFR+ run completed **2,000 updates**, with two 32,768-deal microbatches aggregated before regret clipping for each traverser at each update, or 131,072,000 sampled deals per player.

| P1 policy | P1 wins vs own fresh P2 depth-one responder | P1 wins vs fixed B | P1 wins vs fixed J |
| --- | ---: | ---: | ---: |
| Pure B | 45.7154% (historical corrected run) | 49.8686% | 53.4196% |
| M01 | 44.6693% | 50.6880% | 54.0003% |
| M02 | 46.9272% | 50.0087% | 52.8423% |
| **M03, 2,000 updates** | **48.3185% [48.2032, 48.4339]** | **50.1229%** | **52.7002%** |

M03 gains **1.3913 percentage points** over M02 against each policy's own fresh depth-one responder and **2.6031 points** over pure B. It gains 0.2543 points against fixed B relative to pure B, paired 95% interval [0.1115, 0.3971] points. It loses 0.7194 points against fixed J relative to pure B, paired interval [-0.8583, -0.5805] points. Relative to M02, the fixed-opponent figures move about +0.1142 points against B and -0.1421 against J; these are descriptive differences, without a new paired M03-versus-M02 interval. The depth-one intervals describe whole-game sampling error conditional on the constructed responder; they do not measure whether this responder is the strongest possible attacker.

The full [M03 metrics](../../../artifacts/cfr69_nested_meta_20261021/evaluation_m03/metrics.json), corrected [snapshot trend](../../../artifacts/cfr69_nested_meta_20261021/snapshot_sweep/trend.json), and playable [2,000-update snapshot](../../../artifacts/cfr69_nested_meta_20261021/solve_m03/snapshot_02000/complete.json) are saved on the laptop, with SHA-256 matches to the 5090 copies. The snapshot directory also contains `opening.npy` and `response.npy`. The prior [M02 policy comparison](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md) explains the policy representation and earlier behavior changes.

## Dashboard correction and next iteration

The M03 launcher evaluated `solve_m03/snapshot_02000` with 64 replicates of 8,192 games, and also scored snapshots every 200 CFR+ updates with eight replicates. The old score-promotion script incorrectly labelled the final **2,000-update** score as update 1,000. Its corrected version reads the actual update number from `metrics.snapshot`. The saved eight-replicate M03 points were restored, then the final score was promoted at 2,000. The corrected update-1,000 point is 48.3019% from eight replicates; the final update-2,000 point is 48.3185% from 64. The [dashboard](http://127.0.0.1:18789/) now has the right labels.

The M03 launcher ended after promotion; it had no step to start M04. The new [continuous launcher](../../../scripts/start_cfr69_nested_meta_continuous.sh) is running in `cfr69_nested_meta_auto` on the existing 5090. M04 first builds **R3**, a full depth-one P2 continuation against M03's evaluated 2,000-update policy, then solves the six-option menu B/J/Call/R1/R2/R3 for 2,000 CFR+ updates, scores intermediate snapshots, evaluates the final policy against B, J, and a fresh depth-one responder, and continues to the next meta iteration. The launcher checks for completed stages before rerunning them. Its dashboard is still on port 18789.

At launch the trainer had 7.2 GiB free. A completed leaf column and solve used about 2.6 GiB in M03. The continuous launcher stops **before starting another iteration** if free space is below 5 GiB; it preserves the rented VM and existing outputs. Check `artifacts/cfr69_nested_meta_20261021/auto_run.log` and the current leaf-table `progress.json` if the dashboard stops advancing. M04 had initialized eight R3 workers when this note was written. These results improve the current depth-one attacker metric, while the J regression makes fixed-opponent and stronger-attacker checks important before treating M03 as generally stronger.

## M08 final long solve (22 October update)

M04 through M07 completed. At the user's request, **M08 is the final meta iteration**. Its R7 leaf column remains a 16-rollout, eight-worker full depth-one continuation calculation. After that column finishes, M08 CFR+ will use 4,000 updates with 32,768 deals per microbatch and an increasing number of microbatches aggregated before each regret projection: 2 for updates 1–1,000, 3 for 1,001–2,000, 4 for 2,001–3,000, and 5 for 3,001–4,000. This totals **458,752,000 sampled deals per player**, compared with 131,072,000 in M07. The larger later updates also contribute more samples to the saved average strategy.

M07's 2,000-update solve took 638.8 seconds, including about 214 seconds before its first logged updates. Scaling its sampling work to the M08 schedule suggests roughly **30 minutes of CFR+ wall time**; the extra menu option and system conditions can move this estimate. Checkpoints remain every 50 updates and snapshots every 200. The snapshot sweep scores through update 4,000, then the final `snapshot_04000` gets the usual fixed B/J and fresh depth-one evaluation. The launcher exits after promoting that result, without starting R8 or M09. It does not stop the VM. The existing M08 table was resumed from its saved worker checkpoints after switching launchers.

To reduce M08's GPU allocation peak, the solver now preallocates the complete continuation tensor and copies each saved column into it in chunks. The earlier loader repeatedly concatenated an increasingly large tensor. This changes table loading only; the values and CFR+ update equations remain the same.
