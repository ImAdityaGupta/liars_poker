# 30 claims: continue the late `5e-5` regret-LR fork

**Status (9 October 2026): training and depth-2 evaluation complete through 1,350 measured minutes; both rented VMs stopped after local backups.** This is a continuation of the existing `5e-5` fork, not a new seed or a replay of its `1e-4` control.

## Question

The first RTX 5090 fork used regret-fit LR `1e-4` from 210 measured training minutes through about 1,350 minutes. A second fork split from its 960-minute checkpoint and changed only the regret-fit LR to `5e-5`, but stopped after about 109 additional training minutes. Was that too short for the lower rate to help late in training?

The earlier [RTX 5090 run report](2026-10-06_16-30-00_30_claim_rtx5090_current_run.md) contains the control trajectory. The selected 1,110-minute `1e-4` policy later scored 0.017200 in [exact BR](2026-10-09_00-00-00_30_claim_streaming_exact_br.md), but a full exact evaluation at every new snapshot is too expensive. This continuation uses the same depth-2 responder and deterministic shard IDs as the old screens. Depth-2 scores remain lower bounds, with Monte Carlo uncertainty and an unknown, policy-dependent gap to exact BR.

## Run and comparison

- Resume the archived `1069m_latest.pt` checkpoint of `cfr30_5090_lr5e5_fork_0960_20261007`, which contains iteration 53,121 and 1,069.24 measured training minutes. The checkpoint and matching manifest came from the verified local archive described in `artifacts/cfr_plus_30_5090_archive/README.md`.
- Keep the stored seed, reservoirs, networks, optimizer state, root ramp, six online strategy steps, and O4 fit unchanged. Continue at constant regret LR `5e-5` to **1,350 total measured training minutes**. Save O4 policies every 30 minutes, with rolling and hourly resumable checkpoints.
- Compare against the existing `1e-4` policies at the **same training minute** on shared depth-2 shard IDs. The primary comparison is the late trajectory, not a cherry-picked minimum. Increasing roots slow late iterations. Use the paired per-sweep differences rather than comparing summaries with different shard counts.
- A sustained lower score would support a later LR drop. A flat or worse score does not prove `5e-5` is intrinsically wrong: the branches can differ in optimization dynamics and the depth-2 estimator is not exact BR.

## Rentals and evaluation queue

| Role | Vast instance | GPU | Rate including 100 GB disk |
| --- | ---: | --- | ---: |
| Trainer | `54992134` | RTX 5090 | ~$0.521/hour |
| Evaluator | `54992125` | RTX 4060 Ti 16 GB | ~$0.174/hour |

Both were on-demand rentals at a combined quoted rate of about **$0.696/hour** while running. The local watchdog at `scripts/watch_cfr30_lr5e5_resume.ps1` did not finish the shutdown; the completed results were instead copied and SHA-256-verified manually before both instances were **stopped, not destroyed**. The trainer's policy/log archive and final resumable checkpoint, plus the evaluator's shard archive, are in `artifacts/cfr30_lr5e5_resume_20261009/`.

The evaluator starts with the three existing `5e-5` policies (990, 1,020, 1,050 minutes) and their saved paired shards, so that work is not repeated. It gives every newly delivered O4 policy **90 shards first**: each shard scores both seats with 58 weighted 35-hand sweeps per seat. When no new 90-shard work is pending, it fills idle GPU time with further **10-shard rounds** on older fork snapshots. An in-progress shard finishes when a new policy arrives; the next shard goes to the newest 90-shard backlog. After the final snapshot is delivered, `ALL_DONE` suppresses further optional rounds, the queue drains the required shards and exits. `scripts/evaluate_cfr_plus_30_precise.py` was fixed so a block with only one completed seat cannot be mistaken for a fully started block.

The source sent to both rentals is the local code archive with SHA-256 `8e4cb1ba91af6afb9ec4ccc28d2a743d3710bc707460754d6a0944c74aa41897`. Both use PyTorch 2.8.0+cu128. The trainer resumed at iteration 53,121, and its 1,080-minute snapshot was saved, transferred, and detected by the queue. At that point trainer disk usage was about 12 GB of 100 GB; O4 snapshot data are about 47 MB each, and only four recent checkpoint archives are retained.

## Archived run

- Trainer: `artifacts/cfr30_lr5e5_resume_20261009/train_results.tar.gz` and `final_checkpoint.pt.zst`. Both matched remote SHA-256 checksums before the RTX 5090 was stopped.
- Evaluator: `artifacts/cfr30_lr5e5_resume_20261009/eval_results.tar.gz` and `eval_summary_final.json`. The shard archive matched its remote SHA-256 checksum before the evaluator was stopped.
- Both Vast instances reported `exited` after the stop requests. Their stopped disks remain, but the verified local files do not depend on restarting them.

## Results

The trainer finished at iteration **58,456** and saved the 1,350-minute O4 policy. The evaluator completed at least 90 shards for each of the 13 fork snapshots. We recomputed both policies' scores on the **same shard IDs and 58 sweeps per shard**, then calculated the per-sweep difference `5e-5 minus 1e-4`. Negative favors `5e-5`. Each interval is the nominal 95% Monte Carlo interval for that paired difference, not a confidence interval for exact exploitability.

| Training min | Common shards | `1e-4` score | `5e-5` score | Paired difference [95% interval] |
| ---: | ---: | ---: | ---: | ---: |
| 990 | 99 | 0.01277 | 0.01341 | +0.00064 [-0.00038, +0.00165] |
| 1,020 | 99 | 0.01341 | 0.01303 | -0.00038 [-0.00136, +0.00060] |
| 1,050 | 99 | 0.01336 | 0.01303 | -0.00033 [-0.00148, +0.00082] |
| 1,080 | 99 | 0.01317 | 0.01227 | -0.00090 [-0.00211, +0.00031] |
| 1,110 | 99 | 0.01245 | 0.01245 | +0.00000 [-0.00115, +0.00116] |
| 1,140 | 99 | 0.01326 | 0.01291 | -0.00034 [-0.00187, +0.00119] |
| 1,170 | 99 | 0.01351 | 0.01329 | -0.00022 [-0.00176, +0.00132] |
| 1,200 | 99 | 0.01349 | 0.01288 | -0.00062 [-0.00227, +0.00103] |
| 1,230 | 99 | 0.01347 | 0.01382 | +0.00035 [-0.00118, +0.00188] |
| 1,260 | 99 | 0.01441 | 0.01326 | -0.00114 [-0.00266, +0.00037] |
| 1,290 | 99 | 0.01388 | 0.01285 | -0.00103 [-0.00268, +0.00062] |
| 1,320 | 99 | 0.01395 | 0.01327 | -0.00068 [-0.00223, +0.00086] |
| 1,350 | 90 | 0.01345 | 0.01390 | +0.00045 [-0.00131, +0.00221] |

![Matched-shard depth-2 scores and paired differences](../../figures/experiment_cfr_plus_30_lr5e5_continuation_paired.png)

**Conclusion:** The extra ~281 measured minutes of `5e-5` training did not produce a clear late improvement over continuing `1e-4`. All 13 individual paired intervals include zero; the final snapshot is slightly worse in point estimate, but inconclusive. Within the `5e-5` branch, 1,350 minus 1,080 minutes is **+0.00111 [-0.00069, +0.00291]** on 90 common shards: no demonstrated late progress there either. Averaging each policy's paired difference across the 13 snapshots first, then estimating variation across the same 90 shard IDs, gives **-0.00040 [-0.00119, +0.00038]**. This exploratory trajectory average also includes zero. Thus a small benefit remains possible, but there is no evidence here for a substantial or sustained gain from the additional LR drop.

The earlier live, **unpaired** summaries misleadingly suggested that `5e-5` was consistently worse: the fork had 178-180 shards for most snapshots while the archived control had 99. Reusing identical shard IDs removes that sample-set difference and reverses several point comparisons. The first three fork snapshots predate this continuation; the post-resume evidence starts at 1,080 minutes. The depth-2 responder is still only a lower bound on exact BR. In particular, do not compare these depth-2 scores directly with the control's **exact** 1,110-minute score of 0.017200.

The two runs also completed nearly the same number of CFR+ iterations at a matched late time: at 1,320 minutes, `5e-5` had 57,931 iterations and `1e-4` had 58,149. The observed comparison is therefore not mainly an iteration-count difference.

The paired results and plot are reproduced by `scripts/plot_cfr_plus_30_lr5e5_continuation.py`; numeric output is in `docs/data/cfr_plus_30_claim_first_run_20261003/lr5e5_continuation_paired.json`. The source per-shard data are in the archived control evaluation and this run's local `eval_results.tar.gz`.
