# Q02 continuation throughput sweep and resumed setting

**23 October 2026, Europe/London.** Instance `55757575`, RTX 5090. Q02's eight-worker continuation builder was paused at durable checkpoints, benchmarked in isolation, and restarted with the selected code. The VM was left running. This follows the [performance postmortem](2026-10-23_17-19-00_69_claim_q_continuation_performance_postmortem.md).

## Decision

Use the M-style vectorized probability fetch in `build_cfr69_p2_p1_d1_column.py`, with **32 responder information states per choice group**, a **512-public-history cap per policy-network forward**, and **eight column workers**. The saved Q02 column resumes in place. Its first observed resumed count was **1,825/52,394** histories; worker commands showed all eight using `--fetch-mode vectorized --max-batch-histories 512 --responder-history-batch 32`.

This setting was selected from **completed roots per wall time**, including eight-worker GPU contention. A single isolated root gave a misleading ranking: at index 198 with one rollout, the original path took 17.3 seconds and a vectorized 512-cap path took 20.0 seconds. Across ten roots with eight workers, the same setting was much faster. The gain comes from serving concurrent probability requests more efficiently, rather than doing less responder work.

## Worker-count sweep

All cases used public indices 198–207, 14,160 hand pairs per root, **one rollout per pair**, and identical seed/deal order. Each case started fresh. Times include process setup and all ten roots.

| Fetch path | Workers | Forward cap | Responder group | Wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Original Q | 1 | 32 | 32 | 135.0 |
| Original Q | 2 | 32 | 32 | **115.0** |
| Original Q | 4 | 32 | 32 | 125.1 |
| Original Q | 6 | 32 | 32 | 130.0 |
| Original Q | 8 | 32 | 32 | 130.1 |
| Original Q | 10 | 32 | 32 | 135.1 |
| Vectorized | 1 | 512 | 32 | 100.0 |
| Vectorized | 4 | 512 | 32 | 40.0 |
| Vectorized | 8 | 512 | 32 | **35.0** |
| Vectorized | 4 | 4,096 | 32 | 70.0 |
| Vectorized | 8 | 4,096 | 32 | 60.0 |

The best original Q worker count was two on this subset. Eight workers remained preferable after vectorization. Larger network batches slowed the vectorized path on this workload.

## Cap, group, and high-end probes

The first nine rows below used the same ten roots and eight workers at one rollout. The last two timed **only root 198 with one worker** and therefore are not directly comparable in wall time.

| Workload | Responder group | Forward cap | Wall seconds |
| --- | ---: | ---: | ---: |
| Ten roots, eight workers | 32 | 128 | 45.0 |
| Ten roots, eight workers | 32 | 256 | 50.0 |
| Ten roots, eight workers | 32 | **512** | **35.0** |
| Ten roots, eight workers | 32 | 1,024 | 55.0 |
| Ten roots, eight workers | 32 | 2,048 | 55.0 |
| Ten roots, eight workers | 32 | 4,096 | 60.0 |
| Ten roots, eight workers | 64 | 512 | 50.0 |
| Ten roots, eight workers | 128 | 512 | 60.0 |
| Ten roots, eight workers | 256 | 512 | 90.0 |
| Root 198, one worker | 128 | 8,192 | 72.2 |
| Root 198, one worker | 256 | 16,384 | 92.3 |

At group 256/cap 16,384, the 8,000-history probability cache churned: the fallback policy path made about 27,179 extra network queries. This helps explain that extreme case. It does not prove a larger cache would never help, but the group-32/cap-512 result is much better without extra memory.

## Production-shaped comparison and value check

Both Q paths evaluated public indices **198–205** with **16 rollouts per hand pair and eight workers**, identical seeds and input arrays. Original Q took **385.1 seconds**; selected vectorized Q took **65.0 seconds**, a **5.92× wall-time speedup**. The same-root M responder, with its different saved policy and responder seat, took **61.4 seconds for root 198 alone with one worker**. Matching the public root does not match the policy workload, so this is context rather than a direct speed ratio.

The Q value arrays had shape `8 × 14,160`. **113,259 of 113,280 saved float16 values matched exactly.** The 21 changed values all occurred at root `(0,4,5)` for P1 hand 27. The largest individual saved-value difference was 0.5342; mean absolute difference over the table was `1.57e-5`. A one-rollout, ten-root comparison had no changed values.

A targeted responder check found one changed later P1 action: at history `(0,4,5,7,9,11)` and P1 hand 27, original Q selected CALL and vectorized Q selected claim 30. Their first later P1 choices matched, as did 693 of the 694 enumerated second-response histories for that hand. The depth-one scores were nearly tied:

| Fetch path | CALL score | Claim-30 score | Preferred action |
| --- | ---: | ---: | --- |
| Original | 4.720622985 | 4.720621426 | CALL by `1.56e-6` |
| Vectorized | 4.720620363 | 4.720622693 | Claim 30 by `2.33e-6` |

The different network-forward batch shapes change floating-point results in the final digits. That near tie flips a deterministic responder action, which can produce a much larger **realized** difference for individual hand-pair rollouts. This diagnostic found no omitted branch or different first response. The aggregate discrepancy is small relative to the Monte Carlo noise in a 16-rollout continuation table; the two versions should still be treated as slightly different approximate responders, not bit-for-bit identical policies.

## Artifacts and limits

VM benchmark outputs are in `artifacts/cfr69_q_worker_sweep_20261023/`, `artifacts/cfr69_q_refine_sweep_20261023/`, and `artifacts/cfr69_q_production_perf_20261023_c512_g32_w8/`. The two production Q value arrays and hand-pair indices were copied locally to `artifacts/cfr69_q_production_perf_local_20261023/` for inspection. The source scripts are `scripts/build_cfr69_p2_p1_d1_column.py`, `scripts/start_cfr69_q_worker_sweep.sh`, `scripts/start_cfr69_q_refine_sweep.sh`, `scripts/start_cfr69_q_production_perf.sh`, and `scripts/diagnose_cfr69_q_choice_difference.py`.

The ten early roots were selected because they are costly and comparable across configurations. Their throughput does not by itself predict the full 52,394-root column: later roots are often cheaper and cached histories differ. Live Q02 progress should be used for a whole-column estimate after enough optimized roots have completed. The VM's pre-sweep builder was preserved as `scripts/build_cfr69_p2_p1_d1_column_before_sweep.py` on the VM; it was not restored because the measured optimized path was chosen for Q02.

## Q02 memory failure and checkpointed restart

The first optimized production session advanced to **6,835/52,394** roots, then stopped when one worker was killed with signal 9. The container recorded an out-of-memory kill at its approximately 135 GiB memory limit. The progress file still said `running` because the parent exited before updating it. Twenty unrelated, older guarded-LP workers were also resident on the VM; they were left untouched.

The Q builder now checkpoints and exits each worker after at most **40 new roots**. Its parent relaunches that worker from its saved partition checkpoint. This bounds the lifetime of responder and policy caches without changing the rollout estimator, root seeds, or completed values. A separate three-root smoke test with recycling after every root completed and retained all three checkpoints. Q02 briefly resumed at a 100-root interval, advanced to 6,950 roots, then was paused again when memory rose from about 73 to 103 GB in roughly 100 seconds. It resumed from those checkpoints with the shorter interval, eight workers, and the vectorized fetch settings.

The pre-failure optimized production rate was about **1.85 roots/s** over roughly 2,715 seconds. At that rate the remaining 45,559 roots would need about **6.8 hours**, plus the later Q02 CFR+ solve and evaluation. In the shorter-interval restart, the first worker recycled successfully: progress reached **7,140/52,394** in 200 seconds, memory was about **100 GB**, and the OOM counter remained at six. That startup-inclusive rate was about **0.95 roots/s**; holding it constant would imply roughly **13 hours** for the remaining table. A working range is therefore **7–13 hours**, because root costs vary substantially and later public roots are generally cheaper. Q01's 2,000-update CFR+ step took 464 seconds; Q02's larger menu will add some time after the table finishes.
