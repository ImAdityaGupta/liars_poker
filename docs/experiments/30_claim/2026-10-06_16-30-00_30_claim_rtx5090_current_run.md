# 30-claim RTX 5090 run and regret-LR fork

**Status (7 October 2026, 19:10 UTC):** The original run stopped after 240 minutes. The first fork, from the original 210-minute checkpoint at regret-fit LR `1e-4`, stopped around 1,350 minutes. A second fork is training from the first fork's 960-minute checkpoint at regret-fit LR `5e-5`. Its first new O4 snapshot is due at 990 minutes.

## Setup and question

Both trajectories use the 30-claim spec (`r5_s4_h3_hp2ptq_ss`), a 2,048×2,048 regret network, a 1,024×1,024 O4 average network, aggregate-then-clip cumulative regret targets, a K ramp from 1,024 to 16,384 over 24 hours, 24 regret-fit steps, and six online strategy-fit steps. The fork changes only the regret-fit learning-rate schedule: the original inverse schedule was around `4e-5` by 210 minutes; the fork uses constant `1e-4` thereafter. The purpose is to see whether regret learning continues after the original trajectory's depth-2 score flattened.

The old VM evaluates each saved O4 policy with a depth-2 expectimax responder using exact opponent-hand beliefs, hand stratification, and terminal belief averaging. It first gives each new policy 90 paired shards, then uses spare GPU time for further shards of the fork and original 240-minute control. The same shard IDs across policies permit paired comparisons. Scores are **discovered exploitability lower bounds**: their Monte Carlo intervals do not quantify the gap to a stronger or exact best response.

**Exact-BR follow-up (9 October):** The fork's 1,110-minute O4 policy has [exact exploitability 0.017200](2026-10-09_00-00-00_30_claim_streaming_exact_br.md), compared with its depth-2 estimate of 0.012447 ± 0.002847 (95% Monte Carlo half-width). The point estimates differ by about 0.00475. This is encouraging in absolute terms, but about 28% of the exact score, and it does not establish the depth-2 gap for other snapshots. All trajectory and paired comparisons below remain **depth-2 versus depth-2**, not exact exploitability comparisons.

## Results through 1,320 minutes

The table uses the captured evaluation summary; extra shards are still accumulating. Each half-width is a 95% Monte Carlo interval for that policy's fixed depth-2 responder score.

| Policy | Training min | Iteration | Depth-2 score | 95% half-width | Paired shards |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 150 | 17,217 | 0.01834 | 0.00302 | 90 |
| Original | 210 | 21,776 | 0.02067 | 0.00299 | 90 |
| Original | 240 | 23,773 | 0.01904 | 0.00291 | 98 |
| Fork | 240 | 23,784 | 0.01810 | 0.00291 | 98 |
| Fork | 450 | 34,773 | 0.01666 | 0.00289 | 96 |
| Fork | 750 | 45,195 | 0.01450 | 0.00289 | 98 |
| Fork | 960 | 50,679 | 0.01315 | 0.00291 | 99 |
| Fork | 1,110 | 54,016 | 0.01245 | 0.00285 | 99 |
| Fork | 1,200 | 55,852 | 0.01349 | 0.00291 | 99 |
| Fork | 1,320 | 58,149 | 0.01395 | 0.00291 | 99 |

For a direct comparison, we recomputed the 750-minute and 240-minute fork scores on their **98 shared shard IDs**. The difference (750 minus 240) was **−0.00360**, with a nominal paired 95% interval of **[−0.00636, −0.00083]**. The 690-minute difference from 240 was −0.00256 [−0.00508, −0.00003]. The 750-minus-690 interval still includes zero (−0.00112 [−0.00301, +0.00077]). These comparisons were selected after seeing the trajectory, so treat the intervals as exploratory rather than a prespecified significance test.

The fork improved substantially through roughly 1,100 minutes, but the recent 1,200–1,320-minute scores are flat or slightly higher. On shared shards, 1,320 minus 750 minutes is −0.00044 [−0.00287, +0.00199], and 1,320 minus 1,110 is +0.00151 [−0.00027, +0.00328]. Neither shows a clear recent change. The original run stopped at 240 minutes, so these data do **not** isolate the LR change as the cause of the earlier improvement. Depth-2 scores alone cannot establish that true exploitability fell by the same amount.

## What the earlier W2048 run tells us

At **matched training minutes**, the 5090 fork is ahead: at 1,320 minutes the earlier W2048 policy scored 0.01788 against 0.01395 for the fork. Their paired difference (fork minus W2048) on 90 shared shards is −0.00348, nominal 95% interval [−0.00678, −0.00017]. The earlier run's final 1,440-minute score was 0.01765. These are wall-clock comparisons across different hardware and recipes.

The **iteration comparison changes the reading**. The earlier W2048 run ended at only 15,608 iterations; the fork began at 21,776 iterations and its first evaluated policy is at 23,784. Therefore there is **no observed iteration overlap between W2048 and the fork**. The useful overlap is with the 5090 *original* trajectory:

| Run and snapshot | Iterations | Depth-2 score |
| --- | ---: | ---: |
| Earlier W2048, 720 min | 11,499 | 0.02377 |
| 5090 original, 90 min | 11,585 | 0.02398 |
| Earlier W2048, 1,440 min | 15,608 | 0.01765 |
| 5090 original, 120 min | 14,542 | 0.02060 |
| 5090 original, 150 min | 17,217 | 0.01834 |

At about 11.5k iterations, the two runs are essentially level. Around 15–17k, the earlier W2048 policy looks at least competitive with the original 5090 trajectory; matched-shard comparisons of the nearest snapshots do not show a clear difference. This makes it **plausible** that W2048 could have improved further had it completed many more iterations. It does not establish that it would reach the fork's 0.013–0.014 range: the earlier run never reached the fork's iteration range, and its LR remained `1e-3` rather than the fork's `1e-4`.

Iterations are not equal units of work here. The root schedules advance with **training time**: at roughly 11.5k iterations the earlier run's nominal K was about 8,704 versus about 1,984 for the 5090 original; around 15k iterations it was about 16,384 versus 2,304. The older run also used a 512-wide O4 network, a 1,024 regret-fit batch and a 4M strategy buffer; the 5090 recipe uses 1,024-wide O4, a 4,096 regret-fit batch and an 8M strategy buffer. These differences and hardware throughput prevent a clean algorithmic conclusion from either the time plot or the iteration plot alone.

## Comparison plots

All plots use a log scale for the score. The full iteration plot is log-log, with iteration count `t` on the x-axis; `K` elsewhere in this project means roots per iteration. The zoomed overlap plot keeps a linear iteration axis for close comparison. The older W512/W2048 and June policies provide context, but their recipes and hardware differ. The fork and original share a checkpoint through 210 minutes. The zoomed iteration plot shows the only observed W2048 overlap; the full plot shows the fork continuing beyond it.

![Depth-2 response by training time](../../figures/experiment_cfr_plus_30_5090_vs_previous_time.png)

![Depth-2 response by training iteration](../../figures/experiment_cfr_plus_30_5090_vs_previous_iterations.png)

![Observed overlap between earlier W2048 and the original 5090 trajectory](../../figures/experiment_cfr_plus_30_5090_iteration_overlap.png)

## Checkpoints and continuation

The first fork retains its hourly archives, policy snapshots, and `latest_checkpoint.pt`; it stopped around 1,350 minutes. Nine redundant half-hour archives through 750 minutes were removed earlier. The first fork's 960-minute archive is the second fork's source. The second fork keeps its own rolling checkpoint, hourly archives, and 30-minute policy snapshots. At most 24 recent archives are retained per run, so older archives can age out unless pinned. The original run's 210-minute source checkpoint stays pinned separately.

The compact snapshot indexes and evaluation summary live in [`docs/data/cfr_plus_30_claim_first_run_20261003`](../../data/cfr_plus_30_claim_first_run_20261003). Refresh those files from the VMs and run:

```powershell
.venv\Scripts\python scripts\plot_cfr_plus_30_5090_comparison.py
```

## Second LR fork (started 7 October)

The first fork's depth-2 scores improved through roughly 1,100 minutes, then stopped showing a clear gain. To test whether another regret-fit LR reduction helps, the second fork restores the **960-minute hourly checkpoint** (iteration 50,679) and changes only the constant regret-fit LR from `1e-4` to `5e-5`. The checkpoint is the closest retained hourly state before the proposed ~990-minute change point; **the LR actually changes at 960 minutes**, and the first new O4 policy is saved at 990 minutes. Both forks retain their separate policies and checkpoints. The new branch targets 1,620 total measured training minutes, saves O4 every 30 minutes, and archives resumable checkpoints hourly. The old VM receives and evaluates its policies independently; the dashboard at local port `18774` plots both forks.

This is an exploratory continuation, not proof that the LR caused any subsequent improvement. Compare both branches at the same training minute and, preferably, on shared evaluation shard IDs. Depth-2 scores remain lower bounds on true exploitability.
