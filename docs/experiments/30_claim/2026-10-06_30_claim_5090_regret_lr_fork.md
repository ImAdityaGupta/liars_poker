# 30-claim regret-learning-rate fork

## Question

The main RTX 5090 run improved through roughly 150 training minutes, then its depth-2 responder score flattened or rose. Its inverse regret-fit learning-rate schedule had reached roughly `4e-5` by 210 minutes. Does holding that rate at `1e-4` restore progress?

The depth-2 score is a discovered lower bound, not exact exploitability. A change of a few thousandths needs paired-shard uncertainty and a longer trend before it can be trusted.

## Design

- Preserve the original run's completed 210-minute full checkpoint and allow it to finish its 240-minute O4 snapshot. Pause the original at 240 minutes; do not overwrite either checkpoint.
- Fork from the **210-minute** checkpoint, retaining networks, optimizer states, replay reservoirs, RNG state, iteration count, traversal schedule, and all settings except regret-fit learning rate.
- Use a constant regret-fit learning rate of `1e-4` in the fork through **1,620 total measured training minutes** (1,410 minutes beyond the 210-minute fork point). Save O4 policies every 30 minutes, including 240m through 1,620m.
- Send each O4 policy to the old VM's existing depth-2 responder queue. Compare the two runs at 240 minutes on matched evaluation shards. Later fork snapshots show its trajectory, but have no same-age original-run control until the original is resumed.

The 5090 script saves O4 policy snapshots every 30 minutes and now hard-links full checkpoints only on the hour, retaining at most 24 recent archives. The fork's initial 210-minute archive may age out when that limit is reached; the original run's 210- and 240-minute source checkpoints are pinned separately. The rolling `latest_checkpoint.pt` remains resumable between hourly archives. An atomic checkpoint write still needs temporary free space.

## Run status

The original 240-minute O4 policy and full checkpoint were saved, and the original trainer paused. Its policy reached the old VM evaluation inbox. The fork loaded the 210-minute checkpoint at iteration 21,776 and records `regret_learning_rate=0.0001` in `training.jsonl`. On 7 October it saved a graceful checkpoint at 766.6 minutes and resumed with the 1,620-minute target. Nine redundant half-hour fork checkpoint archives were removed; the hourly archives, rolling checkpoint, and policy snapshots remain. The fork has a separate run directory, publisher, and dashboard series.

The depth-2 score fell from 0.01810 at the fork's 240-minute snapshot to 0.01450 at 750 minutes. On 98 shared evaluation shards the paired difference was −0.00360, with a nominal 95% interval [−0.00636, −0.00083]. This is evidence of continued progress against the fixed responder; the original trajectory was not continued past 240 minutes, so the LR change itself is not isolated. The current plot and fuller interpretation are in [the 5090 run report](2026-10-06_30_claim_rtx5090_current_run.md). The local tunnel's port `18774` shows the live trajectory.

## Additional responder evaluation

The old VM first completes 90 paired depth-2 shards for each newly delivered O4 policy. Once that queue is clear, its GPU adds uncapped extra shards to the fork snapshots and the original run's 240-minute control in 10-shard rounds. Each policy uses the same shard IDs, so paired comparisons remain possible. When a new policy arrives, already running seat workers finish their current shards; the queue then prioritizes the new policy's first 90 shards. The dashboard continues plotting policies as soon as their initial 90 shards are complete and shows the extra shard count as it grows. A failed GPU seat retries once on a CPU worker. Completed shards survive evaluator restarts.
