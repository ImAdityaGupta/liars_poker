# 30-claim opponent branching with recursive Q

**Status: paused after evaluation through 570 measured minutes.** The treatment fork started from the control's completed 240-minute checkpoint on RTX 5090 instance `54992134`. Its run directory is `/root/liars_poker/artifacts/cfr30_risk_opponent_two_20261011`. The Q256 control ran on instance `55301425`; the separate Q512 trainer was paused at 348.6 measured minutes and iteration 35,138.

## Question

Does following two opponent replies reduce enough sampling noise to improve the average policy, once we account for the extra descendant traversals? The control is the ongoing 30-claim risk-guided Q256 run, which samples one opponent action. The treatment keeps the same risk-guided own-claim expansion and recursive Q baseline, but evaluates two opponent-action branches sampled without replacement.

This is motivated by the scaling problem: own-action expansion is already capped, while one sampled opponent reply can still inject noise into every earlier value. The 18-claim top-one-plus-tail pilot warns that branching can multiply downstream rows and lower effective sample size; it did not show a fixed-time exploitability gain. This 30-claim run tests the idea with the recursive Q control variate active, not as a free speed optimization.

## Opponent-node estimator

For the opponent's current policy `sigma`, assign fixed-size inclusion probabilities proportional to policy mass, capped at one:

```text
pi(a) = min(1, lambda * sigma(a))
sum_a pi(a) = min(2, number of positive-probability legal actions)
```

Use randomized systematic fixed-size sampling to select exactly two distinct positive-probability actions when at least two exist. This is not two independent draws: the marginal inclusion probability `pi(a)` is known for every action. `CALL` remains a terminal action; if selected its outcome is evaluated exactly for the sampled deal.

With the recursive Q baseline `B(a)` expressed in traverser-payoff units, back up:

```text
sum_a sigma(a) B(a)
  + sum_{a in S} sigma(a) / pi(a) * (V(a) - B(a))
```

`S` is the sampled set. `CALL` uses its exact terminal payoff as its baseline, so its correction is zero; if not selected, its expected contribution is already in the baseline sum. The Q model is frozen for the traversal, and the estimator remains unbiased even when Q is inaccurate. The existing one-reply control instead draws one action from `sigma` and applies its current recursive-Q correction.

## Controlled comparison

Fork the treatment from a completed rolling checkpoint of the live risk-guided Q256 run. This shares the entire training history up to the fork; then only opponent branching changes. Keep fixed:

- Q256 and risk256 weights, optimizers, replay buffers, and their fit schedules;
- risk-guided traverser selection, caps `30/12/6`, top-two guarantee, root ramp, and seed state;
- regret/strategy networks, optimizer schedules, regret loss, and O4 average fitting;
- 30-minute average-policy snapshots and the same depth-2 evaluator/shard IDs.

At the 240-minute fork checkpoint, one two-reply GPU traversal batch generated 2,053,352 regret rows, exceeding the fixed 2,000,000-row per-player buffer. The treatment therefore uses a uniform priority reservoir of size 2,000,000 over the rows generated in each iteration. The control keeps its existing complete-row buffer. This introduces an additional difference after overflow: the treatment fits a uniform subset of its rows. Log both generated and retained row counts so we can judge how often this matters. The source checkpoint is the completed 240-minute risk-guided snapshot; the treatment starts from that training history, rather than from scratch.

The full-size 30-claim smoke completed one iteration from that checkpoint in 13.90 seconds. It generated 4,388,569 and 6,889,056 regret rows for players 1 and 2, retaining 2,000,000 per player. Opponent edges expanded were 36.1M out of 93.8M possible; the regret-weight effective sample fraction was 0.0228. Peak reserved GPU memory was 25.62 GiB on a 32-GiB RTX 5090. This is computationally expensive and leaves limited room for larger batches. The run is a quality-per-time test, not a throughput improvement.

Compare the fork with the continuing one-reply run at equal measured training minutes and equal iteration, using paired shard differences. Report wall time separately because trainers run on different VMs. Also log iteration time, GPU memory peak, opponent continuations, traverser regret rows, and regret-weight ESS. The extra branches may increase descendant rows sharply, so a lower per-node variance is not enough: the treatment must improve average-policy evaluation per training hour.

## Readiness and limits

Nine targeted tests pass locally and on the RTX 5090. The copied source checkpoint passed a SHA-256 comparison, and the full-size 30-claim smoke completed. The first live treatment iteration also completed: 14.60 seconds, 27.75 GiB peak reserved, 4.86M and 7.83M generated regret rows, and 2M retained per player. The run saves a rolling resumable checkpoint and O4 average-policy snapshots every 30 measured training minutes. The evaluator on instance `54992125` gives new treatment snapshots first priority for 90 depth-2 shards; dashboard port 8779 exposes `?view=opponent` and adds paired results at every shared snapshot. The extra branches leave about 4 GiB of VRAM headroom in this initial live iteration, so memory and disk telemetry need continued attention as the root schedule grows.

Peak reserved memory rose to 29.57 GiB by treatment minute 242.6 with traversal batch 1,024. The trainer paused cleanly at minute 243.66. A full-size one-iteration smoke at batch 768 completed in 16.62 seconds with 23.84 GiB peak reserved and 6.82M/9.77M generated regret rows. Training then resumed from the pause checkpoint with batch 768. This changes how roots are grouped on the GPU, while retaining the same root schedule, two-reply sampler, Q correction, and 2M-row regret reservoir. The launcher applies batch 768 on every resume.

To pause, create `PAUSE` in the treatment run directory. The trainer finishes its current iteration and writes `latest_checkpoint.pt`. To resume after the training tmux session has ended, remove `PAUSE` and run `bash scripts/start_cfr_plus_30_opponent_branching.sh` from `/root/liars_poker`. The launcher uses the rolling checkpoint; the transferred fork source has been removed after the first rolling checkpoint was saved.

This experiment expands only opponent replies. It does not alter opponent policy probabilities, change the playing policy, or expose the opponent's private hand to the regret or average-policy network. The Q and risk models may use the sampled deal inside traversal as control variate and proposal information, as they do in the control.

## Result

The two-reply arm's 90-shard depth-two scores were **0.02430 at 270 minutes**, **0.02343 at 300**, **0.02403 at 330**, and **0.02365 at 540**. The matched one-reply risk-guided control scored **0.02286, 0.02186, 0.02218, and 0.02070**. Paired treatment-minus-control intervals at 270, 300, and 330 minutes include zero, but the treatment did not show a consistent advantage. Its much larger traversal and overflowing regret-row buffer make this two-reply version unattractive per GPU-hour. The overflow reservoir is an additional difference, so the result does not cleanly isolate opponent branching itself.
