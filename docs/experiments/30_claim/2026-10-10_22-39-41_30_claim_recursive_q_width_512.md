# 30 claims: recursive Q width 512

## Question

Does a wider action-value baseline improve the **average policy**, not merely its prediction error, when recursive Q correction is used at opponent nodes?

The [256-wide recursive-Q run](2026-10-10_00-40-00_30_claim_recursive_q_baseline.md) reached 0.01963 depth-two discovered exploitability at 540 measured training minutes. Its Q is a two-hidden-layer, width-256 MLP. Increasing width may reduce baseline error and variance, but it also raises traversal inference cost. A better Q fit alone does not guarantee a better policy.

## Matched comparison

`recursive512` forks from the **same 5-minute, 837-iteration checkpoint** as `recursive`. Its Q has two 512-unit hidden layers instead of two 256-unit layers. Everything else is held fixed: 30/12/6 own-action caps, recursive opponent correction, 200 Q Adam steps every five measured training minutes, 200,000-row Q training replay, regret learning-rate schedule, O4 average fitting every 30 minutes, seed, and 540-minute stopping point. The five-minute Q initialization is retrained from the common prefix with the wider model. Training clocks exclude Q fitting and O4 work, so compare both equal-training-time and equal-iteration plots; wall-clock throughput is a separate outcome.

The evaluator scores each 30-minute O4 snapshot with the same 90-shard depth-two protocol used for `recursive`. Matched shard IDs permit paired differences; negative `recursive512 - recursive` favors width 512. These are lower bounds against a limited responder, **not exact exploitability**. Look at the late snapshots and the trajectory, not a single noisy point. The Q held-out MSE and iteration timing are diagnostics, not substitutes for the policy evaluation.

## Execution

Trainer: `/root/liars_poker/artifacts/cfr30_recursive_q_20261010/recursive512` on the RTX 5090 VM. `cfr30_recursive_q512` trains and `cfr30_recursive_pub_512` publishes snapshots in independent tmux sessions. The existing evaluator queue on the second VM picks up the new `recursive512` arm automatically. Rolling checkpoint/resume and policy publication use the same mechanism as the 256-wide run.

Dashboard: `http://127.0.0.1:18779/?view=width` after running `powershell -ExecutionPolicy Bypass -File .\scripts\tunnel_cfr_plus_30_action_value_fork.ps1` locally. The older own-only comparison remains at `?view=recursive`.

## Results

The arm was paused at 348.6 measured minutes and 35,138 iterations. Its 330-minute O4 policy scored **0.02191** against the 90-shard depth-two evaluator, versus **0.02246** for width 256. The paired difference (width 512 minus width 256) was about **−0.00055**; at 240 minutes it was **+0.00007**, and at 300 minutes **−0.00050**. These small, nonpersistent differences do not demonstrate a policy gain from doubling Q width. The narrower 256-wide arm later reached **0.01963 at 540 minutes**, but there is no matched width-512 result that late. This is not evidence that Q capacity is irrelevant in larger games; it says the extra width has not earned its traversal cost here.
