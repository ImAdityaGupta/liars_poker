# 30 claims: full own expansion with recursive Q at opponent nodes

## Question

Does a learned action-value baseline at **sampled opponent nodes** improve the full-own-expansion neural CFR+ recipe? This isolates opponent-sampling noise: every legal traverser claim is expanded, and exactly one opponent reply is sampled from its current policy. It does not test capped own expansion or two-reply opponent branching.

## Reference and interpretation

The archived best 30-claim run is the contextual reference, not a simultaneous control. Its full-expansion policy reached depth-two discovered exploitability 0.01245 at 1,110 measured training minutes and exact exploitability 0.01720. It began with inverse regret-fit LR but had to be forked at 210 minutes to a constant `1e-4` after the original schedule fell to roughly `4–5e-5`. The capped `30/12/6` recursive-Q run reached a depth-two score of 0.01963 at 540 minutes. Differences between these historical curves and the new run cannot be attributed to Q alone: the LR schedule, root work, and hardware also matter. Compare at measured minutes, iterations, and cumulative roots; report actual wall time separately.

## Recipe

- Same 30-claim spec and full-own-expansion 5090 trainer: 2,048×2,048 regret networks, 1,024×1,024 strategy networks, 24 regret steps, six online strategy steps, aggregate-then-clip cumulative regret targets, O4 average refit every 30 training minutes, and the existing root ramp from 1,024 to 16,384 over 24 measured hours.
- Regret-fit LR: `max(1e-4, 1e-3 × min(1, 1000/(iteration+1)))`. It reaches the floor at approximately iteration 10,000. Do not use evaluation noise to change LR during this run. Q and strategy optimizers keep their existing separate settings.
- Collect action-value labels from completed traversals, at most 128 selected traverser edges per layer. Warm up for five measured training minutes with no Q correction, fit Q256 for 200 steps, then refresh every five measured training minutes. Reuse the existing held-out gate; if Q fails, revert to ordinary opponent sampling until a later fit passes. Q is frozen during a traversal iteration.
- At an opponent node, use the Q prediction in traverser-payoff units to form a policy-weighted baseline; sample one reply, then add its downstream return minus its baseline. Score legal `CALL` exactly. At own nodes, expand every claim and do **not** run unnecessary own-action Q inference.
- Stop at 1,200 measured training minutes unless a `PAUSE` file is created. Save O4 average and current policies every 30 measured training minutes and a rolling resumable checkpoint. Train and evaluator run on separate VMs.

## Evaluation and operations

Transfer each complete O4 average policy, checksum it, and evaluate with the existing depth-two weighted-hand, matched-seed evaluator. The evaluator gives the **newest snapshot its first 90 shards** before older work. When all available snapshots have 90 shards, it continues in ten-shard blocks, choosing the eligible snapshot with the fewest additional shards; a newly arrived snapshot takes priority after active shards finish. Keep all numeric shard results and the evaluation summary. These estimates are lower bounds on exact exploitability; their 95% intervals represent Monte Carlo scoring error, not responder weakness.

The dashboard should show training progress, policy scores with intervals against the archived full-expansion and capped-recursive-Q curves, Q validation error, and evaluator shard counts. Its data and plot refresh in place; the page must not reload and jump while being viewed. A short full-size smoke test must cover one traversal, Q activation, O4 snapshot, checkpoint reload, policy transfer, and at least one evaluator shard before the long run is left unattended.

## What results would mean

- Better than both historical curves at comparable work and time: promising recipe for 30 claims, but still not evidence that Q alone caused the gain.
- Lower measured regret-target variance without better policy: investigate fitting, Q inference overhead, and remaining root/deal noise.
- No variance reduction or worse policy: inspect Q error by seat and depth, replay turnover, and sign/backup logic before increasing Q capacity.
- A gain at 30 claims still leaves own-action sampling unsolved for 69 claims.

## Launch and initial checks (11 October)

The trainer is running on RTX 5090 instance `55447941` (about $0.504/hour including disk), under `/root/liars_poker/artifacts/cfr30_full_recursive_20261011`. The evaluator and dashboard are running on RTX 5080 instance `55452770` (about $0.259/hour including disk), under `/root/liars_poker/artifacts/cfr30_full_recursive_eval_20261011`. The transferred source archive had SHA-256 `D6BEEBDCB032A8B3551622EFEBAD95EF96D11CFA190D95D6E54315F88C141A3D`; the dashboard script was updated separately after this transfer. Instance `55451678`, a first 3090 evaluator rental that stayed unreachable in `loading`, was **stopped**, not destroyed; check its storage charge before leaving it indefinitely.

The launcher is `bash scripts/launch_cfr_plus_30_full_recursive.sh /root/liars_poker/artifacts/cfr30_full_recursive_20261011` in `tmux` session `cfr30_full_train`. A five-minute full-expansion prefix finished, then the `full_recursive` arm started. The initial Q fit passed its held-out gate: MSE 0.17615 versus 0.98915 for zero prediction. At 5.86 measured minutes, iteration 1,215 logged `q_ready=true`, own claim-edge fraction 1.0, and regret LR 0.000823. The first 30-minute average-policy evaluation is pending; none of these early checks establishes policy quality.

One full-size GPU traversal and checkpoint passed before launch. An isolated tiny O4 policy was saved, checksum-transferred through the same unprivileged VM-to-VM publisher, and scored on the evaluator GPU (35 hand-weighted games, one seat, 1.6 seconds). The actual queue then verified its transfer marker and completed a separate two-seat, one-shard smoke, writing its summary. A representative 58-sweep shard took 5.5 seconds for one seat on the 5080; 90 shards for both seats at four workers should fit well inside a 30-minute snapshot interval, subject to actual policy-dependent runtimes. Linux evaluator queue-priority tests passed. The dashboard's HTML, JSON, and plot endpoints returned successfully; its JavaScript replaces the plot and tables in place rather than reloading the page. The production evaluator queue is live and waits for the first 30-minute snapshot. After each policy has 90 shards, it adds unbounded ten-shard blocks to the least-scored eligible policy and switches to any newly arrived snapshot when active shards finish.

From the laptop, run `powershell -ExecutionPolicy Bypass -File .\scripts\tunnel_cfr_plus_30_full_recursive.ps1`, then open `http://127.0.0.1:18779/`. The trainer, publisher, evaluator, and dashboard have separate `tmux` sessions. Both VMs have `/root/onstart.sh` hooks that restart their missing sessions from saved state after an instance restart. To pause training, create `/root/liars_poker/artifacts/cfr30_full_recursive_20261011/full_recursive/PAUSE` on the trainer; the loop saves a resumable checkpoint after its current iteration. To pause evaluation, create `/root/liars_poker/artifacts/cfr30_full_recursive_eval_20261011/PAUSE_EVAL` on the evaluator; the queue finishes active seat jobs. Remove those files and invoke the corresponding `scripts/onstart_cfr_plus_30_full_recursive_*.sh` to resume.

## Results

The run completed **1,200 measured training minutes**, reaching iteration **90,903**. It generated about **1.52 billion roots** across both seats. The evaluator completed 236 shards for most snapshots (238 for 1200m), about 13,700 weighted sweeps per seat, giving depth-two 95% half-widths near 0.0018–0.0019.

| Training time | Iteration | Depth-two discovered score | 95% half-width |
|---:|---:|---:|---:|
| 30m | 6,237 | 0.02810 | 0.00173 |
| 120m | 21,308 | 0.02400 | 0.00182 |
| 300m | 41,776 | 0.01709 | 0.00185 |
| 600m | 63,833 | 0.01470 | 0.00187 |
| 900m | 79,217 | 0.01329 | 0.00183 |
| 930m | 80,526 | **0.01329** | 0.00188 |
| 1110m | 87,674 | 0.01428 | 0.00184 |
| 1200m | 90,903 | 0.01368 | 0.00186 |

The depth-two score improved substantially early, then largely flattened around 900m. The small 900–1200m fluctuations are well inside the evaluation uncertainty; they do not establish a late decline. The best point, 0.01329 at 930m, is slightly worse than the archived run's 0.01245 at 1110m, and their intervals overlap. The archived run also reached **0.01720 exact exploitability**; this run has no exact-BR evaluation, so do not compare its depth-two score directly with that exact value.

**Interpretation:** this is a successful long run, but it does not show that recursive Q improves the strongest full-expansion recipe. There was no same-recipe, same-hardware no-Q control, and the archived reference differs in training history and learning-rate intervention. Q's held-out prediction MSE remained far below the zero-prediction baseline, but that alone does not demonstrate a policy-quality benefit. Treat the run as evidence that the recipe trains stably and reaches about 0.0133 against this depth-two responder—not as a causal Q ablation or an exact exploitability result.

The transferred source data are preserved in `artifacts/vm_20261012_final_backup/srv/cfr30_full_recursive_inbox/full_recursive/` (training log, snapshots, Q-fit log and policies) and `artifacts/vm_20261012_final_backup/root/liars_poker/artifacts/cfr30_full_recursive_eval_20261011/precise_evaluations/summary.json` (evaluation results). `paired.json` is empty, so the snapshot comparisons above are not paired-difference estimates.
