# 30-claim first-decision-full action-value fork

**Status:** Both forks completed their 120-minute comparison. This is a short screen, not a claim of final policy quality.

## Question

Does a refreshed action-value baseline make partial own-claim expansion worthwhile at 30 claims? The [operational pilot](2026-10-09_17-09-58_30_claim_adaptive_expansion_and_value_baseline.md) found that a `12/6/4` cap saved time but concentrated sampling weights heavily. We now protect the opening decision and test whether Q reduces the noise of subsequent sampled claims.

## Fixed recipe

Use the `r5_s4_h3_hp2ptq_ss` game and the 30-claim neural CFR+ recipe in `scripts/run_cfr_plus_30_5090.py`: 2048² regret net, 1024² strategy net, 24 regret-fit steps, six online strategy steps, O4 refit, same buffers and root ramp. For **each player's first traverser decision**, expand every legal raising claim. On that player's second and later decisions cap raises at 12 and 6, respectively. If fewer claims are legal, expand them all. At capped nodes include the top two predicted-regret claims and draw the rest uniformly from every other legal claim; correct by each sampled claim's inclusion probability. `CALL` is always evaluated when legal, outside the claim budget. Keep one sampled opponent action; leave opponent-hand call averaging off.

Use one regret-fit LR rule in every arm, without optimizer reset: `max(1e-4, 1e-3 * min(1, 1000 / (iteration + 1)))`. This is a **provisional 30-claim default**, not a proven universal schedule. The original 30-claim inverse schedule reached roughly `4–5e-5` by the 210-minute fork; holding `1e-4` coincided with renewed progress, while the later paired `5e-5` continuation showed no clear gain. Do not change LR together with the action-baseline treatment. Keep strategy and O4 optimizers as before.

## Arms and timing

There is **no new full-expansion arm**. Archived full-expansion snapshots provide context, but their different hardware prevents a controlled per-hour comparison.

| Stage | Own-claim expansion | Baseline | Training target |
| --- | --- | --- | ---: |
| Shared prefix | Full first decision, then 12/6 | Zero; collect Q labels but do not use Q | 30 measured minutes |
| C0 fork | Same | Zero | 60 measured minutes, optionally 120 |
| CQ fork | Same | Refreshed learned Q; fall back to zero if validation fails | 60 measured minutes, optionally 120 |

Both forks must restore the *same* 30-minute trainer checkpoint, reservoirs and RNG state. CQ's Q fit starts from labels collected during the shared prefix. Train Q only from completed earlier traversals, freeze it within an iteration, and refresh it between iterations. Its inputs are both dealt hands' rank counts plus public history; it outputs continuation values for actions, **not** regret or policy probabilities. The model is used only in the corrected traversal estimator, never by the playing policy. Save the Q model, optimizer and bounded label reservoir alongside each resumable CQ checkpoint. Log Q fit time, held-out squared error against a zero predictor, corrected-regret weight/variance diagnostics, and model inference cost. If Q cannot beat zero on held-out labels, do not claim CQ has tested a useful learned baseline.

Save O4 average policies and resumable checkpoints at 30-minute training-time boundaries. Evaluate the shared 30-minute policy and both 60-minute forks with the same depth-2 shard IDs, reporting paired differences and confidence intervals. Continue the useful forks to 90 and 120 minutes if the 60-minute screen is not clearly unfavorable. Evaluate every 30 minutes and preserve all snapshots. Depth-2 values are lower bounds and can mis-rank close policies; use exact BR only for a promising final result.

## Interpretation

- C0 versus CQ isolates the practical benefit of learning Q from an identical 30-minute training state; GPU training and Q-fit overhead both matter.
- Similar scores but lower CQ iteration throughput mean Q is not buying enough variance reduction.
- A useful baseline may reduce variance before the nonlinear CFR+ clipping and neural fitting; it does not guarantee a less exploitable average policy.
- Neither C0 nor CQ versus archived full expansion is an equal-hardware causal comparison. Plot historical policies separately by training time, roots, expanded edges and iterations, with this limitation explicit.

## Execution and checks

The runner is `scripts/run_cfr_plus_30_action_value_fork.py`; `scripts/launch_cfr_plus_30_action_value_fork.sh` runs the shared prefix, C0, then CQ in a restartable `tmux` session. Each arm keeps an atomic rolling checkpoint, JSONL training log, and O4 snapshots. Q replay stores at most 200,000 training and 20,000 validation labels; at most 128 sampled edges per traverser layer are copied to CPU for Q fitting. Q refreshes every five measured training minutes, using 200 steps; a held-out MSE below 95% of the zero predictor's MSE is required before activating it. This threshold tests prediction quality on sampled labels, not variance reduction or exploitability.

GPU smoke tests completed the prefix, both forks, CQ refresh, O4 policy save, checkpoint reload, and resumed CQ training. The full run started on RTX 5090 instance `54992134` in `tmux` session `cfr30_av_train`, under `/root/liars_poker/artifacts/cfr30_action_value_20261009`. Its first 114 iterations reached 0.76 measured training minutes; edge fraction was about 0.67 at iteration 100. Automatic policy delivery uses separate `cfr30_av_pub_prefix`, `cfr30_av_pub_c0`, and `cfr30_av_pub_cq` sessions. A separate RTX 4060 Ti instance `54992125` runs `cfr30_av_eval`, watching `/srv/cfr30_action_value_inbox` and writing 90-shard depth-2 results under `/root/liars_poker/artifacts/cfr30_action_value_eval_20261009`. Status-file transfer was verified; a smoke O4 policy was transferred into a separate test inbox and scored successfully by a one-sweep, one-seat CUDA depth-2 evaluation (35 games in 2.9 seconds). Real 30- and 60-minute policy transfers and their 90-shard evaluations subsequently completed.

To inspect progress on the trainer, read `prefix/train.log`, then `c0/train.log` and `cq/train.log` in the run directory, and inspect each arm's `summary.json` and `snapshots.jsonl`. On the evaluator, inspect `precise_evaluations/summary.json` and the `cfr30_av_eval` tmux pane. A lost tmux session does not delete a checkpoint; rerun the launcher with the same run root to resume. No claim about C0 versus CQ should be made until paired evaluation results exist.

The read-only dashboard runs on the evaluator VM in `tmux` session `cfr30_av_dashboard` at remote port `8779`. From PowerShell on the laptop, run `powershell -ExecutionPolicy Bypass -File .\scripts\tunnel_cfr_plus_30_action_value_fork.ps1`, keep that window open, then visit `http://127.0.0.1:18779/`. It shows training progress, O4 depth-2 estimates with 95% Monte Carlo intervals, Q validation MSE, paired CQ−C0 differences, and the prior best 5090 recipe on equal-iteration and equal-training-time axes. The archived reference is the original trajectory through its 210-minute fork point, then the LR `1e-4` continuation; its iteration and depth-2 records come from `docs/data/cfr_plus_30_claim_first_run_20261003/`. The graphs focus on the range reached by the current run. Reference scores share the depth-2 evaluator definition but are **not** paired against this run, and the recipe differs in more than action expansion. If the evaluator VM's Vast SSH proxy changes after a restart, pass the new `-SshHost` and `-SshPort` to the tunnel script. If the VM-side dashboard session disappears, run `bash /root/liars_poker/scripts/start_cfr_plus_30_action_value_dashboard.sh` on the evaluator VM. The dashboard itself does not control either job.

## First result: 60 minutes

All three O4 snapshots completed 90 paired depth-2 shards (5,220 weighted hand sweeps, 182,700 games per seat per policy). Lower discovered exploitability is better, but these are scores against a depth-2 responder, **not exact exploitability**.

| Policy | Measured training | CFR+ iterations | Depth-2 discovered exploitability | Separate 95% half-width |
| --- | ---: | ---: | ---: | ---: |
| Shared prefix | 30 min | 5,270 | 0.043053 | 0.002963 |
| C0, zero baseline | 60 min | 10,119 | 0.037086 | 0.003012 |
| CQ, learned baseline | 60 min | 9,918 | 0.036301 | 0.002993 |

The **paired** CQ minus C0 difference, computed from matching shard seeds by `scripts/summarize_cfr_plus_30_action_value_fork.py`, is **−0.000785** with 95% interval **[−0.003173, +0.001603]**. This does not establish a policy benefit from Q. CQ completed about 2% fewer iterations in the same measured training time. Q passed its sampled-label validation gate throughout the last part of training: at 55 minutes, MSE was 0.137 versus 0.989 for the zero predictor, but good label prediction alone does not imply lower regret variance or exploitability. Because the policy difference is unresolved rather than clearly unfavorable, both forks are being extended to 90 and 120 minutes under the original protocol.

The historical full-expansion 5090 run was already around **0.024–0.028** depth-2 discovered exploitability near 8,300–11,600 iterations, versus **0.036–0.037** for these forks near 10,000 iterations. The historical 120-minute policy scored **0.02060** at 14,542 iterations; the current C0 90-minute policy scored around **0.031** at a similar iteration count. Thus the new capped recipe has not caught up on an equal-iteration basis. This is contextual evidence, not a paired causal estimate of the cost of capping: the old and new runs also differ in root scheduling and learning-rate choices.

At 120 minutes, C0 scored **0.02957** and CQ **0.03109** against the same depth-two evaluator. The learned own-action Q did not deliver a stable quality gain over zero at this horizon. The later [recursive-Q fork](2026-10-10_00-40-00_30_claim_recursive_q_baseline.md) is a separate matched experiment; its opponent-node correction is not part of CQ.

### Measured iteration cost

Mean seconds per iteration over iterations 4,500–5,200, from both runs' `training.jsonl` files:

| Recipe | Traversal | Regret fit | Strategy fit | Total | Roots/iteration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical full expansion | 0.336 | 0.103 | 0.023 | 0.461 | 4,099 |
| New capped prefix, collecting Q labels | 0.225 | 0.117 | 0.031 | 0.373 | 3,944 |

The cap expands about 66.6% of otherwise available own-claim edges. Traversal time fell **33%** (about 30% per root), so the intended traversal saving is real. Traversal was 73% of the old iteration; fixed fitting work and its somewhat slower observed timing in the new run reduce the total iteration saving to **19%**, or about 24% higher iteration throughput in this window. At the 30-minute snapshot the new run completed 5,270 versus 4,567 iterations, a 15% gain. These timings come from different rentals/code revisions and do not isolate why fitting is slower. The policy-quality loss is therefore not explained by a failure to save traversal time; rather, this amount of saved compute has not compensated for noisier and less numerous regret records. At iteration 5,000, the logged regret-row counts were about 54,000 capped versus 75,000 full. The sampled-claim estimator and nonlinear clipping remain plausible causes, not proven ones.
