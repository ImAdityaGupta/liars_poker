# 30 claims: which own claim should a sparse traversal expand?

**Status:** both arms and their paired depth-two evaluations completed. This is a short selection test, not a 69-claim training run.

## Question

At 30 claims, previous `30/12/6` caps still expanded roughly two-thirds of available own-claim edges. Residual-risk guidance did not clearly improve the policy in that regime. Does guidance help when the budget is genuinely sparse? The [69-claim decision-budget proposal](../69_claim/2026-10-13_02-22-41_69_claim_own_expansion_by_decision.md) estimates that full/4/2 costs 677/257 own-claim edges per root under uniform play at 69 claims, against 231,225/27,085 for full expansion. On 30 claims, it costs 180/64, against 1,492/261. These are model projections, not measured trained-policy costs.

## Method

Train a common five-measured-minute, full-own-expansion prefix, then fork two arms from its *same checkpoint*. Run each arm for another 60 measured training minutes, sequentially on one GPU. Each arm expands every claim at the first traverser decision; at the second decision it expands four, and at later decisions two. At sampled decisions the highest-regret claim is always included, leaving three or one optional slots. `CALL` is evaluated as in the existing trainer; opponent nodes still sample one reply with recursive Q correction.

| Arm | Optional claim selection |
| --- | --- |
| `sparse_uniform` | Uniform, fixed-size sample from remaining legal claims. |
| `sparse_guided` | Fixed-size sample with a 50% uniform inclusion-probability floor. The other half is allocated using predicted Q-residual standard deviation, downweighted for claims far below the best Q or exact call value. It **does not** reduce the budget when claims look dominated. |

Both arms train Q256 on selected-edge returns and the same 256-wide squared-Q-residual network on selected-edge squared errors. The uniform arm fits but never consults the risk network during selection. Until Q/risk passes its existing validation gate, the guided arm falls back to uniform selection. The fixed-size sampler records exact positive marginal inclusion probabilities and uses inverse-inclusion correction; neither Q's ranking nor the risk model removes a legal claim. The risk model's labels come only from selected edges, so held-out risk MSE alone is not evidence that it ranks rarely selected claims correctly.

The rest of the 30-claim neural recipe stays fixed: 2048×2048 regret MLP, 1024×1024 online strategy MLP, cumulative aggregate-then-clip targets, 24 regret and six strategy fit steps, 2M regret and 8M strategy records per player, regret fit LR `max(1e-4, 1e-3 min(1, 1000/(iteration+1)))`, and O4 refit (5,000 steps, batch 16,384) at each 15-minute snapshot. Nominal roots **ramp by iteration**, not time: 1,024 to 16,384 over 20,000 iterations; player counts are approximately `0.6K` and `2.4K`, rounded to multiples of 64. The five-minute prefix uses that same ramp. Q fits every five measured minutes; risk fits every minute while Q is ready. Fit and evaluation time is excluded from measured trainer minutes, so also report actual wall time.

## Measurements and interpretation

Save O4 average and current policies at 15, 30, 45 and 60 measured minutes, plus rolling resumable checkpoints and per-iteration training/Q/risk logs. After training, evaluate the average policies with 20 matched depth-two, weighted-own-hand shards per snapshot on the same GPU. These are *discovered* exploitability lower bounds, not exact exploitability. Pair the two arms' identical shard IDs; a single noisy point does not establish a gain.

Compare depth-two scores with paired uncertainty at matched cumulative roots, expanded own-claim edges, and measured/wall minutes. Check the actual expanded fraction and regret-weight maximum/ESS. A guided win at equal roots but not equal wall time would indicate that risk inference costs too much; a win at both would warrant a longer run and then full/4/1. If both sparse arms are poor relative to the historical full-expansion curve, the selection rule alone is insufficient: inspect Q error and correction-weight tails before lowering the budget further. The historical full-expansion curve is context only, not a matched causal control.

## Run

On a GPU VM with the project environment and sufficient disk for three rolling checkpoints and O4 snapshots:

```bash
cd /root/liars_poker
tmux new -s cfr30_sparse
bash scripts/launch_cfr_plus_30_sparse_selector.sh /root/liars_poker/artifacts/cfr30_sparse_selector_20261013
```

Detach with `Ctrl-b`, `d`. The launcher resumes each arm from its rolling checkpoint after a process restart. Inspect `prefix/train.log`, `sparse_uniform/train.log`, `sparse_guided/train.log`, `evaluate.log` and `precise_evaluations/summary.json` under that run directory. Pause the active arm by creating its `PAUSE` file; remove it before resuming. The launcher evaluates only after both training arms finish, so the training GPU is not contested. Override the environment's Python with `PYTHON=/path/to/python` if needed.

The read-only dashboard runs separately via `bash scripts/start_cfr_plus_30_sparse_dashboard.sh` on the VM. On the laptop, run `powershell -ExecutionPolicy Bypass -File .\scripts\tunnel_cfr_plus_30_sparse.ps1`, then open `http://127.0.0.1:18780/`. The page updates its data and plots in place. The tunnel script's default SSH host/port are those of instance `55637530` on 13 October; pass `-SshHost` and `-SshPort` if Vast changes its direct endpoint.

## Results

Both arms completed on RTX 5090 instance `55637530`. The five-minute shared
prefix ended at about iteration 594; each fork then trained for 60 more measured
minutes. All eight O4 snapshots completed 20 matched depth-two shards each
(1,160 weighted-hand sweeps, or 40,600 games per seat per policy). Lower scores
are better, but these are discovered lower bounds, not exact exploitability.

![Sparse selection: depth-two scores versus time and roots, plus paired differences](../../figures/experiment_cfr30_sparse_selector_recovered.png)

| Total training minute | Uniform score | Guided score | Guided minus uniform, paired 95% interval |
| ---: | ---: | ---: | ---: |
| 15 | 0.06628 | 0.04984 | -0.01644 [-0.02221, -0.01067] |
| 30 | 0.05619 | 0.04267 | -0.01352 [-0.02035, -0.00669] |
| 45 | 0.05891 | 0.04570 | -0.01321 [-0.01994, -0.00647] |
| 60 | 0.06682 | 0.04941 | -0.01742 [-0.02463, -0.01020] |

Guidance wins at every saved point, and each *paired* interval excludes zero.
At 60 minutes it also used less work: 6,311 versus 6,738 iterations at the
snapshot, 65.3 versus 73.0 million cumulative roots, and 3.41 versus 3.75
billion sampled own-claim edges. Its median recent iteration was slower
(about 0.84 versus 0.73 seconds near 60 minutes), but its policy was better
at equal measured training time and despite fewer roots. The work-axis panel
shows the same directional result; these four points do not establish a
continuous equal-work learning curve. The common five-minute prefix contributes
to both root totals.

The lower score is mostly a first-seat change at 60 minutes: guided responder
win rates were 0.5303/0.5191, versus uniform 0.5471/0.5198. The risk network
did learn its held-out selected-edge labels better than a constant predictor
(last validation MSE 0.0633 versus 0.0928 for guided), but that alone would not
establish correct ranking on rarely selected claims. The paired policy result
is the useful evidence.

Both arms had their lowest measured score at 30 minutes. The 30-to-60-minute
change is not just a comparison of overlapping wide *individual* intervals:
the same 20 shard IDs and random inputs were reused across snapshots, so we
can pair the 1,160 sweep-level score differences within each arm.

| Arm | 60m minus 30m depth-two score, paired 95% interval |
| --- | ---: |
| Uniform | +0.01063 [+0.00443, +0.01684] |
| Guided | +0.00674 [+0.00104, +0.01244] |

Those nominal intervals both exclude zero. The rise in this *depth-two
discovered score* therefore looks more substantial than Monte Carlo noise
alone, although these post-hoc comparisons were not prespecified and are
correlated across snapshots. It is not yet proof that exact exploitability
rose: the approximate responder and each freshly refitted O4 average may
introduce other variation. Regret and strategy training losses generally
fell between 30 and 60 minutes, while the Q held-out error also tended to
fall. Those diagnostics do not explain the policy deterioration. In
particular, the uniform arm never uses the risk network to select actions,
yet it also worsens from 30 to 60 minutes. The guided arm is consistently
*better* than uniform at the same sparse budget. This does not support
blaming risk guidance alone. The shared full/4/2 expansion budget, noisy
inverse-inclusion corrections, Q baseline errors, or O4 refitting are
possible contributors; this experiment does not isolate them. The earlier,
much denser [risk-guided 30/12/6 run](2026-10-10_23-55-16_30_claim_risk_guided_expansion.md)
continued improving through 600 minutes, so its result does not imply that
aggressive full/4/2 sparsity will work. This is not yet proof that exact
exploitability rose: depth-two BR and each freshly refitted O4 average add
uncertainty. The historical full-expansion curve is not a matched control
for this fork, and this experiment cannot establish how guidance behaves at
69 claims.

Recovered snapshots, logs, and evaluations are in
`artifacts/cfr30_sparse_selector_20261013/`. The large resumable checkpoints
remain only on the stopped VM; they were not copied to the laptop.
