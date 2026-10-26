# Fully trainable hybrid CFR+: both openings and suffixes

## Question and authorization

The user selected this experiment instead of continuing the suffix recipe screen
or launching a V-series meta loop. Can jointly adapting early tabular play and
later neural play improve on M10/R06 with B suffixes? In particular, can useful
longer sequences emerge when early decisions are no longer optimized assuming
that B will always play the suffix?

This is a hypothesis, not an established explanation for M10's early raises.
Fresh depth-one response scores remain a proxy for exploitability, not an exact
Nash exploitability calculation.

## Policy and updates

| Seat | First decision | Second decision | Later decisions |
|---|---|---|---|
| P1 | Trainable table, seeded from M10 | Trainable table, seeded from M10 | Trainable neural regrets and average policy, seeded behavior B |
| P2 | Trainable table, seeded from R06 | Trainable table, seeded from R06 | Trainable neural regrets and average policy, seeded behavior B |

The M10 source is `solve_m10/snapshot_06000`; R06 is
`solve_r06/snapshot_02000`. No public depth is frozen. Both seats learn from
sampled full-game traversals to terminal outcomes. There is no fixed B leaf
table, root gadget, LP, or Brown value adjustment in this experiment.

The tabular prior has strength one in counterfactual units: initial cumulative
regrets are seed action probabilities times chance/opponent reach. P1's second
decision prior excludes its own opening reach; P2's second decision prior
excludes its own first decision reach. These are initialization priors only.
Subsequent traversals use the changing policies, so the reaching distributions
change naturally. Average counts start at zero; unobserved average rows retain
the seed policy until sampled.

The traverser's first decision expands all raises; later decisions sample up to
eight raises, with the existing sampling correction. CALL is evaluated exactly.
At opponent decisions, sample one action from the current strategy. Aggregate
tabular regret increments across all batches, divide by the number of own
traversal roots, then clip once. Average strategy visits are collected on the
opponent's traversals, with sampling-path corrections, linear iteration weights,
and normalization by that iteration's opponent traversal-root count. Neural
suffix average records use the same root normalization.

## Recipe

- D8M-style baseline: 120 regret fit steps per update, minibatch 4,096, fixed
  regret learning rate 0.0003; 30 online average fit steps; 8M replay capacity
  per seat and buffer type. Empty replay initially.
- Target sampled claim edges per update: 1M through update 10, 2M through 25,
  4M through 50, then 8M. Root counts adapt to observed per-seat traversal cost
  and buffer limits. The target is approximate, especially during startup.
- Auxiliary Q is a variance-reduction baseline, refitted after 100M new sampled
  edges (and at update 10). It does not replace terminal continuation outcomes.
- Publish at updates 25, 125, 250, 500, then every 500. Each publication uses
  O4 neural average refitting: 5,000 steps per seat, batch 16,384; early tables
  use their accumulated average directly.
- Evaluate 65,536 paired deals per cell, both seats against B, J, the original
  M10/R06+B opponent, and each candidate's own fresh D1 responder. Show numeric
  win rates, sampling confidence intervals, and paired baseline differences.
- Continue until explicitly paused, a resource/error stop, or an optional
  configured limit. The production launcher sets no fixed run duration.

## Implementation and checks

`liars_poker/training/hybrid_both.py` adds the P1 tables and coordinates both
seats through the existing GPU traversal hooks. The existing P2 implementation
is reused. Published P1 tables are compressed losslessly; P2 retains its existing
compressed format. Policy loading and fresh-responder evaluation read the
candidate's tables in both seats, while fixed baseline opponents still use the
original M10/R06 tables.

`scripts/check_cfr69_hybrid_both.py` checks seed equivalence, legal actions,
counterfactual prior weights, aggregate-before-clip updates, root-normalized
averaging, neural/table routing, saved-policy round trips, responder cache
eviction and range reconstruction, and actual training on the GPU. It also
sweeps traversal batch sizes upward on a trained state. An end-to-end runner
smoke checks publication, evaluation, checkpoint saving and resumption.

Initial checks caught a missing composite root-count interface and a missing
inference microbatch limit in the standalone test; both were corrected. A
second test showed that freeing both openings can make early exploration much
larger: a 2,048-root traversal batch exhausted memory on update 2. Startup
batch size must therefore be measured independently of the frozen-prefix run.

## Run and monitoring

- VM run directory: `/root/liars_poker/artifacts/cfr69_hybrid_both_20261026`.
- Launcher: `scripts/start_cfr69_hybrid_both.sh`.
- Dashboard: [localhost:18800](http://localhost:18800).
- Log files: `training.jsonl`, `evaluations.jsonl`, `average_fit.jsonl`,
  `q_fit.jsonl`, `status.json`, `train.log`.
- Policies: `snapshots/<iteration>i/`; resumable state:
  `latest_checkpoint.pt.zst` plus controller state.

The dashboard includes both seats' fresh-D1 curves, fixed-opponent scores with
confidence intervals, iteration and traversal throughput, replay information,
and coverage of all four early tables. Earlier V and recipe-screen jobs remain
stopped.

## Storage

With explicit user approval, the four V-screen `checkpoint.pt` files (lambda 0,
0.5, 1 and smoke; about 3 GiB together) were removed. Their playable policies,
values, scores and logs remain. No other historical artifacts were deleted.

New rolling checkpoints are first compressed in VM RAM, then checked against
actual available disk space and atomically published. This avoids requiring
8 GiB of free disk irrespective of checkpoint size. On insufficient disk, the
complete RAM copy and previous disk checkpoint are preserved and training stops
with a recovery record. RAM is not durable across VM shutdown.

Further cleanup explicitly approved and completed on 26 October: old four-claim
timing `values.npy` arrays; two solver benchmark policies and the synthetic
R-check B-equivalent table; the old P2 hybrid smoke checkpoint/policies and
correctness-test export; and the old guarded-v2 responder-choice cache.
Experiment logs, scores and configuration metadata were retained. The cache's
JSON files were cached decision payloads and were removed as approved. File
inventories are saved under `artifacts/cleanup_approved_test_payloads_20261026.json`
and `artifacts/cleanup_approved_responder_cache_20261026.txt`. The active hybrid
training was not paused or modified by this cleanup.

## Results

Prelaunch correctness checks passed, including three real training updates,
all four tables receiving updates and average visits, saved-policy equivalence,
and responder range reconstruction. The end-to-end runner published/evaluated
update 2, checkpointed, restarted, and completed update 3 with the retained
tables, replay and counters. The smoke checkpoint was 795 MiB. Its tiny
four-step O4 refit is a functional test, not a policy-quality result.

On the three-update tested state, the GPU sweep measured:

| Traversal batch | P1 million sampled edges/s | P2 million sampled edges/s |
|---|---:|---:|
| 128 | 3.08 | 3.04 |
| 512 | 6.76 | 5.07 |
| 1,024 | 7.54 | 6.40 |
| 2,048 | 7.93 | 6.97 |
| 4,096 | 7.77 | 7.12 |
| 8,192 | Out of memory | 7.17; 25.95 GiB peak |

Selected adaptive ceilings: 2,048 P1 / 4,096 P2. Start at 128 each to survive
the large initial change in tree shape, then let the existing measured-memory
and throughput controller increase batches. These are traversal throughput
measurements, excluding regression, publication and evaluation. Actual total
update time will depend on changing play.

Evidence is retained locally as `artifacts/cfr69_hybrid_both_checks.json` and
`artifacts/cfr69_hybrid_both_throughput.json`, with runner logs on the VM at
`artifacts/cfr69_hybrid_both_runner_smoke.log`. The dashboard's live HTML and
JSON passed its DOM, score rendering and CI-chart check. The launcher uses
exact tmux session matching so its dashboard cannot be mistaken for the trainer.

At launch, no training improvement had been established. See the overnight
follow-up below for the subsequent measurements.

### Production launch

Launched 26 October on the existing 5090; the baseline evaluation completed
and actual training updates began. Baseline on 65,536 deals per cell:

| Initial policy | Against own fresh D1 | Against B | Against J |
|---|---|---|---|
| P1 M10+B | 49.0788% [48.7343, 49.4233] | 50.1400% [49.8494, 50.4307] | 52.7877% [52.5102, 53.0652] |
| P2 R06+B | 48.1981% [47.8791, 48.5171] | 49.6271% [49.3550, 49.8992] | 51.7439% [51.4727, 52.0151] |

Intervals are 95% sampling CIs. Baseline fresh-D1 evaluations took 15.0 seconds
for P1 and 43.5 seconds for P2; fixed-opponent cells each took less than a
second. First training update: 5,000 roots per seat, 3.455M sampled claim edges,
4.77 seconds excluding checkpointing. The run has a rolling checkpoint and
automatically resumes it with smaller batches following a CUDA allocation
failure; it never saves a partially completed CFR iteration as a valid state.

### Overnight follow-up: update 10,500

[Full results, behavior figures and interpretation](2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md).
P1 own-fresh-D1 wins change from 49.079% to 48.267%, while P2 improves from
48.198% to 49.307%. Paired changes are −0.812 percentage points
[−1.208, −0.416] and +1.109 [+0.769, +1.449], respectively. The combined
D1-gap improvement is small and its paired interval includes zero.

P1's high-card openings increase from 0.513% to 57.099%. With both new
policies, third-decision reach rises from 12.836% to 37.963% for P1 and
from 2.614% to 15.591% for P2. Matched-opponent comparisons show that P1's
changed opening drives much of the longer play, with P2 learning more
high-card replies against it. These are fixed-opponent/self-play behavior
measurements, not fresh-D1 reach measurements. Training resumed unchanged
after the short behavior audit.

### Dashboard payload fix

At roughly update 12,100, the page could load while scores remained blank:
each `/data` refresh transmitted the complete training history, about 24 MB,
and the browser could start another refresh before the previous one finished.
The dashboard now sends only displayed fields from at most 500 historical
training updates plus the latest ten, retains every evaluation snapshot,
compresses responses, and permits only one browser refresh at a time with a
20-second timeout. A partially appended JSONL line no longer blanks the history.
Complete experiment logs remain unchanged on disk.

Verified through the actual localhost tunnel: **42,982 bytes in 1.57 seconds**,
28 evaluation snapshots including update 12,000, and successful rendering of
scores and CI graphics. Training was not paused; progress at update 12,148
was confirmed. Only the dashboard process was restarted.
