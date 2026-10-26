# M10 P1 with updatable tabular P2 openings and neural suffixes

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

## Purpose and status

**Follow-up:** The [frozen cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md)
finds a small, clear P1 suffix gain against the same learned P2, examines
averaging versus current play, and records replay-weight and regret-fit concerns.

The previous unrestricted neural P2 experiment is **checkpointed and paused at
update 4,157**, with its last published average at 4,100. Its artifacts and
dashboard on port 18796 are preserved.

This experiment replaces P2's early neural regret approximation with exact
GPU tables. It tests whether P2 can retain and improve useful early play while
both players learn later decisions. It is one integrated sampled CFR+ process,
not an R-series menu expansion or a continuation-table rebuild.

- New run: `/root/liars_poker/artifacts/cfr69_hybrid_p2_20261026` on the existing 5090.
- New dashboard: [localhost:18797](http://127.0.0.1:18797/).
- Launch: `scripts/start_cfr69_hybrid_p2.sh`.
- Reconnecting laptop tunnel: `scripts/tunnel_cfr69_hybrid_p2_dashboard.ps1`.
- No other training runs are resumed; no old artifacts are deleted.

The main process launched at **00:37 UTC on 26 October**. The dashboard's live
API, DOM, numerical score table and CI chart code passed the browser-script
check against actual served data. Initial baseline evaluations are followed
automatically by training and scheduled average-policy publications.

## What learns

| Public depth | Decision | Current training policy | Published average policy |
|---:|---|---|---|
| 0 | P1 first | Fixed M10 | Same M10 table |
| 1 | P2 first | Tabular regret matching | Tabular reach-weighted average |
| 2 | P1 second | Fixed M10 | Same M10 table |
| 3 | P2 second | Tabular regret matching | Tabular reach-weighted average |
| 4 onward | Both players | Neural regret matching | Fitted average-strategy networks |

M10 is `artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000`.
P2 starts from R06,
`artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000`.
Neural suffixes start with B behaviour on the first update, zero inherited
regrets, empty replay and B-initialised average networks. They subsequently
use their learned current policies; B is not a permanent continuation cutoff.

The training game constrains P1's first two decisions to M10. Consequently,
an improved P2 here need not be a better universal P2 against every opening.
We retain fixed-policy and unrestricted D1 evaluations to expose that issue.

## Tabular updates

P2 first decisions use `(opening claim, P2 hand, action)` rows. Second decisions
use `(c,r,a, P2 hand, legal action)`, where `c<r<a`. There are 52,394 public
triples, 6,601,644 second-decision hand rows, and 115,528,770 packed legal
action entries. A float32 packed table occupies about 441 MiB. Current
regrets, pending increments, average sums and the immutable seed remain on
the GPU; there is no Python loop over hand/action entries.

During P2 traversals we collect sampled action advantages. All batches read
the same current table. At the end of the P2 collection phase:

`R_next(I,a) = max(0, R_current(I,a) + sum(sampled advantages at I,a) / K_P2)`.

Clipping occurs **once after aggregation**, not separately per visit. The
first P2 raise is fully expanded; later decisions use the D8M eight-raise
sampling scheme with inclusion corrections. CALL is exact. Neural suffix
updates retain the existing aggregate-before-clip regression path.

R06 is a behavioural prior, not a source of genuine historical CFR regrets.
We initialise positive regrets proportional to its probabilities, scaled by
each row's exact counterfactual reach under the dealt-hand distribution and
fixed M10 prefix. Prior strength is one utility unit. This prevents common
and rare infosets from receiving arbitrarily different effective prior
strengths when updates are divided by the total traversal count. The initial
prior is not added again each iteration.

For the second P2 decision, that fixed reach is

`mass(c,r,a,y) = sum_x Pr(x,y) M10(c|x) M10(a|c,r,x)`.

P2's probability of choosing `r` is deliberately absent: counterfactual
regrets exclude the updating player's own reach. This exact calculation is
used to scale the initial prior. Subsequent learning uses actual traversals,
including the evolving policies and later neural play.

## How we form one average policy

P2 strategy observations are collected during P1 traversals. P2's own earlier
action probabilities already affect how often its second-decision rows are
visited. Multiplying those visits by own reach again would double-count it.
We accumulate each observed current strategy with the CFR iteration weight,
inverse traverser-action inclusion where needed, and **1/K_P1**.

At an early P2 infoset the remaining chance/M10 reach factor is fixed and
cancels when normalising the accumulated action weights. For example, own
reach 0.9 then 0.1 with iteration weights 1 then 2 gives relative weights
**9:2**, not 1:2 or 81:2. Changing the number of sampled roots must not change
that target merely by changing the number of records.

Later average-network records receive the corresponding **1/K_traverser**
normalisation too. This is an explicit change from the preceding runner's
unnormalised variable-root average records, enabled only for the hybrid.
The average nets and tables therefore estimate the same iteration weighting.
Neural fitting and finite replay still introduce approximation error.

An unobserved table row falls back to R06. Published snapshots contain the
normalised observed table rows plus the fitted suffix networks. They do not
mix a current opening with an averaged suffix. P1's published early policy
remains M10 throughout.

## Compute and schedule

The inherited D8M-style suffix recipe uses 2048×2048 regret networks,
1024×1024 average networks, 8M recent regret records and an 8M strategy
reservoir per player. Each update has 120 regret steps at batch 4096 and
30 online average steps. Regret LR is 0.0003. Q is a variance-reduction
baseline; traversals still reach terminal outcomes.

Target total sampled claim edges/update ramps through 1M, 2M, 4M, then 8M
after update 50. Per-seat root counts adapt to measured cost. First learned
decisions are fully expanded (P1 depth 4 and P2 depth 1); later own raises
use eight-action sampling. No B/J/D1 continuation columns are built.

Initial root batches are 32,768 for P1 and 2,048 for P2. The adaptive
controller may increase them to 131,072 and 4,096 respectively. Network
inference is chunked to at most 32,768 rows. Larger measured batches offered
little additional throughput for substantially more memory.

Publish at 25, 50, 75, 100, then every 125 updates. Each publication refits
both average suffix networks for 5,000 steps at batch 16,384. It evaluates
65,536 paired games per seat/opponent, with batch 4,096, against B, J, the
fixed M10/R06+B reference, and the snapshot's own fresh unrestricted D1.
The dashboard displays numerical win rates, 95% sampling CIs, paired changes,
training speed, losses, and tabular visit/coverage counts. Higher win rate is
better for the named player; D1 scores are not exact exploitability.

## Correctness and timing evidence

`scripts/check_cfr69_hybrid_p2.py` runs on the 5090 and checks:

- Initial tabular probabilities agree with R06, including legal-action packing.
- Exact counterfactual reach agrees with explicit hand-pair summation.
- Opposing increments cancel before clipping; tables stay fixed during collection.
- Average weights correctly account for own reach and different traversal counts.
- Early P2 records go to tables; neural records start at depths 4/5 for P1/P2.
- Three real traversal/regret/average updates produce finite losses.
- Saved table state restores exactly; published tables reconstruct losslessly.
- Fresh responder caches, including forced evictions, return the composite
  probabilities; posterior reach products use the updated tables.

The separate end-to-end smoke completed two updates, average publication and
both-seat evaluations, then restored its compressed checkpoint and completed
update 3. Smoke scores have only 256 games and are not evidence of quality.

Initial traversal-only timing after three real updates, with full-size
neural replay allocations:

| Traverser | Batch roots | Claim edges/s | Peak allocated GPU memory |
|---|---:|---:|---:|
| P1 | 32,768 | 6.11M | 14.19 GiB |
| P1 | 65,536 | 6.67M | 15.98 GiB |
| P1 | 131,072 | 6.91M | 19.56 GiB |
| P1 | 262,144 | 6.99M | 26.45 GiB |
| P2 | 2,048 | 6.97M | 16.18 GiB |
| P2 | 4,096 (final check) | 7.09M | 19.99 GiB |
| P2 | 8,192 | 7.07M | 27.36 GiB |

The largest P2 batch triggered allocator pressure and recovery, despite
eventually completing. It is not the production ceiling. Table application
itself took about 0.004 seconds/update in these checks; traversal, neural
record processing and fitting dominate. These are traversal-only rates,
not complete-iteration or publication timings.

## Storage, resume and artifacts

`latest_checkpoint.pt.zst` atomically contains neural state, replay, RNG,
progress, current tabular regrets and average sums. Resume validates the
source policy hashes and settings. A persistent `PAUSE` file or SIGINT asks
for a stop after the current work unit and a complete checkpoint.

Each `snapshots/<update>i/` contains:

- `average_policy/`: the fitted neural suffix.
- `p2_tables.pt.zst`: lossless first-decision table and sparse updated
  second-decision rows, referencing the immutable R06 seed for unvisited rows.
- `composite.json`: the M10/R06 source manifests and table/suffix paths.
- `READY.json`: written only after both neural and table components are saved.

**Keep M10 and R06 with this run.** Snapshot table files are intentionally not
self-contained copies of their unchanged seed rows. The loader reconstructs
the full GPU lookup table before play; there is no per-decision disk access.
The initial full-table export would have repeated about 381 MiB per snapshot.
The final three-update sparse export was **1.7 MiB**, and reconstructed both
tables bit-for-bit identically to the full averaged tensors. Sizes will grow
as more second-decision rows receive average-policy observations.

The playable interface is `SuffixPolicy(snapshot/'average_policy', M10,
snapshot, prefix_mode='both')`. For these frozen published policies, “both”
means both seats' early tables are looked up, not that P2 was fixed in training.

Checks/logs are under `artifacts/cfr69_hybrid_p2_final_checks_20261026` and
`artifacts/cfr69_hybrid_p2_smoke_20261026` on the VM. The main run logs
`training.jsonl`, `evaluations.jsonl`, `q_fit.jsonl`, `status.json` and
`train.log`. Do not infer policy improvement from training losses alone.

## Publication-speed improvement, resumed after update 225

The initial perceived update rate included frequent average-policy publication.
Measured updates 151–195 averaged **2.307 s**: traversal 1.634 s, regret fitting
0.539 s and online average fitting 0.133 s. Table application was about
0.0035 s and is included in those timings. At snapshots 25–100, average
refitting/export added about 96 s and evaluation another 41–45 s, before
checkpoint saving. The scheduled publication interval becomes 125 updates
after update 100; the initial 25-update cadence is not permanent.

The old O4 refit sampled each minibatch from CPU replay and copied all its
features, targets, masks and weights to the GPU. The new hybrid path caches
**one player's frozen replay on the GPU for the duration of that player's
fit**, then releases it. It retains the original CPU random-index stream,
same samples, float32 arithmetic, optimiser, 5,000 steps and batch size 16,384.
It falls back to the previous path if a memory preflight cannot leave 4 GiB
of GPU headroom. Training replay storage remains on CPU.

`scripts/benchmark_cfr69_average_cache.py` tested the actual update-225
checkpoint with full 8M-row reservoirs and 16 GiB of allocated GPU ballast
to represent the live trainer. Each comparison ran 300 fitting steps.

| Fit | Old ms/step | Cached ms/step | One-time cache copy | Projected 5,000-step fit, old → new |
|---|---:|---:|---:|---:|
| P1 | 9.878 | 2.991 | 0.444 s | 49.39 → 15.40 s |
| P2 | 8.435 | 2.871 | 0.647 s | 42.17 → 15.00 s |

All resulting network parameters were **bit-for-bit identical** after each
300-step comparison. Combined fitting is projected to fall from 91.6 to
30.4 seconds. This is about a 3× speedup for the fit, not for the whole
experiment; with 125 CFR updates between publications the expected overall
benefit is roughly 15%, depending on Q fitting and checkpoint cost.

The run was checkpointed at 225 for this test and then resumed with the cache
enabled. Future actual fit times, staging bytes and copy times are logged in
`average_fit.jsonl`. The runner also avoids saving the same iteration twice
when a requested pause coincides with an already-completed snapshot checkpoint.
No fit steps, evaluation samples, or learning updates were removed.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.

The run remains active. This audit uses the last **fully completed** publication in the retrieved data: **2,600**; update 2,725 was partially evaluated when captured. All cells use 65,536 paired deals. Baselines are M10+B for P1 and R06+B for P2. P1 prefix_B means R06+B, and P2 prefix_B means M10+B.

Scores are from the **seat named in the metric**, higher is better. Changes are percentage points.

| Metric | Seat win rate [95% CI] | Paired change from same-run baseline [95% CI], pp |
|---|---|---|
| P1_B | 50.2433% [49.9528, 50.5339] | +0.1033 [+0.0670, +0.1396] |
| P1_J | 52.7824% [52.5049, 53.0599] | -0.0053 [-0.0404, +0.0298] |
| P1_fresh_D1 | 49.0834% [48.7387, 49.4282] | +0.0047 [-0.1150, +0.1244] |
| P1_prefix_B | 50.7904% [50.5118, 51.0690] | +0.0724 [+0.0386, +0.1062] |
| P2_B | 45.4136% [45.1365, 45.6907] | -4.2135 [-4.5098, -3.9171] |
| P2_J | 46.9988% [46.7117, 47.2858] | -4.7451 [-5.0295, -4.4608] |
| P2_fresh_D1 | 22.4971% [22.3206, 22.6736] | -25.7010 [-26.0550, -25.3470] |
| P2_prefix_B | 50.3393% [50.0403, 50.6382] | +1.0573 [+0.7922, +1.3223] |

### Interpretation and next decision

The main P1 fresh-D1 change is essentially zero within uncertainty. Small fixed-opponent gains and the separate high-sample frozen cross-play diagnostic show real suffix learning, but do not establish improved robustness. P2 improves against M10+B as intended, while its standalone D1 score worsens; that alone does not invalidate this restricted training objective. The next priority is the controlled averaging/root-allocation/regret-fit screen, rather than inferring that B is optimal or that simply continuing indefinitely will solve the plateau.

[Concrete follow-up experiment plan](2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md). The [frozen cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md) separates learned suffix improvement from fresh-responder performance.
