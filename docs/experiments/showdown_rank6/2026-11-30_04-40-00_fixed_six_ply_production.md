# Fixed uniform-six-ply + 10M production solve

**1 December storage migration COMPLETE:** recovered all 96 journaled updates after
checkpoint 2,580, then verified full checkpoint 2,678 and resumed training on the 1 TB
RTX 5090. Observed through 2,687 at about 27 s/update, with 651.5 GiB free. No tree change,
regret reset or averaging reset: averaging still starts after 2,262. Old rental
stopped, disk retained. Details are in the [migration log](2026-12-01_00-45-00_one_tb_production_migration.md).
The existing dashboard18114 and `refresh-six-ply.ps1` now use the replacement endpoint.

<!-- figure-refresh:start -->
**All seven figures refreshed on 01 December 2026, 18:07 UTC, through update 4,630.**
Source telemetry: 2026-12-01T18:05:22Z. The new averaging window contains **2,368 updates**.
Includes overview/speed, reset detail, combined ranks, individual high-card
and pair panels, recent oscillation and first responses. Historical prose
below retains its dated findings. Every average chart marks the reset after 2,262.
CPU-only response audit: 107.74 seconds; root average agreement
within 0.00000246 percentage points. Training is not modified by this command.
<!-- figure-refresh:end -->

## Refresh all figures

From PowerShell in the repository folder, run:

```powershell
.\refresh-six-ply.ps1
```

This reads the VM's latest telemetry, refreshes the CPU-only first-response
audit, regenerates **all seven figures** (PNG and SVG), and updates the dated
summary and response table in this file. It does not pause training or use
the GPU. The dashboard/tunnel does not need to be running; direct SSH with
your existing `arena_key` is used. Allow a few minutes, depending
on SSH/download speed and local plotting.

To redraw from already downloaded data without contacting the VM:

```powershell
.\refresh-six-ply.ps1 --cached
```

If PowerShell blocks scripts, the equivalent command is:
`.\.venv\Scripts\python.exe scripts\refresh_pbs_six_figures.py`. If the VM endpoint changes,
pass `--host NEW_ADDRESS --port NEW_PORT`. Reopen the Markdown preview if it
continues showing cached images.

## Averaging reset: after update 2,262

**On 30 November, we reset the averagers at every depth after completing
update 2,262, before update 2,263. We retained all accumulated regrets,
the fixed tree and the global CFR+ update counter.** Training continued from
the existing strategy; this was not a fresh training run.

| Completed update | Averaging window and linear weight |
|---|---|
| Up to 2,262 | Original historical average; excluded from the new average |
| **2,263** | **First update of the new average: weight 1** |
| 2,264 | Second update: weight 2; first verified complete checkpoint containing the new full-tree average |
| 2,262 + k | New-window update k: weight k, also multiplied by the player's own reach at that decision |

All plies and auxiliary frontier strategies share this new averaging window.
The new average is stored directly in checkpoints, so playing it does not
require replaying the preceding 2,262 updates. Regret/numerical counters
continue on their original schedule; only the averaging clock restarted.

![Old and new averages separated at the reset, with continuous current strategies](../../figures/pbs_six_average_reset_20261130.png)

The purple dashed line marks the boundary **2,262 → 2,263**. Blue and orange
curves are deliberately disconnected: their difference reflects different
averaging windows, not an instantaneous improvement or deterioration in play.
The gray current-iterate curve continues across the boundary. The lower panels
zoom in on the reset. All figures below use the refresh shown at the top of
this file. Every full-history average chart marks and separates the two
windows; the oscillation close-up shows a recent current-iterate cycle.

See the [full-tree averaging work log](2026-11-30_19-50-00_full_tree_online_averaging.md)
for implementation, recovery checks and timing evidence. This documentation
refresh did not pause or change training.

## Decision

Start a fresh CFR+ solve on the **already selected tree**. Do not repeat the
16 growth stages or their selection updates. The original 5090 is stopped at
committed update 577 with its disk retained; this run begins with fresh regrets
and fresh averaging on the replacement 5090.

The purpose is to converge the larger opening while using the durable direct
checkpoint path validated in the
[crash-cycle report](2026-11-30_04-00-00_5090_checkpoint_crash_cycle.md).

## Frozen game and topology

| Setting | Value |
|---|---|
| Game | Six ranks, 5v5, 69 claims, 246 hand classes per player |
| Uniform opening | Six plies; 154,617,246 real public edges |
| Saved selected extension | 44,553 frontier nodes; 9,999,998 extra edges |
| Total opening | **164,617,244 real public edges** |
| New edge selection | **None** |
| Continuation | Frozen 2x2 continuation game, explicit CALL versus continuation |
| Handoff recipe | Commit to frontier; gadget alpha 0.5 |
| Later solve recipe | 1,024 updates, 65,536 extra edges, four growth passes, 16 selection updates, maximum depth 8, terminal cutoff 10 |
| Opening averaging | Linear CFR+ weights with own reach; original window reset after 2,262; new weights start at 1 on update 2,263 |

The saved topology is copied into the production folder and verified. A single
topology-import record at update 0 appears in the journal's `growth` list;
**that is not a new growth search or a training stage**. The older raw telemetry
counts this import as one growth record; the dashboard labels the tree as fixed.

Matrix SHA256:
`a2d0f305c289068b664e47318859a87a22ca48382d902f8a5ab328b7250d7297`.

Canonical topology SHA256:
`ed233c4fb513ea51f68336c03d93bddb864667f7ce537182d367213bd63cf0da`.

## Schedule and implementation

- Target: **8,192 final CFR+ updates**. Each update covers both players and all
  165 partitions of the fixed opening.
- Durable full checkpoint after update 2, then every **3,000 seconds**.
  Updates pause during the save and continue within the same process.
- Retain two full-state image slots. Recovery restores the latest complete
  image and rolls the journal back to it; no long historical replay.
- Policy publication milestones: 256, 512, 1,024, 2,048, 4,096 and completion.
  Before the averaging migration, deep historical averages required replay.
  From the migrated checkpoint at 2,264 onward, full-tree average sums are
  stored directly; the new average can be played without historical replay.
- Fixed12 + ANS state storage, 1.2M partition target, maximum batch 64,
  leaf-query rows 16,384, eight CPU threads, highest matmul precision.
- Validated direct CALL kernels; merged global child batches and stable child
  arithmetic; resident early averages; synchronous parent-state writes.
- Host-state guard 170 GiB, pinned-pool cap 192 GiB, host allowance about239GiB.

The production CLI's new fixed-topology path passed a small end-to-end test:
fresh solve, checkpoint save, fresh-process resume, and policy publication.
All four updates were final-solve updates; zero selection updates ran.

## Launch and initial evidence

- Instance **63261329**, RTX5090, direct SSH `84.216.160.221:40084`.
- Rental has400GB storage; about397.6GiB was free after approved test cleanup.
- Launched **2026-11-30 04:36:34 UTC**, initial PID404.
- Tag: `production_uniform6_fixed10m_20261130`.
- Initial production checkpoint at update2 completed in **111.00 seconds**.
- By04:41:29 UTC, update6 had completed; its duration was **23.40 seconds**.
  Recent median:24.02seconds. Training resumed after saving without a process
  restart. No host memory-limit or OOM events were recorded.
- At update6:122.45GiB stored state,145GiB reserved pinned slabs,19.78GiB GPU
  tensors;276.13GiB disk free after the first full image.

At approximately24seconds/update, all8,192 updates take roughly55 compute
hours, plus a few percent for checkpoints and publication. This is a multi-day
target; the opening charts update after every completed iteration. Early
category changes are not an exploitability result.

## Dashboard

[Open the production dashboard](http://localhost:18114/).

- All six opening categories: high card, pair, two pair, trips, **full house,
  quads**. Smaller categories also have an expanded vertical-scale chart.
- Switch between the played average and current iterate.
- X axis: completed CFR+ updates or solver compute hours, with optional log X.
- Interactive zoom, hover values, legend toggles, and reset zoom.
- Update timing, host/GPU memory, free disk and latest protected checkpoint.
- Training data are read incrementally; rollback tails are removed from the
  plotted iteration sequence when a restarted branch supersedes them.

The dashboard uses Plotly7.2.0, installed separately from the frozen solver
runtime. It does not run GPU calculations.

Live browser checks passed: all six categories render, the smaller-category
chart has four series, log-X and zoom work, and switching current/average
changes the displayed series. No JavaScript errors. Desktop and mobile
screenshots were saved under `artifacts/pbs_uniform_six_20261129/` and the
desktop layout was visually reviewed. At update12 the recent speed was23.4s.

## Reproduction and recovery

Production folder on VM:
`/root/liars_poker/artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/`.

Its `launch.json` records the exact command, frozen runtime and hashes.
`worker.log`, `training.jsonl`, `status.json`, and `restart/LATEST.json` record
progress. The immutable source archive SHA256 is
`a4dbb8817da259a5eb38889c404eb8ffedf121d4ace98441abc53a4aa57abb61`.

The frozen runtime is under `runtimes/production_uniform6_fixed10m_20261130`.
The source archive and launch/status receipts are also backed up on the laptop
under `artifacts/pbs_uniform_six_20261129/hardware_results/63261329/production_launch/`;
the downloaded source archive hash was verified.
Use the same command with `--resume` and
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` after verifying no other solver is
running. A provider-level VM restart still needs the instance brought back
online; the detached worker survives laptop/SSH disconnections.

The original instance61054688 remains stopped and retained.

## Results review — 30 November, 16:00 UTC

**Training is healthy; the opening is moving strongly towards pairs.** This
review used existing telemetry and a CPU-only export of the saved upper solver.
No games were played, no GPU work was added, and training settings were unchanged.
The original review used telemetry through update 1,697 and a hand-level
export at update 1,701. The figure below has since been refreshed to the latest
downloaded data; the following dated tables and interpretations remain the original review.

![Opening behavior and update time through the latest refresh, with averaging reset marked](../../figures/pbs_fixed_six_review_20261130.png)

The timing panel now includes the cost of full-tree averaging after 2,262;
it no longer clips the new roughly 27–28-second updates to the old 26-second
axis limit. Checkpoint save pauses are excluded from this per-update timing.

### Progress and reliability

- About 11 hours 24 minutes elapsed; roughly 21% of the 8,192-update target.
- Median update time: 23.369s at updates 10–100, 23.383s at 500–600,
  23.388s at 1,000–1,100, and 23.380s over the last 100 updates. No gradual
  slowdown is visible.
- Fourteen successful full checkpoints, latest at update 1,626. Saves took
  68–117 seconds, totaling 21.5 minutes (about 3.1% of elapsed time).
- Same production PID404; GPU utilization sampled at 100%; zero cgroup OOM
  or memory-limit events. Stored state approximately 122.54 GiB, pinned slabs
  145 GiB. Disk free **147.75 GiB**, after establishing both checkpoint slots.
- Approximately 42.2 compute hours remain; allow roughly **43–44 wall hours**
  including the observed checkpoint overhead. This is an estimate, not a deadline.
- Tree size remained 164,617,244 edges. No growth, averaging reset, or change
  to the frozen continuation matrices occurred.

### Opening evolution

Probabilities below are exactly aggregated over physical-deal hand weights,
not estimated from sampled games. They describe P1's first action.

| CFR+ updates | High card, played average | Pair, played average | High card, current iterate |
|---:|---:|---:|---:|
| 256 | 28.56% | 67.23% | 26.65% |
| 512 | 23.65% | 74.78% | 20.32% |
| 1,024 | 16.64% | 82.64% | 13.02% |
| 1,536 | 13.26% | 86.31% | 9.14% |
| 1,697 | 12.68% | 86.92% | 9.50% |

The remaining played-average openings at 1,697 are two pair **0.1923%**,
trips **0.0664%**, full house **0.00031%**, and quads **0.1433%**. Current-iterate
two pair/trips are only about 0.0034%/0.0014%; much of their average mass comes
from earlier iterations. Quads persist and almost exclusively occur when the
player actually holds four of that rank (100% in the exported current iterate).

The important distinction within high cards is **ranks 1–5 versus rank 6**.
From 256 to 1,697, the average six-high probability actually rises from 6.44%
to 7.58%; lower high cards fall from 22.12% to 5.10%. At update 1,701, current
six-high is 8.04%, and all lower high cards together only 1.43%. Thus the data
suggest a mostly-pairs opening with a meaningful six-high component, rather
than the elimination of every high-card opening.

### Comparison with earlier policies and hand-level interpretation

| Saved opening | High card | Of which six-high | Pair |
|---|---:|---:|---:|
| G50 | 27.17% | 26.01% | 72.69% |
| 2x2_50 | 25.97% | 25.02% | 73.89% |
| New six-ply average, update 1,701 | 12.66% | 7.58% | 86.94% |
| New six-ply current, update 1,701 | 9.46% | 8.04% | 90.39% |

This is a substantive policy change, not only a smoother average: the
deal-weighted total-variation distance between the new average and 2x2_50's
per-hand opening distributions is 18.74 percentage points. However, tree size,
training history and convergence all differ, so this is not a controlled
measurement of the benefit of adding depth alone.

The emerging rule is **not simply to announce a pair already held**:

- On five-distinct-rank hands, the new average opens a pair 84.80% of the time
  (current iterate 88.62%).
- Conditional on choosing a pair claim, the player holds zero cards of its
  rank 28.74% of the time, one card 31.49%, and two or more 39.78%.
- Pair ranks 6, 5 and 4 account for 34.43%, 24.84% and 16.09% of all openings.
- Six-high is also not a simple signal of holding a six: among six-high
  openings, 62.18% hold a six, versus a 63.52% unconditional deal probability.
  This aggregate does not imply independence from the rest of the hand.

### Interpretation and next decision

The direction resembles the earlier 4v4 movement towards pairs, now within
a much deeper 5v5 opening and without B continuation play. That makes the
behavior interesting, but **does not establish the Nash opening or improved
exploitability**: the frontier still uses the approximate frozen 2x2 game.

The average is still moving; current high-card mass ranges from 9.50% to
10.80% in the last 100 recorded updates. Current and average per-hand opening
distributions differ by 4.73 percentage points of deal-weighted total variation.
There are occasional oscillations in the current strategy; they should not
be read as crashes or averaged-policy reversals. No full-tree regret bound or
fresh whole-game strength evaluation is available for this run yet.

**Recommendation: continue the existing solve unchanged.** The engineering
is behaving as intended, and there is still observable convergence work to do.
Compare the 2,048/4,096 snapshots before attributing the new opening to a
settled equilibrium. The first 100 iterations now contribute only about 0.35%
of the root's linear averaging weight, so removing them is not a priority.

Evidence: `docs/data/pbs_fixed_six_review_20261130.json`; local raw telemetry
and root rows under `artifacts/pbs_uniform_six_20261129/production_review_*`.
Analysis helper: `scripts/review_pbs_fixed_six.py`. Historical root rows came
from the previously verified `pbs_uniform_six_opening_20261129.json` export.

## Oscillations, detailed actions, first response and evaluation storage

**Chart refresh, 30 November 19:33 UTC:** all overview, rank and first-response
figures below now include update **2,226**. The earlier audit narrative and
its explicitly dated tables remain historical observations. Latest averages:
11.309% high card, 88.386% pair; high card 6 contributes 7.864%. The latest
current iterate opens high cards 10.733% and pairs 88.898%. CPU trace audit
took 3.55 seconds; reconstructed root averages agree with logged averages
within 0.00000105 percentage points. Training remained unchanged at about
23.4 seconds/update, with approximately 147 GiB free.

30 November, approximately 18:00 UTC. Training continued unchanged during this
CPU-only audit. The audit read all 1,986 committed upper-policy records in
**3.17 seconds**, checking each record's hash. Reconstructed linear root
averages matched production telemetry within **0.00000132 percentage points**.

### What causes the sharp changes?

![High-card and pair ranks, current and averaged](../../figures/pbs_six_detailed_openings_20261130.png)

#### Individual ranks: current strategy versus played average

These separate panels make the fluctuations visible without the largest
action drowning out the others. **Colored solid lines are the current iterate;
dashed gray lines are the linear played average.** The purple dotted line
marks **the reset after update 2,262**; the shaded region uses the new window
starting at weight 1 on update 2,263. Gray curves are disconnected at this
boundary, while the current-iterate curves continue without a regret reset.
The horizontal axis is
completed CFR+ updates; the vertical axis is the percentage of all opening
deals on which that claim is chosen, accounting for physical hand frequencies.
Each panel has its own vertical scale. These are saved observations through
the update shown in each figure title and the refresh summary above, not live plots.

![Current and averaged high-card openings, with one panel per rank](../../figures/pbs_six_current_high_ranks_20261130.png)

High cards 1-5 repeatedly return sharply and then decay. High card 6 behaves
differently: its overall share rises, with temporary dips around several of
the later revivals of lower high cards. The shrinking average for lower high
cards is considerably smoother than their current strategies.

![Current and averaged pair openings, with one panel per rank](../../figures/pbs_six_current_pair_ranks_20261130.png)

Pair 1 also has repeated revivals against a declining trend. Pairs 3-5 gain
share overall; pair 6 settles near 35%, with temporary drops. Therefore the
oscillation is not simply a uniform change in all pairs versus all high cards.

![Recent current-strategy oscillation, selected from the latest 400 updates](../../figures/pbs_six_cycle_zoom_20261130.png)

This refreshed close-up selects the largest increase in current high-card
probability within the latest 400 updates, showing 30 updates before it and
up to 55 afterward. Its title gives the exact interval. Lower high cards
revive together while pairs 4-6 lose probability. Other categories also change,
so the two panels are not a complete accounting of the probability transfer.
The older numerical investigation below still refers to its named historical
cycles, including update 1,288.

The spikes are genuine changes in the current strategies across many hands.
They do not coincide with checkpoint saves or the publication schedule, and
there had been no tree growth or averaging reset in that historical interval
(the later reset after 2,262 is marked separately). At five large jumps examined
(updates 300, 489, 677, 951 and 1,288), **none of the root hand rows switched to
the uniform-policy fallback**.

Some jumps are more complicated than high cards taking probability from pairs.
For example, from update 488 to 489, high cards gain 1.95pp and pairs gain
3.12pp together: they recover probability from a brief two-pair/trips/higher
spike. At update 1,288, high cards gain 1.26pp while pairs lose 3.15pp and
higher categories gain 1.90pp. Five-distinct-rank hands are prominent in the
latter event; hand23456 alone contributes 0.175pp of the high-card increase.

The natural explanation is feedback between regret-matched policies. The
implementation updates each action's nonnegative cumulative regret and then
normalizes it into an action probability:

$$R_{t+1}(a)=\max\{0,R_t(a)+v_t(a)-v_t\},\qquad
\sigma_{t+1}(a)=\frac{R_{t+1}(a)}{\sum_b R_{t+1}(b)}.$$

A previously unused action can acquire positive regret and re-enter quickly,
especially when the positive-regret denominator is small. The opponent's
changing strategy affects many hand rows at once. This permits sharp current
strategy changes and slower correction, while the played average stays smooth.
It is analogous to the feedback that produces cycling in simple adversarial
games; the present trace does not establish a particular rock-paper-scissors
cycle or a unique causal continuation node.

**Limit of the diagnosis:** the historical trace stores strategies, not the
per-action value increments and regret magnitudes at every update. Therefore
the exact causal chain behind each jump has not been recovered. We have ruled
out the scheduled reset/publication explanation and the root uniform fallback;
we have not proved that every fluctuation is purely strategic rather than
partly influenced by deeper numerical approximation. The root itself uses
float32 regrets. Deeper state uses the previously validated fixed12 format.

### First response

![P2's first response conditional on P1's opening](../../figures/pbs_six_first_response_20261130.png)

For each opening claim, P2 hands are weighted using the joint deal distribution
and P1's probability of that opening. This includes deck blockers. In the
played-average view, each player's own linear average is formed first; then
we condition on the opening. We do not average per-iteration conditional
matchups, which would be a different statistic.

The refreshed chart reaches the update in its title. Both players' averages reset after
2,262, and the curves are disconnected there; conditional responses can
therefore change at the boundary even though regrets were retained.

<!-- response-refresh:start -->
At update **4,630**, using the restarted average:

| P1 opening | P2 call | P2 higher high card | P2 pair | P2 two pair or higher |
|---|---:|---:|---:|---:|
| High1 | <0.001% | 31.50% | 68.32% | 0.18% |
| High6 | 0.00% | 0.00% | 99.90% | 0.10% |
| Pair3 | 0.74% | 0.00% | 97.52% | 1.74% |
| Pair4 | 2.60% | 0.00% | 81.03% | 16.37% |
| Pair5 | 6.28% | 0.00% | 48.21% | 45.50% |
| Pair6 | 12.39% | 0.00% | 0.00% | 87.61% |
<!-- response-refresh:end -->

In particular, the opening cycles cannot be explained just by P2 repeatedly
starting to call high cards: its direct calls there are essentially absent.
The relevant feedback includes later raising and continuation play. Response
aggregates are appreciably more stable than the root current-iterate spikes;
for example average call against pair6 moves from11.86% at256 to12.40% at1,986.

The live18114 dashboard now contains separate high-rank and pair-rank charts
and a P2 response panel with a selectable P1 opening. The first-response panel
is a **saved trace audit**, with its audited update labelled, while the root rank plots
continue updating live. Both honor current/average selection and zoom. Browser
checks passed, including selecting pair6 and verifying finite plotted values.

### What is actually stored?

There are two separate preservation paths:

1. **Training recovery:** two rolling full-state image slots, approximately
   124GiB apiece on disk at present. These restore current regrets and online
   averages directly after a failure. They are not the only retained policies.
2. **Frozen playable policy specifications:** publications at256,512,1,024,
   then2,048/4,096/final. They contain the frozen continuation environment,
   tree/topology identity, a committed trace prefix, upper averaged policies,
   and already-materialized first-four-ply averaged policy pages. Historical
   publications remain separate and immutable.

The256/512/1,024 publications add approximately0.379/0.406/0.421GiB each for
their own metadata and early pages. They share the environment and growing
trace through hard links; each manifest only exposes its frozen prefix.
The trace prefixes are0.153/0.337/0.698GiB respectively. Thus summing directory
sizes naively can count shared data repeatedly.

**Storage tradeoff:** plies5/6 and selected7/8 have not been precomputed into
complete averaged policy pages. On a cache miss, `TraceOpening.ensure()` replays
the relevant original partition across the saved update history, accumulates
the correct own-reach-weighted average, and writes compressed pages plus
handoff bounds. Later requests use those pages. Training recovery is fast
because of full images; this separate policy materialization can still be
expensive. A full dense float32 action table alone is approximately151GiB,
before handoff bounds; compressed size at this horizon is not measured.

### Proposed evaluation — discussion only, not launched

Use one frozen publication initially, preferably2,048:

1. Time a small representative set of missing deep partitions and measure
   which are demanded by actual play **and attacker hypothetical queries**.
   Do not extrapolate the old20-update smoke timings to2,048 without measuring.
2. Keep the played average and commit-to-frontier rule exactly as specified.
   Neither the last iterate nor a newly solved subgame is a substitute for an
   unmaterialized opening page.
3. Batch games by their first-two-claim prefix and reuse cached deep pages
   across opponents, seats and evaluation top-ups. The default6GiB cache can
   otherwise thrash; size the cache/work queue from the timing and disk audit.
4. Compare against2x2_50 andH152, then the existing N=0/1/2 min-raise-then-D1
   protocols. Use the established variance-reduced scoring and exact opening
   contributions where available. These attacks preserve continuity with the
   old results but do not certify true exploitability.
5. Separate reconstruction time, later local-solve time and game-scoring time
   in the report. A later4,096 snapshot is a different policy and may require
   new reconstruction, so avoid eagerly materializing many snapshots first.

No evaluation or new GPU workload was started for this review.
Evidence: `docs/data/pbs_six_dynamics_20261130.json`; full audit under
`artifacts/pbs_uniform_six_20261129/production_dynamics_review.json`.

### Rough cost of reconstructing the averaged opening

This is a planning estimate from saved timings, **not a measured export of the
new 2,048-update policy**. No reconstruction or evaluation was launched for
this estimate, and production training was not changed.

| Required output | Rough cost at 2,048 updates |
|---|---|
| First four plies | Already exported; ordinary page loading, roughly seconds |
| One uncached deep partition | Minutes; allow roughly 10-30 minutes for a substantial partition, with smaller ones cheaper |
| All deep partitions of the opening | Tens of GPU-hours; budget roughly 20-50 hours before further export optimization, with substantial uncertainty |

The evidence behind the scale is:

- Production currently takes about 23.4 seconds per full-tree update. Running
  2,048 such updates is 13.3 GPU-hours. This is a comparison scale, **not a
  lower bound** on reconstruction: replay can keep a partition resident but
  also has different batching, averaging and export costs.
- The older original-5090 replay log for partition 11 spent about 15.3 seconds
  per 23 late updates, or 0.67 seconds per update. That rate alone would be
  about 23 minutes for 2,048 updates of that partition. It reconstructed
  training state rather than the complete averaged-policy export, and the
  hardware and topology history differ from this production run.
- Historical H100 partition-17 checks measured 0.78 seconds/update with the
  existing path and 0.42 with compact batching. These are evidence that replay
  implementation matters; they are not measurements of this 5090's export.
- There are 165 partitions with unequal costs. The current lazy policy loader
  does not automatically inherit all the production solver's optimizations.
  Setup, accumulated-average handling and output compression also matter.

At 8,192 updates the historical-replay component would be approximately four
times the 2,048-update cost if we left the implementation unchanged. The
20-50-hour allowance is not a guaranteed upper bound. A representative timing
check is needed before committing to a full export.

**The preserved policy is recoverable, but recovering every deep average is
not a cheap checkpoint load.** The rolling images make training recovery fast;
they do not contain all historical deep averages. This cost should have been
made more explicit when describing the storage tradeoff.

We can materialize only the partitions evaluation needs, retain them, and
reuse them across matchups. However, hypothetical D1 queries can demand more
partitions than actual game trajectories, so that saving must be measured.
Later searches beyond the stored opening frontier are a separate cost. The
next useful engineering measurement would be one ordinary and one heavily
expanded partition, followed by adapting the fast replay path before a large
evaluation campaign.

Timing sources: `artifacts/pbs_uniform_six_20261129/pipeline_results/production_recovery432.log`
and `artifacts/pbs_uniform_six_20261129/hardware_results/h100_recovery_p17.json`.

#### Follow-up: this is an export-design problem, not a cost per game

The user correctly challenged the practical consequence of this design.
The 20-50-hour figure above is an uncertain allowance for reconstructing the
**entire averaged opening using the existing path**, not a measured requirement
for playing one game and not a new property of CFR+. It should not be used to
schedule a large export without a representative benchmark.

Code inspection confirms the underlying problem: `publish()` saves the upper
average and `EarlyAverages` through four plies, but `TraceOpening.ensure()`
reconstructs missing deeper averages by advancing `PartitionReplay` through
the historical trace. Its default 6 GiB derived-page cache can even evict
expensively reconstructed pages. Thus the present implementation optimized
training storage while deferring a substantial part of producing a practical
playable policy. Fast recovery of training state did not fix that separate
problem. The previous publication checks established correctness at short
horizons, not acceptable policy-access latency at production horizons.

The proper next engineering direction is to preserve deeper own-reach-weighted
average sums during training, with compressed/streamed storage and checkpoint
coverage, so publication needs normalization and output rather than historical
re-solving. Its memory, bandwidth and disk overhead must be measured. Existing
progress remains recoverable: keeping the exact average from update zero
requires recovering its missing historical sums once. Alternatively, retaining
regrets and starting a new averaging window would avoid recovering those old
sums, but would explicitly define a different averaged policy; that change has
not been made. No exporter, averaging rule or production process was changed
during this follow-up.

### What six-ply training retains, and why averages are separate

The solver does implement the agreed **uniform six plies plus the fixed
9,999,998 selected extra edges**. There is no replacement of plies 5/6 with a
shallower solve. Every retained decision has its own tabular regret state for
each private hand and legal action. Full alternating CFR+ traversals update
that state, subject to exact zero-counterfactual-reach skips and the documented
fixed12 numerical representation. Continuation payoffs at the tree frontier
are still the frozen approximate CALL/2x2-M game.

| Quantity | First two plies | Plies 3/4 | Plies 5/6 and selected deeper decisions |
|---|---|---|---|
| Current cumulative regrets | Retained | Retained | Retained in compressed partition state |
| Current strategy | Derived from regrets | Derived from regrets | Derived from regrets; no history replay needed |
| Historical average-strategy sums | Retained | Retained by `EarlyAverages` | **Not retained online** |
| Historical input trace sufficient for reconstruction | Retained | Retained | Retained through the upper-policy trace and frozen numerical recipe |

There are two different tables in normal tabular CFR+:

1. **Regret table:** determines the next/current strategy by regret matching.
2. **Strategy-sum table:** accumulates the average policy we intend to deploy.

For player i at information set I, the latter is

$$S_i(I,a)=\sum_t w_t\,\pi_i^{\sigma_t}(I)\,\sigma_i^t(I,a),
\qquad
\bar\sigma_i(I,a)=\frac{S_i(I,a)}{\sum_b S_i(I,b)}.$$

Here w_t is the linear iteration weight and pi is that player's own action
reach. The current positive regret table determines sigma at the current
update; it does not determine S. Regret clipping also loses historical
information. Normalizing the final regrets therefore gives the current
iterate, not the played average. We could export the current iterate without
historical replay, but that would explicitly change the policy being tested;
the oscillation charts illustrate why the distinction matters.

**The implementation choice that caused this:** `StreamingOpening` constructs
the deeper `Arena` with `averages=False`, while retaining all regret arrays.
It separately enables the much smaller first-four-ply `EarlyAverages` table.
This saved memory and transfer bandwidth during training, but left a deferred
reconstruction bill for deeper historical averages. It was a deliberate
storage mechanism whose production evaluation cost was inadequately checked,
not an accidental reduction in search depth.

#### How reconstruction is possible

The tree is divided into subtrees below the first two claims. Each subtree's
dependence on the rest of the tree is supplied by the incoming per-hand
reaches. `UpperTrace` records the upper strategies on every iteration,
including P1 before and after its half-update, preserving alternating-update
order. The frozen tree, continuation matrices, initialization, iteration
counters and numerical-kernel/rounding identities are also preserved.

For one subtree we can therefore:

1. Recreate its original initial regret state.
2. Read the saved incoming strategies/reaches for iteration 1; redo that
   subtree's update and accumulate its own-reach-weighted strategy sum.
3. Repeat for iterations 2 through T using the saved incoming data.
4. Normalize the recovered sums and export the policy and handoff bounds.

Other subtrees do not need to be solved simultaneously: their influence on
the upper decisions has already been captured in the saved upper trace.
The replay path reproduces the original numerical recipe rather than guessing
a policy from the final regrets. Prior replay correctness checks support this
mechanism, but they do not establish that a full production export is fast.

#### Option 2: keep regrets, start a properly stored new average

This is an attractive way to avoid recovering historical strategy sums. The
intended sequence would be:

1. Keep the entire current tree, continuation model and accumulated regrets.
2. Add persistent averaging for all real decisions and the auxiliary frontier
   choices needed for consistent policy export and handoff bounds.
3. Start a common new averaging window across **all** plies, including the
   first four, and continue CFR+ from the retained regrets. Use a separate
   averaging clock; do not inadvertently reset the regret/numerical counters.
4. Include those sums in recovery checkpoints and frozen policy publications.

This eliminates the need to replay earlier iterations for the new average.
It does **not** eliminate the cost of storing/updating average sums or the
need to run enough further updates to obtain a useful new average. A dense
float32 sum for real actions alone is roughly 151 GiB before auxiliary leaf
state, so the implementation needs streaming/compression and a measured
memory/bandwidth budget. Merely setting a reset flag is insufficient.

At the time of that proposal, the run and averaging window had not been changed. No historical
policy artifacts were deleted. The refreshed charts and this explanation
come from source inspection and the CPU-only audit, not additional GPU work.

### 30 November, evening: full-tree stored averages implemented

The user subsequently authorised the migration described above. Training was
paused safely at **2,262**, preserving its full regret checkpoint. Full-tree
float32 average sums are now stored losslessly, including the latent leaf
strategies needed for handoff bounds. A common new linear window starts with
weights **1, 2, 3, …** at global updates **2,263, 2,264, 2,265, …**, while
regret counters and the fixed tree remain intact. **The reset boundary is
after 2,262, not after the first migrated checkpoint at 2,264.**

The first complete migrated checkpoint at **2,264** passed direct policy
access on CPU, including the selected extensions. Its first-two-move sums
exactly match independent weights 1 and 2. Small full-state crash/recovery
tests also passed exactly. Warmed whole-tree updates measured **27.25–27.67 s**
versus the previous roughly 23.4 s; the first larger save took **144 s**.
There is no historical CFR replay needed to play the new average.

Detailed design, measurements, the resolved disk-accounting issue, validation
results and current resume status are in the
[full-tree averaging work log](2026-11-30_19-50-00_full_tree_online_averaging.md).
Earlier charts and policy-average statements above refer to the old window;
the live dashboard labels the boundary after update 2,262 explicitly.
