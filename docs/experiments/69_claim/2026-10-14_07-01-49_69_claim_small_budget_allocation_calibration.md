# Tiny from-scratch allocation calibration

## Purpose

Before launching the proposed 18-arm learning screen, check whether nine
expansion protocols cover a useful breadth range and how many roots a small
edge budget would allow. Also measure the immediate traversal/fitting cost
balance. This is not an exploitability experiment or a 1,000-iteration run.

## Method

All cases restore the same seed-17 fresh regret and strategy weights. Q is
not ready, matching the initial from-scratch regime. CALL is always evaluated,
the first own decision expands all legal claims, and the existing highest-
regret-plus-uniform remainder selection is retained. The last budget repeats.

For each protocol, test **5, 20 and 80 total roots**, split 1:4 between players,
under three sampling seeds: **81 cases**. Root deals and RNG starting points
are matched across protocols; downstream action streams diverge as trees do.
Both players' policies remain frozen during collection. Afterwards benchmark
24 regret steps/player at batch 4,096 and six strategy steps/player, using
LRs 1e-4 and 1e-3 respectively. Discard all fitted weights before the next
case. No Q fitting, O4, checkpoint loading or continuation is performed.

Each case is limited to 20 seconds, with a 240-second overall ceiling. Empty
test replay capacities are 500k rows/player; no case overflowed. The first
CUDA warm-up case is excluded from the dashboard's timing chart. Later
measurements still have ordinary timing noise and are not isolated steady-
state throughput benchmarks.

## Results

The final pass completed all 81 cases in **23.9 seconds**, with **zero failures**
and a maximum allocated GPU footprint of **2.30 GiB**. Existing E runs stayed
paused. Table breadths average the three 80-root cases; projections are
unrounded total roots, assume a fixed 1:4 ratio and unchanged cold tree size.

| Arm | Own-claim schedule | Initial edges/root | Roots at 100k edges | Roots at 200k edges | Roots at 500k edges |
| --- | --- | ---: | ---: | ---: | ---: |
| A2 | full/2/2/... | 260 | 384 | 768 | 1,920 |
| A4 | full/4/2/... | 418 | 239 | 479 | 1,196 |
| A8 | full/8/2/... | 707 | 141 | 283 | 707 |
| B4 | full/4/4/... | 793 | 126 | 252 | 630 |
| B84 | full/8/4/... | 1,345 | 74 | 149 | 372 |
| B8 | full/8/8/... | 3,002 | 33 | 67 | 167 |
| C12 | full/12/6/2/... | 1,716 | 58 | 117 | 291 |
| C20 | full/20/10/2/... | 3,301 | 30 | 61 | 151 |
| C30 | full/30/15/2/... | 5,208 | 19 | 38 | 96 |

## Interpretation

- The schedules cover about a **20-fold initial tree-breadth range**. A8 and
  B4 are relatively close in total breadth but allocate it differently, so
  retaining both can test placement rather than just volume.
- At 100k edges, the broadest protocols imply only about **19–33 total roots**,
  or approximately 4–7 player-1 roots. This is a coverage warning, not proof
  that those protocols cannot learn. Actual root rounding must be explicit.
- 200k still leaves the broadest initial cases with few roots. 500k makes the
  cold coverage comparison less extreme, but costs more traversal work.
- A2 at 100k and most narrow protocols at 500k project beyond the tested
  80-root cases. Their timing and memory at the projected counts have **not**
  been validated by this calibration.
- These are initial tree sizes. Earlier E runs shrank markedly during learning,
  so the same edge target can permit many more roots later. Root control must
  keep measuring rather than freeze these projections.
- No policy quality, preferred LR, optimal expansion allocation or late-stage
  fitting requirement can be inferred from this frozen calibration.

## Dashboard and reproduction

**Dashboard: http://127.0.0.1:18783/**. It refreshes data in place and shows:

The top section is ready for the proposed 18-arm, 1,000-iteration screen,
which has **not been launched**. Its six live log–log panels show total roots,
player-1 roots, player-2 roots, own-claim edges per iteration, edges/root, and
traversal/online-fitting seconds, all against iteration. A selector separates
the two regret LRs; shared colours identify expansion schedules and dashed
lines identify 3e-4. Every iteration contributes to the lines. Online fitting
means regret plus online strategy fitting, not Q fitting or O4.

The monitor reads `<training-root>/<schedule>_L1/training.jsonl` and
`<training-root>/<schedule>_L3/training.jsonl`, using the existing runner's
`iteration`, `roots_by_player`, `action_sampling.sampled_claim_edges` and
`timing` fields. Having logs is not proof that a worker is currently alive.

The completed calibration section below shows:

1. Realized own-claim edges/root versus tested roots.
2. Traversal/temporary fitting seconds versus tested roots.
3. Projected roots/update at 100k, 200k and 500k edge targets.
4. Achieved own-claim edges versus tested roots.

All axes are logarithmic. Bars show sampling-seed ranges, **not** confidence
intervals. The x-axis is tested roots or projected edge budget, not training
iteration. The dashboard does not imply that policies are learning.

The tunnel was opened automatically. To reopen it, run:

```powershell
.\scripts\tunnel_cfr_plus_69_lr_screen.ps1 -SshHost 175.155.64.241 -SshPort 19239 -LocalPort 18783 -RemotePort 18783
```

[Complete local calibration data](../../data/cfr69_small_budget_calibration_20261014.json).
Runner: `scripts/calibrate_cfr69_allocation.py`; monitor:
`scripts/monitor_cfr69_allocation_calibration.py`. Ten calibration/dashboard
checks passed, and the live dashboard returned HTTP 200. The existing 18782
dashboard and evaluator were not restarted. No long runs have been launched.

### Follow-up screen

The [18-arm allocation/LR screen](2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md)
uses O4 every 500 iterations and continues indefinitely rather than stopping
at 1,000. Its results appear in the top section of the same dashboard. The
description below records the original cadence discussion, not a training cap.

### Original averaging proposal

Keep the six cheap online strategy-fit steps per iteration. Use the same O4
refit recipe at iteration 1,000 for every arm; fit on an immutable reservoir
snapshot and send the resulting policies to the evaluator. This gives a
comparable final measurement without making frequent O4 refits dominate a
short training screen. If intermediate quality curves are important, add O4
at iteration 500 for all arms too. Two points are useful checks, not enough
to establish an asymptotic scaling law. A fixed 15-minute cadence can miss
most or all of a fast 1,000-iteration run, so iteration milestones are more
appropriate here. Record O4 cost separately from training, but include it in
the total experiment resource cost. Actual full-screen iteration/O4 timings
still need measurement; the tiny calibration is not a runtime forecast.
