# 69 claims: the overnight floor, what is limiting it, and what to try next

**Status:** analysis, 18 October 2026, from the evaluator VM's **10:56 UTC**
scores and the trainer's `training.jsonl` files. No training was started or
changed. Builds on the [plateau-fork results](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md),
Codex's [current versus historical average test](2026-10-18_01-28-00_69_claim_current_recent_vs_historical_average.md)
and [plateau diagnosis](../../explainers/69_claim_plateau_diagnosis_and_next_tests.md).

**In brief:**
- **D8M has been flat for about 30B edges.** Its window from 78–82B is level
  with its window from 53–57B: +0.0012 [−0.0002, +0.0026]. In between it rose
  by 0.0038 at 63–67B and came back. That is about 3,700 updates, as many as
  D2M's flat stretch that later broke, but four times the edges and about five
  hours of wall clock.
- **Against J, D8M's best snapshot barely improves on D4M.** D8M at
  iteration 42,752 (58B total edges, depth-one 0.0839, the best of the run)
  wins **53.43%** [53.39, 53.47] against J, against 53.41% for D4M at 39B
  total: +0.02 [−0.04, +0.08]. Its 0.0073 depth-one lead would have predicted
  about +0.07. So the gain from 39B to 58B is uncertain even at D8M's best,
  and the floor may start earlier than the depth-one curve suggests.
- **None of the three forks helps.** W16 (wider trees) is level with D8M. F480
  (four times the regret steps) is level per edge and costs 1.65 times as much.
  L6 (LR 6e-4) is **worse**: +0.0016 [+0.0010, +0.0022] over 18 matched
  snapshots, and +0.003 over the latest five.
- **The current policy is poor; the average does the work.** Codex's test at
  iteration 43,520: the regret network's current policy scores **0.139**, a mix of five
  recent current policies 0.137, and the published average 0.084.
- **Each regret update ends further from its own targets than it started.** In
  every arm the L1 error after an update exceeds the gap before it (`e/n`
  1.04–1.22), and it creeps up through training. The arms rank the same way
  on `e/n` and on score: L6 worst, F480 best, D8M and W16 between.
- **Reading:** the regret network can no longer absorb the per-update
  increments, which are about 1% of the regret scale, without adding as much
  noise. Larger updates helped until 4M because they cut sampling noise; the
  limit is now the fit itself. This is the mechanism set out in
  [why more compute stops helping](../../explainers/why_more_compute_does_not_help.md),
  and it is what the 18- and 30-claim fixes addressed.
- **Next:** pause L6 and W16. Fork D8M with **LR 1e-4**, and separately with
  the existing **`aggregate_then_clip_on_read`** target mode. Both are one
  setting each. Meanwhile, run three offline diagnostics: the current policy
  at the saved source checkpoints, the strategy reservoir's effective size
  with half-reservoir O4 refits, and Codex's frozen regret-fit audit.

![Main line and the D8M forks](../../figures/cfr69_plateau_main_line.png)

## 1. What happened overnight

**D8M, five-snapshot windows** (per-game means, paired on the same games;
negative is better):

| Window | Change from the window before [95% interval] |
| --- | ---: |
| 58–62B | −0.0003 [−0.0010, +0.0003] |
| 63–67B | **+0.0038** [+0.0031, +0.0046] |
| 68–72B | −0.0026 [−0.0032, −0.0020] |
| 73–77B | +0.0003 [−0.0003, +0.0008] |
| 78–82B | +0.0001 [−0.0006, +0.0008] |
| **78–82B against 53–57B** | **+0.0012** [−0.0002, +0.0026] |

W16 shows the same shape: +0.0023 [+0.0017, +0.0030] at 63–67B, then small
falls. Over 78–82B against 53–57B it is +0.0009 [−0.0001, +0.0020]. Over all
20 matched snapshots from 63B, W16 − D8M is −0.0004 [−0.0017, +0.0009].

**The rise at 63–67B is not an artefact that I can find.** The core
algorithm files on the trainer last changed on 15 October. The runner changed
at 01:38 to add Codex's current-policy observer, which exports a policy inside
`torch.random.fork_rng` and changes no training state. Every 128-iteration
block already resumes from a checkpoint, so restarts are routine. W16 rose in
the same window without an observer. It is most likely real movement shared
through the common history, but it is unexplained.

**L6 against D8M, matched iterations** (L6 resumes D8M at 43,648, 65.2B):

| Window | L6 − D8M [95% interval] |
| --- | ---: |
| 66–70B | +0.0005 [+0.0001, +0.0009] |
| 72–76B | +0.0005 [−0.0001, +0.0011] |
| 77–81B | +0.0027 [+0.0018, +0.0037] |
| 79–84B | +0.0030 [+0.0022, +0.0039] |
| All 18 snapshots | **+0.0016** [+0.0010, +0.0022] |

At 1M edges per update a higher LR helped (D10 beat D). At 8M and late in
training it hurts. The regime has changed.

### Against J

D8M's best depth-one snapshot is iteration 42,752 (58.0B total edges, 0.0839).
On the same games it beats 43,008 and 43,136 by 0.0013 and 0.0015, and 42,368 by
0.0011 [0.0002, 0.0019]; against 42,624 the interval just reaches zero
(−0.0008 [−0.0017, +0.0000]). It beats D4M at 42,250, the previous best against J, by 0.0073
[0.0059, 0.0086].

| Policy | Total edges | Depth-one | Against J | As first | As second |
| --- | ---: | ---: | ---: | ---: | ---: |
| D4M, 42,250 | 39B | 0.091 | 53.41% [53.37, 53.46] | 53.27% | 53.55% |
| D8M, 42,752 | 58B | 0.084 | **53.43%** [53.39, 53.47] | 53.39% | 53.48% |

The difference is +0.02 [−0.04, +0.08], treating the matches as independent.
Two cautions apply. The snapshot was the lowest of about nine, so part of its
depth-one lead is O4 refit luck (about ±0.001 per snapshot). And a fixed
opponent need not reward every reduction in exploitability. Still, up to
39B, every depth-one gain showed up against J at about 0.1 points per 0.01.
This one did not. Before calling a later gain real, check it against J.

## 2. The fit no longer makes net progress

`regret_fit_metrics` per update, averaged over 5B bins. `n` is the L1 gap
between the targets and the network's prediction before the update, `m` how
far the prediction moved, and `e` the gap after. All are relative to the
target scale; the two numbers are player 1 / player 2.

| Arm | Edges | `e/n` | `m/n` | `n` (share of target scale) |
| --- | --- | ---: | ---: | ---: |
| D8M | 40–45B | 1.052 / 1.099 | 0.40 / 0.43 | 1.05% / 1.01% |
| D8M | 80–85B | 1.062 / 1.115 | 0.40 / 0.45 | 1.03% / 0.97% |
| W16 | 80–85B | 1.074 / 1.120 | 0.44 / 0.47 | 0.94% / 1.00% |
| F480 | 60–65B | **1.042 / 1.110** | 0.45 / 0.49 | 1.06% / 0.97% |
| L6 | 80–85B | **1.137 / 1.223** | 0.55 / 0.64 | 1.04% / 1.03% |

- If an update moved predictions only toward the targets, `e` would be about
  `n − m`, around 0.6`n`. Instead `e` is about 1.06`n`. The movement is mostly
  in directions that do not reduce the error on the targets it was fitted to.
- A higher LR moves predictions further and adds more error (L6). More steps
  at the same LR adds a little less error (F480). The order matches the
  scores.
- `e/n` has risen steadily since D, and with every increase in update size
  (Codex's [overlapping fit histories](../../figures/cfr69_overlapping_regret_fit.png)).
- **Caveat** (Codex): the optimizer minimizes per-row squared error, while
  `e/n` sums absolute errors weighted by visits. An `e/n` above one does not
  prove that the training loss got worse. It may mean that squared error is
  fitting a few large residuals at the expense of many small ones, which is
  itself a concern (section 4.3).

## 3. Why this looks like the limit of the current update

The network stores **cumulative** regret and is retrained each update toward
its own previous output plus a sampled increment. Three facts now line up:

1. **The increment is small and not shrinking.** Each update asks for about a
   1% change in the regret scale, in every arm and at every point since 40B.
2. **The fit adds error of about that size.** Since the next target is built
   on the network's own output, that error is carried forward, not averaged
   away. The regret-matching policy then reflects accumulated fit noise as
   much as regret. That is why the current policy scores 0.135–0.139, no
   better than the average at the A2 fork point.
3. **Averaging is what removes the noise**, at a rate set by history. The
   average improves only while new iterates are, on average, better than the
   history it already holds.

Larger updates helped from 200k to 4M because each update's increment carried
less sampling noise. Above 4M the gain stopped (D8M equalled D4M per edge, and
W16 equals D8M). The binding error is now the fit's, not the sample's.

### 3.1 What earlier experiments say, by analogy

| Earlier result | What it suggests here |
| --- | --- |
| **18 claims: an LR drop to 1e-4 helped late** (about 0.024 to 0.014), and the final recipe decayed the regret LR to a 1e-4 floor (0.000826 exact) | Smaller per-update fit noise lowers the level the run settles at. We have held 3e-4 since the A2 fork. |
| **30 claims: holding regret LR at 1e-4** from 210 minutes beat the decaying schedule (0.0172 exact); 5e-5 gave no further clear gain | 1e-4 is the late LR that worked at the previous scale. |
| **69 claims: L and DL (LR 1e-4) did not help at the 0.13 shelf** | That was at 200k–1M edges per update, where per-update signal was the bottleneck (D10 at 1e-3 helped then). L6 now shows the opposite regime. |
| **18 claims: aggregate-then-clip beat clip on read** (1.2–1.4×) because 86% of rows were in groups of 10+ identical information sets | At 69 claims D8M has about 1.5 visits per information set, and at least half are visited once. In that regime aggregation does nothing, and clipping single noisy targets biases near-zero regrets upward ([aggregation and clip on read](../../explainers/aggregation_and_clip_on_read.md), section 4). The hybrid mode exists and validates for 69 claims, but has never run at 30 or 69. |
| **69 claims: unit regret weights** were our biggest gain, after finding that 3% of rows carried the loss | The strategy reservoir that defines the published average had **2–3% effective size** at the A2 fork (about 200k of 8M rows per player). Now that the average does most of the work, its estimation error may matter more than it did at 0.13. |
| **30 claims: a wider regret network** (W2048 against W512) helped a lot | Capacity is a candidate if a frozen fit shows held-out error falling with width. It is a costlier change, so test it after the cheap ones. |
| **18 claims: discounted CFR variants** were within 9% of linear CFR+ with exact averages | Changing the regret discounting is unlikely to be the lever. |

## 4. What to try

All forks start from D8M's latest checkpoint, with D8M continuing unchanged
as the control. Score every 1B, compare paired windows, and judge at 5–10B
and per wall-clock minute, not on single snapshots.

### 4.1 Free up the GPU

- **Pause L6.** It is worse, and the gap is widening.
- **Pause W16.** It matches D8M and adds nothing to learn from.
- F480 is already paused. Keep all checkpoints.

### 4.2 Two forks that change one setting each

| Fork | Change | Why | Expected if right |
| --- | --- | --- | --- |
| **L1** | Regret LR 3e-4 → **1e-4** | L6 shows the high-LR side hurts now; 1e-4 was the late LR at 18 and 30 claims | `e/n` falls toward 1 and the score starts falling again within 5–10B. If the score stalls with lower `e/n`, the fit was not the limit. |
| **H** | `aggregate_then_clip_on_read` (already plain MSE at 69) | Single-visit information sets clip each noisy target, which biases bad actions' regrets upward | The current policy improves, then the average follows. Watch for a regret-scale shift at the switch, since stored targets can now be negative. |

If L1 helps, a per-update cosine (3e-4 to about 1e-5 over the 120 steps) is
the next refinement. It keeps early learning and removes end-of-fit noise.

### 4.3 Offline diagnostics while the forks run

1. **Current policy along the lineage.** Export and score the regret-matched
   current policy from the saved source checkpoints: D 33,000, D2M 35,000 and
   36,500, D4M 38,500, D8M 40,576 and 43,648. If it improved from the A2 fork
   to 43,648, the learner is still learning and the average lags. If it has
   been near 0.135 throughout, all the gains came from averaging, and the
   regret update is the thing to fix.
2. **Is the published average limited by its reservoir?** Recompute the
   strategy reservoir's effective size at D8M's latest checkpoint. Refit O4
   on each of two disjoint 4M-row halves, and score them against the
   full-reservoir fit. If the halves are worse by more than about 0.002, the
   reservoir's size or weight concentration is a real limit. Then try a
   larger reservoir (the trainer has about 110 GB of free RAM) or lower weight
   variance.
3. **Codex's frozen regret-fit audit**, with two additions. As proposed:
   batch 4,096 against 16,384, 120 against 480 steps, and an independent
   audit dataset. Add LR 1e-4 and a Huber loss, and record the share of
   squared error in the largest 1% of residuals. This separates optimizer
   noise from label tails. Section 2 suggests squared error may be chasing
   a few large `1/p`-corrected residuals.

### 4.4 If those fail

- **Remove the self-reference.** Regress the network on a reservoir of
  instantaneous regrets (Deep CFR with linear weighting) instead of on its own
  previous output plus an increment. Fit error then stops compounding. This
  is a larger change; our older Deep CFR result predates most of the current
  recipe.
- **A wider or deeper regret network**, if the frozen audit shows held-out
  error falling with capacity.

**What not to do:** another update-size step, more fixed-LR steps, or a
higher LR. Each has now been tested at this stage and none moved the floor.

## Data

- Scores, paired differences (including all windows above) and recipes:
  [`cfr69_plateau_forks_20261016.json`](../../data/cfr69_plateau_forks_20261016.json),
  fetched 18 October 10:56 UTC.
- Fit metrics: the `regret_fit_metrics` fields of
  `artifacts/cfr69_plateau_forks_20261016/{D8M,D8M_W16,D8M_F480,D8M_L6}/training.jsonl`
  on the trainer, binned by 5B of cumulative sampled edges and pooled
  (sums of `e` and `m` over sums of `n`).
- Figure: `python scripts/plot_cfr69_plateau_main_line.py`.
