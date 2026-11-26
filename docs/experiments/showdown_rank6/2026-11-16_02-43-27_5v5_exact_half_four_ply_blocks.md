# 5v5: corrected half-mixture with four-ply middle-game blocks

## Question and fixed policy contract

Does replacing two-ply early/middle blocks with four-ply blocks improve the
corrected, network-free half-mixture policy against hybrid152k?

**Play the entire block.** Draw one pre-update CFR strategy with linear weights
1 through 512. Retain that strategy for both decisions within the four-ply
block, conditioning the matching average-policy beliefs on observed actions.
Resolve only at the block boundary. No intermediate re-solving is tested.

The half-mixture leaves assume 50% immediate CALL and 50% a best action followed
by an opponent CALL. Choose the continuation at average beliefs, then evaluate
that fixed choice using current counterfactual factors. No finite-difference
CFR-AVG extrapolation or neural correction is used.

## Comparison

| Setting | Saved reference | Candidate |
|---|---|---|
| Opening | Four plies, shared solve | Identical |
| Nonterminal early/middle blocks | Two plies with >20 raises left | Four plies |
| Later nonterminal blocks | Four plies | Four plies |
| At most 12 raises left | Complete terminal tree | Identical |
| CFR updates | 512 | 512 |
| Opponent | Frozen hybrid152k | Same |
| Scoring | Exact hand integration + independent action controls | Same |
| Public trajectories | 64 per seat | 64 per seat |

Saved reference: P1 **50.674% [49.911,51.438]**, P2
**50.404% [49.748,51.060]**. These are wins against a fixed opponent, not
exploitability. The depth change also changes how long the block is retained;
we are comparing complete deployed policies, not isolating depth alone.

## Sequence and decision rules

1. Confirm GPU availability and existing paused jobs. Test fixed-policy and
   sampled-policy parity for the four-ply path in both seats, including sparse
   beliefs. Test whole-block deployment on a small game.
2. Sweep batch sizes on real saved PBSs spanning early/middle/late tree sizes,
   including the high side until memory or throughput provides a stopping
   reason. Measure setup separately from repeated updates. Then measure complete
   512-update solves with value extraction for representative saved positions.
3. Use the measured batches for the finite whole-game evaluation. Report
   individual seat scores and 95% public-trajectory intervals, costs and progress.
   Do not silently replace four-ply middle blocks by an easier scope.
4. Save benchmark PBSs/values and encountered evaluation PBSs with provenance.
   These are values of a truncated reference game, not automatically suitable
   targets for future learning. No correction training is part of this test.

## Artifacts

- GPU B58333403, RTX5090. GPU A stays stopped; old learners stay paused.
- Output: `artifacts/pbs_half_four_20261116/`.
- The saved reference is `pbs_call_teacher_20261115/half_exact_eval/`.
- Dashboard: <http://localhost:18810>.
- No deletion, new rental or instance stop is required.

## Work log

- **02:44 UTC:** B confirmed idle and healthy;68GiB free. Existing evaluator
  plays all actions in each retained block. An exact-baseline graph-sharing
  optimization will be checked before using larger batches.

### 02:55:53 UTC

The first sweep stopped after its successful GPU parity gate because the result path was passed as a string rather than a Path. This result-path serialization error was fixed and the sweep restarted; no evaluation trajectories had run. Original failure remains in runner.log.

### 02:57:57 UTC

Single CUDA graph matches the previous two-graph sampled policies, belief policies and values **bit for bit**, in both seats, including sparse ranges.

| Latest claim (1-based) | Batch cap |
|---|---:|
| 21 | 2 |
| 36 | 8 |
| 50 | 128 |

Full 512-update solves, one PBS each, including final value extraction:

| Latest claim | Actor | Setup seconds | Solve seconds |
|---|---:|---:|---:|
| 21 | P1 | 3.38 | 96.00 |
| 36 | P2 | 1.55 | 21.93 |
| 50 | P1 | 1.00 | 5.98 |

Batch sizes are caps: the evaluator uses the actual number of waiting PBSs, with no padding. Saved benchmark values describe truncated games; no learning is launched.


### 2026-11-16T03:51:56Z — dashboard repair

The page was stuck at Loading because an embedded JavaScript newline was not escaped in the deployed server. Replaced it with an explicit character code and added overall scored-trajectory progress. Only the dashboard was restarted; GPU evaluation continued uninterrupted. At 32 trajectories per seat, controlled wins were P1 50.980% [49.882,52.078] and P2 50.185% [49.180,51.189]; these are preliminary.

### 04:02:23 UTC

**Whole-game evaluation complete.** Each percentage is the research policy's win rate against hybrid152k, not exploitability.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---:|---:|
| Saved corrected half, two-ply middle |50.674% [49.911,51.438]|50.404% [49.748,51.060]|
| Corrected half, four-ply blocks |50.565% [49.764,51.366]|50.594% [49.896,51.291]|

64 trajectories/seat;512 CFR updates. Total 64.36min, opening 12.14min, action controls 16.96s. Independent new streams, not paired gains. No neural fitting occurred.

### 04:02:33 UTC

![Individual seat results](../../figures/pbs_half_four_20261116.png)

Independent-run differences (four-ply minus saved two-ply-middle reference):
- P1: -0.109pp, approximate 95% interval [-1.216,+0.997].
- P2: +0.190pp, approximate 95% interval [-0.768,+1.147].

These intervals describe sampling uncertainty for this fixed matchup. Changing block depth also changes how long the selected strategy is retained. A score change does not establish a full-game exploitability change. The saved benchmark values and evaluation PBSs have not been used for learning.
