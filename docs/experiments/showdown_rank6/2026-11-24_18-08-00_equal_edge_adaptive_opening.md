# Adaptive opening versus uniform four-ply at equal edges

## Question

Does selective depth beat uniform coverage when the opening has the same
number of edges? Reuse saved C2 as the reference; build and score only one
new adaptive policy. The preceding 256k allocation evaluation is paused in
memory and its results are preserved.

| Policy | Starting tree | Added edges | Final edge budget |
|---|---:|---:|---:|
| C2, saved | Uniform four-ply | 0 | 1,024,235 |
| New adaptive opening | Uniform two-ply, 2,552 edges | 1,021,683 | 1,024,235 |

The adaptive policy can retain two-ply frontiers and expand selected branches
to four, six or eight plies. Whole two-ply expansion units may leave a few
edges unused; record the actual count. Equal edge count does not guarantee
equal runtime. C2's saved construction took 41.05 minutes.

## Fixed recipe

- Allocation: 50% ordinary reach, 25% P1 unilateral-response reach, 25% P2
  unilateral-response reach. Quotas count edges; deduplicate overlapping picks
  and pool unused quota. **No cost adjustment and no additive exploration floor.**
- Sixteen growth stages, sixteen selection CFR+ updates per stage. Preserve
  real-action regrets across expansion, reset strategy averages.
- Final fixed tree: **4,096 CFR+ updates**, linear own-reach average policy.
- Frozen projected M and explicit CALL/M frontier choices, unchanged from C2.
- Commit to the saved plan through covered decisions. At its frontier use the
  existing reference-policy gadget and later solver: 512 updates, 4,096 extra
  edges. No additional intermediate re-solving.
- Log per-hand opening probabilities, deal-weighted category percentages and
  entropy every 128 final updates. Separate current iterate from played average.
  Growth-stage summaries are stored separately.

This compares two tree-construction recipes. C2 has no growth stages; the
adaptive policy additionally uses 256 preliminary selection updates. Hold
the final 4,096-update solve and later play fixed, and report total time too.

## Evaluation

**Update, 24 November 21:42 UTC:** C2 now also receives additional evaluation.
Its opening remains frozen; the earlier instruction to keep its score at192
is superseded by the user's request below.

Use the same actual-policy D1 scorer, control variates and seed schedule as C2.
Score 64, then 128, then 192 public trajectories **per seat**. Integrate compatible
private hands. Reuse every scored trajectory and the built opening. Display
both win rates and `100 - P1 win% - P2 win%`, with 95% sampling intervals.
The metric measures performance against this D1 attacker, not exact exploitability.

Saved C2: 192 trajectories/seat, P1 **49.980% [49.058, 50.901]**, P2
**49.661% [48.895, 50.426]**, gap **0.359 pp [-0.839, 1.557]**.
Neither C2's solve nor its evaluation is rerun. Its opening-manifest hash is
recorded and checked after the experiment.

## Implementation and validation

`run_pbs_equal_edge_allocation.py` configures the existing, validated allocation
builder and scorer in a separate artifact directory. Old solver files and
frozen 256k policy identities remain unchanged. Run the existing 24 CPU/CUDA
checks, then one full-budget eight-update memory/save-reload smoke before
starting production. Keep rolling checkpoints and completed scores.

Artifacts: `artifacts/pbs_sog_learning_lab_20261121/equal_edge_allocation_20261124`.
Dashboard: **http://localhost:18813**, separate equal-edge comparison panel.
After the new policy reaches 192 trajectories per seat, finish the suspended
256k cost-adjusted policy's initial 192, then evaluate indefinitely in this order:

1. 256k 50/25/25 allocation.
2. 256k 50/25/25 allocation with square-root cost adjustment.
3. Adaptive 1,024,235-edge opening.

Each visit adds **64 trajectories per seat**, giving 256, 320, 384, and so on.
Reuse every saved opening and scored trajectory. A persistent evaluator keeps
loaded plans and bounded later-search caches across visits. C2 remains a fixed
192-per-seat reference. This supersedes the finite owners' automatic return to
older evaluation jobs; those unrelated jobs remain paused. The current opening
construction continues in its original worker through the scheduler handover.

Coordinator: `scripts/queue_pbs_allocation_precision.py`. Its schedule and
takeover receipts are saved alongside the equal-edge artifacts. It resumes an
interrupted 64-per-seat batch from atomic trajectory records.
The previously cancelled C2/C4 optimized attacker remains cancelled.

## Execution log

18:06 UTC: paused allocation owner309360 and scorer309646 in memory; all
other historical evaluators were already paused. GPU had about 6 GiB allocated
across suspended jobs and disk had about 41 GiB free. No files deleted.

18:14 UTC: **production verified running**, owner311027 / worker311262 on
VM61054688 (RTX5090). The new opening was at growth stage 7/16; GPU utilization
was 100%. All 24 CPU/CUDA checks passed. Full-size smoke completed successfully:

| Check | Result |
|---|---:|
| Actual final edge count | **1,024,235**, exactly matching C2 |
| Growth plus eight final updates | 240.96 seconds |
| Allocation calculation time, all sixteen stages | 28.72 seconds |
| Frontier depths | 2, 4, 6, 8 |
| Saved strategy reload | Bitwise identical |
| Reference consistency | Same M hash, underlying solver hashes and averaging rule as C2 |

The production manifest confirms 4,096 final updates and the agreed 50/25/25
allocation with no cost adjustment. Browser validation passed: the saved C2
row, live stage, category selector, current-iterate overlay, labelled axes and
zoom all work. The old allocation evaluation remains paused in memory and
will resume after the new policy reaches 192 trajectories per seat.

Smoke timings are not full-solve timings. C2's approximately 41-minute solve
is the reference for the forthcoming production timing; different tree shape
and growth overhead can change actual runtime. No new playing-strength result
is available yet.

18:25 UTC: user requested indefinite precision scoring. Owner311519 now adopts
the same opening worker311262, verified advancing at640/4096 with100% GPU use.
The two finite scheduler processes were retired so neither can automatically
resume unrelated jobs. Their GPU workers were preserved: the new opening keeps
running and the prior allocation scorer remains paused at174/seat for the cost
variant. The new coordinator finishes both initial192-per-seat panels, then
rotates the three policies in64-per-seat increments indefinitely. Schedule and
interrupted-batch tests passed locally and remotely; frozen metadata/C2 checks
passed. No openings were rebuilt and no scores or artifacts were removed.


### 2026-11-24T19:14:35Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 64 | 50.478% [48.777, 52.178] | 48.016% [46.639, 49.392] | 1.507 pp [-0.681, 3.694] |


### 2026-11-24T19:24:05Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 128 | 50.256% [48.936, 51.576] | 48.251% [47.254, 49.248] | 1.493 pp [-0.161, 3.148] |


### 2026-11-24T19:33:27Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 192 | 50.700% [49.612, 51.788] | 48.823% [47.966, 49.680] | 0.477 pp [-0.908, 1.862] |


### 2026-11-24T20:17:36Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 256 | 50.476% [49.556, 51.395] | 48.889% [48.176, 49.602] | 0.636 pp [-0.528, 1.799] |


### 2026-11-24T20:46:32Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 320 | 50.036% [49.169, 50.903] | 48.947% [48.308, 49.586] | 1.017 pp [-0.060, 2.094] |


### 2026-11-24T21:10:51Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 384 | 50.078% [49.311, 50.845] | 49.052% [48.470, 49.633] | 0.871 pp [-0.092, 1.833] |


### 2026-11-24T21:34:04Z — adaptive_equal_c2

| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |
|---:|---:|---:|---:|
| 448 | 50.232% [49.546, 50.917] | 48.978% [48.455, 49.501] | 0.790 pp [-0.072, 1.653] |

## C2 precision extension — 24 November, 21:42 UTC

The user requested more C2 evaluation to distinguish uniform coverage from
adaptive depth. Bring saved C2 from192 to**512 trajectories per seat** first,
then continue indefinitely in64-per-seat increments across **C2, the equal-edge
adaptive opening, 256k deviation, and256k cost-adjusted deviation**. Reuse all
openings and existing scores. No additional policy training is performed.

At the decision point, the full available estimates were:

| Policy | Samples/seat | P1 win vs own D1 | P2 win vs own D1 | Gap, pp [95% CI] |
|---|---:|---:|---:|---:|
| Saved C2 | 192 | 49.980% [49.058,50.901] | 49.661% [48.895,50.426] | 0.359 [-0.839,1.557] |
| Equal-edge adaptive | 448 | 50.232% [49.546,50.917] | 48.978% [48.455,49.501] | 0.790 [-0.072,1.653] |

The point-estimate gap difference is0.431pp, but the unequal sample counts are
important. On the **first192 matching seeds per seat**, adaptive's P1 win rate
is0.720pp higher and its P2 win rate is0.838pp lower. The paired gap difference
(adaptive minus C2) is**+0.118pp [−1.674,1.909]**. Each policy faces its own
attacker; this is a comparison of own-D1 scores, not a head-to-head match.
These samples do not establish that either policy is stronger. Matching seeds
does not guarantee lower variance when the policies induce different paths.

If a deficit persists, an important possible explanation is coverage: uniform
four-ply covers every legal branch through four actions, while adaptive depth
keeps some branches at two actions and spends the saved edges at six/eight.
Its expansion ranking uses the current truncated game's reach/deviation
estimates. Those estimates can undervalue replies whose importance appears
only after expansion. Equal edge count therefore does not imply dominance.
This is a hypothesis; the current scores do not identify the cause.

Owner313471/worker313571 verified scoring C2 at199/512perseat. The scorer was
reloaded once to add C2, retaining every atomic completed trajectory. A short
file-lock conflict during CUDA process teardown was handled by the automatic
retry; the shutdown helper now waits for process exit before relaunching.
Four schedule/teardown checks pass. The dashboard uses live C2 results and
updates the common-seed comparison after every completed evaluation batch.
# Queue focus update — 24 November 22:37 UTC

At the user's request, indefinite evaluation now includes **only C2 uniform
four-ply and adaptive_equal_c2**. Both had512 completed trajectories per seat
at the switch. C2 was verified advancing at528/576; subsequent visits add64
per seat to the less-scored candidate. All openings and completed scores are
reused. The deviation and deviation_cost arms are excluded from further work.
Five scheduling/teardown tests passed, frozen policy identities were verified,
and dashboard18813 exposes the updated order. No new policy construction or
small-game experiment was launched.
