# P2 three-claim meta loop after M10

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

**23 October 2026.** The existing 5090 instance `55757575` has an armed handoff
from M10 to a separate P2 experiment. The live page is
<http://127.0.0.1:18790/> while the local SSH tunnel is running; the original
M-series page remains at <http://127.0.0.1:18789/>. Remote output is under
`artifacts/cfr69_p2_nested_meta_20261023/`. The machine is left running.

## Restricted game

The cut remains after the first three claims `(c,r,a)`. Before that cut,
external-sampling CFR+ updates P1's opening and first response and P2's first
reply. At the cut P1 privately selects a continuation policy by its own hand
and public history. P2 follows B from its second decision onward. The P1 menu
starts with B, J, and always Call; each later round adds a fresh, receding
full-game P1 depth-one responder to the preceding P2 policy. P1's early
decisions are re-solved each round, so its best response can change the opening
and steer into different public histories.

The existing complete `leaf_table_bj_16/values.npy` supplies the B/B P1 payoff
column. `build_cfr69_p2_leaf_table.py` adds J/B rollouts and an **exact**
always-Call/B column for every three-claim history and compatible hand pair.
The exact column integrates P2's B Call probability and every legal raise; P1
calls each raise. Those 52,394 × 14,160 values per option are reused in all
later rounds. A new P1 responder policy needs one new column; earlier columns
are never recomputed. The P1 menu is hidden from P2, and the responder computes
its P2-hand posterior using the saved P2 first-reply probabilities.

The playable P2 output is `solve_qXX/snapshot_NNNNN/p2_first.npy`; its later
P2 behavior is B. The P1 strategy learned inside the restricted game is an
adversary used for training, not part of this exported P2 policy.
There is no root gadget in this opening solve. Its protection is the explicit
P1 opponent menu and subsequent fresh-responder evaluation; neither makes it
formally safe against every P1 strategy when the continuation values are noisy.

## Schedule and evaluation

The handoff waits for M10 `snapshot_06000/complete.json`, retires the former
open-ended launcher, finishes M10's sweep and final evaluation with
`start_cfr69_nested_meta_continuous.sh 10 10`, then starts the P2 loop. This
prevents M11 from occupying the same GPU. The separate loop now uses **2,000
CFR+ updates for every Q round**, including Q02; batch size is 32,768, with
two microbatches per update for the first 1,000 updates and three for the next
1,000. Snapshots are saved every 200 updates; the final snapshot supplies the next P1
responder. A 4 GiB free-disk gate prevents another round from starting if the
existing VM lacks space. No artifacts are deleted automatically.

Each round scores every 200-update snapshot against its own fresh P1 depth-one
responder: 8,192 games per intermediate snapshot and 65,536 for the final
snapshot, with sampling intervals. The original 4,096-game final evaluation
remains for comparability. It also uses 8,192 matched deals to
compare P2's first-reply table plus B suffix against P2=B when P1 is B, J, or
M10+B. Lower P1 win is better for P2. The historical B P2-side fresh-D1
baseline was roughly 53.9% P1 wins, but independent evaluations are not paired
with that historical result. The evaluations use the **exported whole policy**,
not the training leaf table.

## Q01 result and dashboard reading

Q01 used the starting P1 continuation menu **B, J, always Call**, so it needed
no generated depth-one responder column. Its 2,000 CFR+ updates covered
163,840,000 sampled roots and took 464 seconds of update compute. Loading,
exporting, and checkpoints brought the solver wall time to 572 seconds
(9m32s). The final fresh-responder and fixed-opponent evaluations brought the
round to 603 seconds (10m03s), excluding the one-time starting-table build.
Ten P2 first-reply snapshots were saved, one every 200 updates. Initially only
the final snapshot was evaluated in whole games. The 23 October follow-up scores
all ten against their own fresh depth-one responder. The dashboard separates
that performance curve from the CFR+ compute-time curve.

| P1 opponent | P2=B: P1 win | P2=Q01: P1 win |
| --- | ---: | ---: |
| B | 49.24% | 49.39% |
| J | 45.98% | 46.38% |
| M10+B | 50.17% | 50.19% |
| Fresh P1 depth-one responder | historical ~53.9% | 52.36% [51.05%, 53.68%] |

The fixed-opponent differences have wide paired intervals that include zero.
The fresh-responder B number is historical and was not measured on Q01's deals.
Q02 first builds a new full P1 depth-one responder value column against Q01;
the dashboard's column numerator counts checkpointed public histories, not
responders or CFR+ iterations. All 52,394 public histories are scheduled, with
16 rollouts per compatible hand pair and eight workers. Each worker reports only
after every five histories, so the count may stay flat while the GPU is busy.

## Checks and operational limits

The new source compiled on laptop and VM. A two-history J/B and Call/B table
finished on the 5090. The P1 responder policy with B first-reply inputs matched
the existing B depth-one responder on 126 hand choices and 32 sampled suffix
rollouts. The exact Call/B formula matched direct action enumeration on 32
compatible hand pairs. A one-history, one-replicate P1 responder-column smoke
completed in 85 seconds for the very early `(0,1,2)` root; full-column cost is
still uncertain and may be dominated by early roots. The dashboard and per
worker progress files expose this cost as Q02 begins.
Two other one-replicate roots took approximately 9 seconds and 0.6 seconds,
showing why a single early-root timing cannot predict the full-column runtime.

The fixed-opponent evaluator was checked with a saved P2 first-reply table that
exactly reproduces B: it produced zero paired difference against B for each of
P1=B, J, and M10 on 64 matched deals. The fresh P1 depth-one scorer gave the
same B and saved-table result to floating-point precision on 64 games.

## 23 October performance correction

Q02 was paused after **200/52,394** public histories had been saved in roughly
44 minutes. It resumed from those eight workers' durable checkpoints. Its
initial roots are disproportionately expensive: a one-worker, 16-rollout timing
sample took 94.9 seconds at public index 0, then 2.2, 0.9, 2.3, 1.4, and 0.6
seconds at indices 100, 1,000, 10,000, 30,000, and 50,000. Thus extrapolating
the first 200 roots linearly over the full table badly overstates the total.

The builder spent much of its time constructing fresh depth-one P1 choices,
including B policy probabilities for all possible P2 hands after each P1 raise.
One index-0, one-rollout root evaluated about **22 million** B network rows and
spent 14.4 of 25.6 seconds in probability prefetch. Increasing the prefetch
batch from 32 to 256 cut GPU calls from 5,702 to 867 but took 27.1 seconds on
the complete root; the GPU work and data movement remained. Raising the history
cache from 8,000 to 50,000 likewise took 28.4 seconds, with almost the same
number of network rows. Precomputing every possible first P1 response took
32.8 seconds because most possible P2 raises were never visited. These changes
were therefore not applied to the resumed table. All eight workers remain in
use, with 16 rollouts per hand pair.

The **whole-game Q evaluator did have avoidable overhead**: its original path
processed 256 games at a time with Python history loops. The M-series path uses
2,048-game GPU rollout batches. The Q evaluator now uses that engine with a P1
responder and Q's saved first P2 reply. On identical 1,024 sampled games and
draws, its P1 win was 0.503066540 versus 0.503066524 for the original path.
An 8,192-game Q score then took **7.9 seconds**, compared with about **39 seconds**
on the original path. The 65,536-game Q01 final score took 320 seconds before
this correction. Future Q rounds use the faster evaluator for the final policy
and all 200-update checkpoint scores.

`scripts/handoff_cfr69_m10_to_p2.sh` logs to
`artifacts/cfr69_p2_nested_meta_20261023/handoff.log`. The main loop is
`scripts/start_cfr69_p2_nested_meta.sh`; table and solver details live in
`scripts/build_cfr69_p2_leaf_table.py`,
`scripts/build_cfr69_p2_p1_d1_column.py`, and
`scripts/run_cfr69_p2_nested.py`. The dashboard is served by
`scripts/monitor_cfr69_p2_nested_meta.py` and tunneled with
`scripts/tunnel_cfr69_p2_nested_dashboard.ps1`.

The three-claim solve improves P2's first reply and its defense against a
restricted P1 continuation menu. It does not explicitly optimize P2's second
Call/raise action; that remains B. Fresh depth-one evaluation is a diagnostic,
not a Nash exploitability guarantee, and 4,096 games give broad intervals.

## 24 October overnight continuation and main diagnostic

The Q loop resumes at Q03 from the checkpointed D1(Q02) column. Its menu remains
B, J, always Call, and every earlier D1(Qᵢ) column. It keeps the existing
2,000-update CFR+ schedule, saves snapshots every 200 updates, and continues
to Q04, Q05, and later rounds while the disk-space guard permits.

After D1(Qᵢ) has been built for the following round, the runner now optimizes
P1's opening and first response against Qᵢ using **only that saved D1(Qᵢ)
continuation column**. It then plays 524,288 whole games using those optimized
early choices and frozen D1(Qᵢ) at later P1 decisions. This is the main
dashboard graph, from P2's point of view, with 95% game-sampling intervals.
Q01's previously completed 524,288-game replay provides its first point.
Each new score is saved at
`artifacts/cfr69_p2_nested_meta_20261023/evaluation_qXX/optimized_early_d1/metrics.json`;
the restricted optimization and whole-game replay logs sit beside it. A
completed metric is skipped on resume. The next Q solve starts after the
previous Q's optimized-start score is recorded.

This score is a stronger, more relevant attack than the old fresh D1
whole-game opening, but still only measures the particular D1 continuation
and saved-leaf optimization. Its interval does not cover continuation-value
error or stronger attackers. The dashboard retains the old fresh-D1 graph as
a secondary reference.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.


### Hypothesis and completed trajectory

Optimize P2's first decision against an expanding continuation menu, retaining
B at later decisions. The loop reached Q09 and was paused to investigate and
run the two-decision R series. The early performance discussion above predates
the [end-to-end allocation fix](2026-10-24_00-22-22_69_claim_q_end_to_end_optimization.md);
it should not be read as the final implementation's speed.

All entries below are **P2 win percentages**, higher is better. Each optimized
attack reoptimizes P1's early choices against that Q policy, then follows its
own frozen D1(Q) continuation. Its replay uses **524,288 games**. Direct D1
retains the weaker depth-one opening choice; use it as a separate diagnostic.

| Policy | Optimized early + own D1 [95% CI] | Direct own D1 [95% CI] | Direct-D1 games |
|---|---|---|---:|
| Q01 | 41.7883% [41.6788, 41.8978] | 48.2776% [48.1615, 48.3938] | 524,288 |
| Q02 | 41.2156% [41.1045, 41.3267] | 47.3169% [47.2000, 47.4338] | 524,288 |
| Q03 | 43.3607% [43.2464, 43.4750] | 47.0488% [46.7152, 47.3824] | 65,536 |
| Q04 | 44.4910% [44.3758, 44.6063] | 46.9903% [46.6583, 47.3223] | 65,536 |
| Q05 | 44.7694% [44.6541, 44.8847] | 46.5047% [46.1718, 46.8375] | 65,536 |
| Q06 | 45.0317% [44.9156, 45.1478] | 46.6016% [46.2711, 46.9322] | 65,536 |
| Q07 | 45.1594% [45.0430, 45.2759] | 46.3396% [46.0100, 46.6691] | 65,536 |
| Q08 | 45.2109% [45.0943, 45.3276] | 46.3617% [46.0328, 46.6906] | 65,536 |
| Q09 | Not completed in saved metrics | 46.4420% [46.1133, 46.7707] | 65,536 |

Q09 has a published final policy and direct-D1 score, but no completed
optimized-early score in the files retrieved for this audit. Do not infer its
main diagnostic from continuation construction progress.

### Interpretation

Q02 initially regressed, then menu expansion improved the main diagnostic
from Q01's 41.7883% to Q08's 45.2109%. The late increments are small. This is
evidence of learning against the growing attacker family, not monotonic
improvement each round or exact exploitability convergence. The gap between
direct D1 and optimized early play is why we changed the main diagnostic.

The next hypothesis was that learning only P2's first decision constrained
progress. R therefore learned its first two decisions jointly. The
[matched Q/R panel and component ablations](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md)
provide a fairer common-attacker comparison than comparing separately optimized
attackers alone. Its 32,768-game cross-play scores are a different measurement
from this 524,288-game trajectory.
