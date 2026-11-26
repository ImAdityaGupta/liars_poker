# 5v5 half-mixture learning: overnight review

## Status and scope

Read-only analysis of the [15 November experiment](2026-11-15_04-00-00_5v5_baseline_search_and_residual_learning.md).
The laptop mirror contains three completed learning rounds and one completed
gameplay evaluation. Its last successful update was **09:29 UTC**, during round4
collection. At the review, Vast reports GPU B58333403 as **exited**; neither the
proxy nor direct SSH endpoint is reachable. Consequently these are the latest
**verified saved results**, not a claim that round4 completed or that training
is currently running. The supervisor's saved `learning` state is stale.
The API also reports intended state `stopped` and account balance **$0**, which
is consistent with a credit-related stop; no worker crash is established by
the available logs. Restarting requires restored credit and a live state check.

No new evaluation, training change, instance restart or deletion was made for
this analysis. This separate review remains available even if the automated
mirror subsequently replaces the main experiment Markdown with its remote copy.

![Overnight scores, opening-frontier coverage, fitting and cost](../../figures/pbs_baseline_overnight_20261115.png)

## Playing strength: the first scored policy is weak as P2

All numbers count the candidate's wins against frozen hybrid152k. Intervals are
95% sampling intervals, with exact hidden-hand integration and action controls.
They are not exploitability measurements.

| Policy | P1 win rate | P2 win rate | Public trajectories/seat |
|---|---:|---:|---:|
| Four-ply CALL-only reference | 49.236% [48.923,49.548] | 49.439% [48.994,49.885] | 256 |
| Adaptive CALL with selected opening extensions | 49.391% [49.119,49.662] | 49.387% [48.466,50.309] | 128 |
| Half mixture + correction, learning round1 | **48.417% [47.750,49.084]** | **40.264% [39.314,41.215]** | 128 |
| Learning rounds2–3 | Not evaluated | Not evaluated | — |

Round1's balanced score is44.341% [43.760,44.921]. Its P2 deficit is large;
sampling noise is not a plausible explanation for the difference from the
CALL reference. Raw scores also show the weakness:48.593%/42.029%, with wider
intervals. Controls reduce P1/P2 variance13.33x/8.74x and cost28.9 seconds of
the36.9-minute evaluation. That part of the methodology is useful.

**This comparison does not isolate the effect of learning or the half baseline.**
The CALL reference searches four plies throughout; the learner searches four at
the opening, two in the early/middle continuation, four with13–20 raises left,
and completely to terminal with<=12. It also changes the continuation evaluator.
There is no scored zero-correction half-mixture agent with exactly this schedule.
Therefore “learning destroyed a49.4% policy” would be an unsupported conclusion.

Earlier two-ply half-mixture screens already had poor P2 scores (37.27% without
the correction,39.93% with a frozen-data correction; small samples and different
budgets). The present weakness is consistent with that warning, but the earlier
experiments are not a matched control for this run.

## Learning and data: the aggregate error hides the opening problem

| Round | Ordinary PBS labels | Extra query labels | Of those: ply-four labels | Replay rows | Selected fit step | Protected held-out RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,017 | 159 | **32** | 1,176 | 1,000 | 0.12281 → 0.10636 |
| 2 | 1,021 | 1,122 | **67** | 3,319 | 600 | 0.12677 → 0.10505 |
| 3 | 1,025 | 519 | **165** | 4,863 | 200 | 0.09917 → 0.09776 |

Each round starts4,096 self-play episodes. Episodes terminating inside an already
solved block do not create another block-root label; episodes are not equivalent
to independent training PBSs. The opening is shared and its own value label is
excluded from the leaf network. After three rounds we have **3,063 ordinary plus
1,800 query labels**, not12,288 new leaf labels from the episode count alone.

Capture now retains4,096 actual opening-frontier queries per round, so the
provenance/capture fix works. But only**264 of12,288 captured occurrences (2.15%)**
received stronger query labels. These counts are occurrences, not a deduplicated
count of independent public histories. Only26 held-out opening-frontier rows
are present at round3. Training and validation split whole public histories.

| Opening-frontier query subset after fitting | Round1 | Round2 | Round3 |
|---|---:|---:|---:|
| Training RMSE | 0.01184 | 0.02410 | 0.03968 |
| Held-out RMSE | 0.10496 | 0.11277 | 0.11268 |
| Held-out rows | 4 | 10 | 26 |

The evolving held-out set prevents a clean learning-curve comparison across
rounds. Nevertheless, there is no evidence here of a substantially better
opening-frontier predictor. In round3, fitting improves the overall selected
metric while this subset changes from0.11102 to0.11268. Across all held-out
rows, round3 seat RMSE is0.05660 for P1 and0.12050 for P2; these seat diagnostics
average rows equally and are distinct from the protected weighted selection
metric. The network can fit its training rows considerably better than unseen
ones. More optimizer steps alone are not the obvious first remedy.

## A concrete query-selection weakness

The protected teacher reserves compute50/30/20 across source strata. That is a
compute allocation, not a guarantee about label counts or coverage. Within each
stratum the implementation shuffles `(latest claim, actor)` keys, then labels
**all available chunks from one key before proceeding to the next**. A timed
cutoff can therefore consume an entire allocation on a narrow part of the
query distribution. Uniform/reach examples alternate within a key, but do not
fix the lack of coverage across keys.

This also makes throughput erratic: all159 round1 teacher labels used four-ply
search, while981 of1,122 round2 labels and297 of519 round3 labels used complete
terminal solving. This does not mean terminal labels are useless. It means
larger aggregate label counts can reflect cheaper, different labels rather
than broader coverage of the opening network's difficult inputs.

The time limit is soft by one batch per stratum. Nominal15-minute teacher work
actually took16.5,21.9 and24.3 minutes. The code explains both the overshoot and
how batching/group order can dominate which examples get labelled. This is a
recipe/scheduling weakness; it does not prove that payoffs or saved scores are
incorrect. The prior numerical gates do not test this distributional issue.

## Where the compute went

| Round | Collection | Extra teachers | Fitting | Training total, approximately |
|---|---:|---:|---:|---:|
| 1 | 47.4 min | 16.5 min | 12.9 s | 64.1 min |
| 2 | 48.5 min | 21.9 min | 10.5 s | 70.6 min |
| 3 | 49.0 min | 24.3 min | 7.5 s | 73.5 min |

Completed training totals3.47 hours; evaluation adds36.9 minutes, about15.1%
of this accounted time. Fitting totals only31 seconds. Collection/search and
query teachers are the cost, not Adam. The16k fitting allowance was not used:
early stopping attempted1,800/1,400/1,000 steps and restored the best earlier
step. The replay is also far below its200k capacity, so increasing capacity
would have no effect yet.

The evaluation schedule intentionally skipped rounds2–3: it requires four
times the previous evaluation's cost in further training. That threshold is
2.46 training hours; rounds2–3 added2.40. If round4 finishes, it is due for
evaluation. There is not an unreported sequence of worsening game scores.

## What this establishes, and what to do next

1. **The first learned policy is substantially weaker than the cheap CALL
   benchmark as P2.** We should not count lower saved-target error as progress
   in playing strength or assume that more rounds will fix this automatically.
2. **The crucial early supervision is still sparse and uneven despite improved
   capture.** The next data change should select a broad batch of actual queries
   before arranging them for efficient solving, cap work per key, and track
   query-ply coverage and held-out frontier error explicitly. Retain uniform
   and reach-based samples; do not just maximize the number of cheap tail labels.
3. **Before another long run, score the latest saved model and the zero-correction
   half baseline under the exact same search schedule.** That separates learned
   correction quality from the underlying half forecast and the two-ply middle
   game. These are proposed tests; none was launched in this review.
4. **A half baseline can predict saved values well without being a good strategic
   cutoff.** It averages immediate CALL with the acting player's best action
   against a forced CALL. Its optimism is asymmetric at each frontier, and
   the nonacting player's conditional values depend on that assumed action.
   Repeated bootstrapping can inherit a strategic bias. This is a plausible
   explanation worth testing, not a demonstrated cause of the P2 deficit.
5. **Keep the simple CALL solver as a serious benchmark.** The current result
   supports investing in better target coverage and carefully matched depth
   tests, rather than adding architecture complexity or fitting the same tiny
   frontier set for longer.

Evidence: local lightweight mirror `artifacts/pbs_baseline_live_20261115/`,
including `summary.json`, `status.json`, `supervisor.json`; generated compact
totals `overnight_analysis.json`. Plot/analysis code:
`scripts/analyze_pbs_baseline_overnight.py`. Remote snapshots/checkpoints were not
downloaded or modified during this review.

## Authorized follow-up

**12:58 UTC correction:** the watcher was checking the wrong billing field.
Vast's `balance=0` does not mean no prepaid funds: `credit` is now$24.83.
The watcher now checks `credit`. GPU B still cannot start because Vast reports
its hardware unavailable. No new evaluation or teacher timing has run yet.

The subsequent [matched follow-up plan](2026-11-15_12-14-35_5v5_half_mixture_matched_followup.md)
implements the two immediate checks above. Four local tests pass, covering
sampler breadth, RNG preservation, distinct-history counting and exact
zero-correction value parity. GPU policy parity and all timings/scores remain
pending: at12:20 UTC Vast still reports B stopped and balance$0. An eight-hour
local watcher will retry the existing GPU and launch the finite work when
funding, hardware and an idle compute slot permit it; no old learner resumes.
