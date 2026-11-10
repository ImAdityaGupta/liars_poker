# Rho tensor evaluation and high-precision saved-attacker replay

## Purpose

Tighten sampling intervals for rho01–rho07 and historical R06, and examine the
extended rho07 solve through 5,000 CFR+ updates. Reuse saved policies and saved
optimized starts: no new continuation tables or attacker optimization.

The user explicitly authorized optimized-start replays on 28 October.
The original meta loop and rho08 continuation builder remain paused.

## Implementation and checks

`scripts/cfr69_r_tensor_eval.py` adapts the Showdown tensor D1 evaluator to R/rho:
P2's first two decisions use the saved tables, subsequent decisions use the
recorded neural suffix (B for R06, S13500 for rho). Beliefs retain exact card
compatibility and update after each observed P2 action. Saved optimized P1
opening/response tables replace only those two attacker decisions; subsequent
attacker decisions use the target's own D1 policy.

Sample P1's private hand and the public action trajectory; integrate P2's hand
conditionally. The resulting fractional game scores are unbiased win estimates.
Their empirical standard errors supply the normal 95% sampling intervals.
These intervals do not cover missed exploits or continuation-estimation error.

Direct rho07 validation: 128 matched trajectories against the existing scalar/native
evaluator, maximum score error **6.15e-8**. Policy rows at histories of lengths
1, 3, 5 and 9 matched exactly. Batch-invariance error was **8.47e-8**.
Seven existing CPU tensor-evaluator regression tests also passed.
Additional scalar validation gates the R06 optimized replay and final extended policy.

## Batch tuning

Single idle 5090, one evaluator process, float64 payoff/posterior arithmetic.
Inference row cap 65,536 and parent chunk 128 unless stated otherwise.

| Game batch | Games/second | Peak allocated GiB |
| ---: | ---: | ---: |
| 2,048 | 21,334 | 3.51 |
| 8,192 | 50,638 | 4.71 |
| 16,384 | 66,390 | 5.60 |
| 32,768 | 81,492 | 7.74 |
| 65,536 | **129,562** | 13.82 |

Inference caps 16,384/131,072 and parent chunks 32/256/512 did not beat
65,536 games, 65,536 inference rows, 128 parents. These short measurements exclude
policy loading and validation; full-replay timings will be reported separately.

### Optimized-start bottleneck and exact decision reuse

The direct-D1 benchmark did not predict optimized-start throughput. R06's
optimized replay scored4,194,304 games in134.7s, but rho01 initially needed
about50s per65,536-game block. Its early attacker reaches different suffix
histories, causing repeated D1 expansions across batches.

For a fixed target, `(public history, attacker hand)` uniquely determines the
posterior and D1 action. Cache those exact actions in the evaluator, independently
for every target; no continuation approximation or attacker change is introduced.
A 2,048-game matched-stream test compared cached and uncached scores before use:
maximum score difference **0.0**.

| Game batch | First65,536 games (s) | Next65,536 fresh games (s) |
| ---: | ---: | ---: |
| 2,048 | 6.762 | 3.558 |
| 8,192 | 5.327 | 3.028 |
| 16,384 | 4.778 | 2.868 |
| 32,768 | 4.177 | 2.702 |
| 65,536 | **3.782** | **2.663** |

All batch settings ended with the same21,164 cached states after131,072 games.
The queue resumed from saved blocks with65,536 selected. The completed R06
results predate this acceleration and remain valid. Full results and parity error
are in `optimized_benchmark.json`.

The resumed rho01 run subsequently scored the remaining3,932,160 games in
**56.94 seconds**. Its cumulative cache becomes more useful as the replay grows.
Queue wall time also includes per-process policy initialization and input hashing;
it should not be estimated from the scoring rate alone.

## Replay schedule and artifacts

- Original rho01–rho07 and R06: **4,194,304 games** against each saved optimized
  early start + own D1 attacker.
- Available original policies: **1,048,576 games** against direct own D1.
- Extended rho07 every 500 updates: **1,048,576 games** against direct own D1;
  the final 5,000-update snapshot gets **4,194,304**.
- At the initial precision replay, the extended policy had no saved optimized
  attacker. Its separate new-column diagnostic has now completed; see below.

VM root: `artifacts/cfr69_rho_tensor_precision_20261028`.
`benchmark/benchmark.json` records checks/tuning. `jobs.json`, `status.json` and
`active.json` show queue progress. Per-policy `identity.json` hashes inputs;
`scores_*.npy` blocks permit resume; `metrics.json` records scores and intervals.
The runner holds the existing rho lock to exclude the training loop.

Dashboard: **http://localhost:18801**. Completed precision scores replace their
corresponding old display values; incomplete replays remain separately labelled.

## Appended P1 replay: M10+B and Mu11+S1

User authorized4,194,304 games each against the saved optimized first P2
decision + each target's own frozen D1 attacker. These two evaluations follow
all27 rho evaluations on the same5090, under the same exclusive GPU lock.
The follower does not resume training or construct new continuation values.

`scripts/cfr69_m_tensor_eval.py` supplies P1's saved opening/response tables at
history lengths0/2 and the B/S1 neural suffix thereafter. P2's saved first
decision overrides D1 only at history length1. Later attacker decisions use
exact cached D1 choices with posterior hand weights updated from P1's actions.

Before high-sample scoring, each target must pass128 matched full trajectories
against the existing scalar/native evaluator, explicit policy-row checks at
lengths0/2/4/8, and a cached/uncached, different-batch comparison. Batch sizes
8,192,32,768,65,536 are timed on two fresh65,536-game blocks each. Validation
failure stops the follow-up queue. File preflight and local compilation passed;
GPU validation/tuning run when its queue slot begins.

Both use the same counter streams. Save individual P1 win-rate CIs and the
paired CI for **Mu11 minus M10 against their respective saved attackers**.
Artifacts: `artifacts/cfr69_m_tensor_precision_20261028`; dashboard18801 has a
separate P1 panel to avoid mixing these scores into P2 curves. Samples are saved
in65,536-game blocks with input hashes and resumable progress. Training stays paused.

## New strong diagnostic for the extended 5,000-update policy

Authorized and launched after both precision queues completed. The frozen target
is `cfr69_rho07_extended_20261028/solve_rho07/snapshot_05000`, with S13500 suffix.
This is a new own-D1 column for this exact target, not reuse of original rho07's
attacker. It does not add the responder to a training menu or run another solve.

1. Build all864,501 four-claim continuation histories using8 shared-queue workers,
   root batch32, fetch batch512,16 rollouts, cached mode and GPU random draws.
   Compressed blocks are resumable and identify the frozen policy by hashes.
2. `optimize_cfr69_r_early.py` verifies those hashes and performs exact backward
   optimization of P1's first two decisions for the sampled leaf values.
3. Replay that optimized start + frozen own D1 for **4,194,304 games**, with
   the validated tensor evaluator and exact decision cache. Scalar parity gates
   the replay. Its CI measures game-sampling noise, not noisy attacker construction.

Artifacts: `artifacts/cfr69_rho07_5k_diagnostic_20261028`. Launcher:
`scripts/start_cfr69_rho07_5k_diagnostic.sh`. The previous original-rho07 column
took8,487s (2.36h), a useful estimate rather than a guarantee for this target.
Disk had32GiB free. Status, per-stage logs and saved progress are on dashboard18801.
The first launch failed while serializing its command log, before starting any
worker; the path conversion was fixed and the pipeline relaunched.

Rho meta iterations are stopped; this pipeline ends after evaluation. No more
CFR+ updates beyond5,000 were requested or launched.

## Results

Queue state at this refresh: **complete**; 27 completed evaluations.
Only completed scores appear below. All scores are P2 wins; higher is better.

| Policy | Attacker | Games | P2 win rate [95% sampling CI] |
| --- | --- | ---: | --- |
| R06 | Direct own D1 | 1,048,576 | 48.6562% [48.6025, 48.7099] |
| R06 | Saved optimized early + own D1 | 4,194,304 | 47.9974% [47.9705, 48.0244] |
| rho01 | Direct own D1 | 1,048,576 | 49.2942% [49.2395, 49.3489] |
| rho01 | Saved optimized early + own D1 | 4,194,304 | 46.3355% [46.3058, 46.3652] |
| rho02 | Direct own D1 | 1,048,576 | 49.1146% [49.0593, 49.1699] |
| rho02 | Saved optimized early + own D1 | 4,194,304 | 47.9924% [47.9641, 48.0207] |
| rho03 | Direct own D1 | 1,048,576 | 49.0033% [48.9467, 49.0600] |
| rho03 | Saved optimized early + own D1 | 4,194,304 | 48.3176% [48.2908, 48.3445] |
| rho04 | Direct own D1 | 1,048,576 | 48.9794% [48.9250, 49.0337] |
| rho04 | Saved optimized early + own D1 | 4,194,304 | 48.3989% [48.3721, 48.4257] |
| rho05 | Direct own D1 | 1,048,576 | 48.9696% [48.9153, 49.0238] |
| rho05 | Saved optimized early + own D1 | 4,194,304 | 48.4179% [48.3910, 48.4448] |
| rho06 | Direct own D1 | 1,048,576 | 49.0020% [48.9472, 49.0568] |
| rho06 | Saved optimized early + own D1 | 4,194,304 | 48.4253% [48.3978, 48.4529] |
| rho07 | Direct own D1 | 1,048,576 | 49.0293% [48.9762, 49.0825] |
| rho07 | Saved optimized early + own D1 | 4,194,304 | 48.4234% [48.3970, 48.4499] |
| rho07_ext_00500 | Direct own D1 | 1,048,576 | 48.4633% [48.4105, 48.5160] |
| rho07_ext_01000 | Direct own D1 | 1,048,576 | 48.7033% [48.6497, 48.7570] |
| rho07_ext_01500 | Direct own D1 | 1,048,576 | 48.8899% [48.8362, 48.9437] |
| rho07_ext_02000 | Direct own D1 | 1,048,576 | 48.9848% [48.9312, 49.0385] |
| rho07_ext_02500 | Direct own D1 | 1,048,576 | 49.2234% [49.1677, 49.2792] |
| rho07_ext_03000 | Direct own D1 | 1,048,576 | 49.2579% [49.2028, 49.3130] |
| rho07_ext_03500 | Direct own D1 | 1,048,576 | 49.2844% [49.2285, 49.3404] |
| rho07_ext_04000 | Direct own D1 | 1,048,576 | 49.2977% [49.2417, 49.3536] |
| rho07_ext_04500 | Direct own D1 | 1,048,576 | 49.3193% [49.2632, 49.3754] |
| rho07_ext_05000 | Direct own D1 | 4,194,304 | 49.3498% [49.3215, 49.3780] |
| rho08 | Direct own D1 | 1,048,576 | 49.0149% [48.9603, 49.0695] |

[Saved numerical evidence](../../data/rho_tensor_precision_20261028.json).
The original rho07 optimized score and reconstructed extended-rho07 direct-D1 scores are different diagnostics.
Sampling intervals are conditional on the frozen policies and attackers.

## Completed extended-policy strong diagnostic (29 October)

The new column, early optimization and 4,194,304-game replay are complete.
Extended rho07 at 5k scores **48.7711% [48.7436%, 48.7986%] P2 wins** against
optimized early + its own frozen D1. Its direct-D1 score remains
49.3498% [49.3215%, 49.3780%]; these are different attackers.

The paired gain over original rho07 is **+0.3477 percentage points
[0.3231, 0.3722]**. [Full series results, figures, runtime and qualifications](2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md#final-results-completed-5k-diagnostic-29-october-write-up).
[Archived evidence](../../data/rho07_final_report_evidence_20261029.json).
