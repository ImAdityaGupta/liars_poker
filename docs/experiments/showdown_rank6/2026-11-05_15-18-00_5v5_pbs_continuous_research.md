# 5v5 PBS research against the frozen 74k hybrid

## Question

Can depth-two public-belief search with learned continuation values improve
consistently with compute in the six-rank, five-card-per-seat showdown game?
The initial review window is **12 hours**, but the runner has **no deadline**.

The comparison policy is the complete hybrid at update **74,000**, including
its four-action tabular prefix and neural suffix. It is used only for evaluation.
Its separately measured direct-D1 gap is **5.343% [5.269, 5.416]**. Matches against
it do not measure exploitability and must not be compared numerically to that gap.

## Allocation and preservation

- Research VM: `58333403`; experiment directory `artifacts/pbs55_20261105`.
- Earlier 4v4 PBS research paused cleanly after round38 at 15:19:10 UTC,
  retaining checkpoint, Adam state, four-round replay and all results.
- Separate showdown 5v5 training was not intentionally paused or modified.
- Both VMs subsequently stopped at the provider level during reference transfer.
  Research was restarted. Vast initially queued the showdown VM restart because
  its GPU was unavailable. The new launch is gated on a complete verified reference.
- Reference source:
  `artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i`.
  Only `average_policy` and `READY.json` are transferred, approximately673MiB.
- Transfer archive SHA256:
  `f8d126b50775b1f85539026fc2fec7f3b0b967f8c1c4cff95b4cd23d1321ee12`.

## Learning recipe

There are69 claims and246 rank-count hands per player. Ranges are likelihood
factors combined with the exact joint deal matrix, including card blockers.

Each collection round freezes the value network, solves depth-two local games
with512 alternating CFR+ updates, and collects linearly averaged iterate values.
Trajectories use private linearly sampled iterates, play a two-action block,
then resolve again. Exploration retains the existing25% mechanism; posterior
updates use the selected policy. Terminal calls are exact. Nonterminal leaves
use the value network, with no hybrid or B policy as a continuation teacher.

The fresh value network uses width512 and the existing rich PBS features,
including all-hand conditional claim-truth probabilities. Fit up to2,000 updates
per round, batch1,024, persistent Adam with base LR1.5e-4 and the existing
within-fit cosine schedule. Select among0/500/1000/1500/2000 by held-out target
error, restoring the matching model and optimizer. Replay retains four rounds.
Bootstrap validation error is not an oracle value-error measurement.

Collection starts with a tuned trajectory count, then adjusts at round boundaries
toward approximately20-minute rounds, between128 and4,096 trajectories.

## Efficiency changes and checks

1. Process pending roots in ascending latest-claim order across all block stages.
   Strictly increasing claims permit pooling all arrivals before a solve. Each
   sampled root retains its target multiplicity. Global RNG consumption changes
   order, so identical trajectories to the old scheduler are not claimed.
2. Omit the unused averaged *action policy* accumulation. Preserve all regret
   updates, sampled policies and averaged *value targets*.
3. Sweep batches8/16/32/64/128 and inference chunks8,192/16,384/32,768/65,536.
   Measure early/middle/late local solves. Prefer smaller batches within15% of
   best per-root throughput to limit padding on small groups.
4. Preserve bounded captured-graph caching and exact forced-call shortcuts.

Local tests passed for deal normalization, symmetry, blockers, claim truth,
bitwise target/sampled-policy agreement after removing policy averaging, and
topological collection/multiplicity. GPU acceptance additionally requires512-update
parity, real opponent prefix/suffix probability checks, live matches, collection
and fitting smoke tests. Results go to `tuning.json` only after all gates pass.

## Evaluation and scheduling

Evaluate both seats against the **same frozen74k opponent throughout**. Integrate
private hands exactly while sampling independent public trajectories. Use the
ascending-claim evaluator and independent-pilot zero-mean action controls.

- First planned evaluation after at least2 measured training hours and sufficient
  earned compute credit. Initial estimate30 minutes; actual timing recalibrates it.
- Start with1,280 trajectories/seat, in bounded pools of256.
- Fit control coefficients on a separate128-trajectory-per-seat pilot; never use
  reported trajectories to fit their own coefficients.
- Choose future fixed counts from prior measured variance, targeting95% CI
  half-width at most1pp, between1,280 and8,192 trajectories/seat.
- Never terminate a pool based on running score or CI.
- At least2 training hours between evaluations, with earned credit
  `training_seconds / 4 - evaluation_seconds`, targeting20% evaluation compute.
- No automatic time limit. Checkpoints and per-round value models/targets are saved;
  pause and disk guards act at round boundaries. No artifact deletion is automated.

Dashboard: **http://localhost:18810**, with both seat scores, confidence
intervals, combined fixed-opponent deficit, moving bootstrap RMSE, round progress,
and the next evaluation budget. The combined deficit is **not exploitability**.

## Entry points

- `scripts/pbs55_runtime.py`: spec, value-target engine, frozen74k adapter.
- `scripts/pbs_claim_order_collection.py`: topological collection.
- `scripts/tune_pbs55.py`: sweep and correctness gates.
- `scripts/run_pbs55.py`: continuous resumable training/evaluation.
- `scripts/start_pbs55.sh`: checked launch; `scripts/monitor_pbs55.py`: dashboard.
- `tests/test_pbs55.py`: CPU correctness checks.

## Results

**Launched:** the research VM reports first collection at
`2026-11-05T23:55:23Z`. `pbs55_main` is running continuously. Initial trajectory
count256, search batch8, inference chunk32,768. HTTP dashboard/data checks passed.
There is no12h shutdown;12h is the intended first review window.

The original source-container shutdown interrupted SSH transfer. A native Vast
copy succeeded while the source was stopped. The first destination was queried
during transfer and remained inaccessible through the running container's overlay
(directory entry visible, stat returned ENOENT). Recopying into an unqueried fresh
directory solved it without restarting the research GPU. The validated reference
is now `artifacts/pbs55_20261105/reference74k_import/average_policy`.
Its READY manifest explicitly identifies iteration74,000. Component hashes and
full policy loading passed. No previous research artifacts were deleted.

All eight launch tests passed, plus GPU gates. The512-update GPU check found
bitwise-identical sampled policies and value targets after removing action-policy
averaging. That isolated timing was6.227s to6.154s (**about1.2%**, not a large gain).

Full collection pilot (128 trajectories,32 search updates, zero-output network):

| Scheduler | Seconds | Target rows |
|---|---:|---:|
| Previous stage scheduling |27.540|141|
| Ascending-claim pooling |27.660|137|

The scheduler changes RNG assignment, so these are equal-budget samples rather
than identical trajectories. There is **no demonstrated end-to-end speedup in
this initial pilot**. Larger trained trajectory pools may benefit, but this has
not been established. Both passes and subsequent fitting completed successfully.

The sweep included batch128. Batch8 was selected because its per-root throughput
was within15% of the best and early collection groups are often much smaller
than16. Larger inference chunks with batch32 exceeded available memory; this
does not affect the selected configuration. Numerical batch size stays fixed
within the run, including evaluation. Detailed evidence:
[`pbs55_launch_tuning_20261105.json`](../../data/pbs55_launch_tuning_20261105.json).

The separate hybrid5v5 VM is still provider-blocked on GPU availability as of
launch. A bounded36h laptop recovery worker (extended6November, until
7November11:53UTC) retries the **existing** instance
every5minutes and resumes the existing recipe when possible. It rents no new
machine, deletes nothing, and does not touch this research run. Status:
`artifacts/pbs55_20261105_recovery/status.json`.

At launch no full-budget evaluation was available; the small live match was a
correctness smoke test, not evidence of policy strength.

### 6 November10:02UTC review

One production evaluation has completed, for **round8 after2.275 measured
training hours**, against the frozen74k hybrid. Each seat uses1,280 independent
public trajectories with exact private-hand integration and independently fitted
control coefficients:

| Research seat | Win rate | 95% sampling CI |
|---|---:|---:|
| P1 |48.138%|[47.342%,48.935%]|
| P2 |43.665%|[43.004%,44.327%]|
| Equal-weight seat average |45.902%|[45.384%,46.420%]|

This early policy loses to74k in both seats. The combined fixed-opponent deficit
is8.196pp [7.161,9.232]; it is **not exploitability**, and is not directly
comparable to the74k policy's5.343% direct-D1 gap.

Round26 completed8.442 training hours and25,726 target rows; round27 was collecting
at review time. Moving-replay held-out target RMSE decreased from0.308 at round8
to0.253 at round26. Round26 early/middle/late values were0.070/0.096/0.295.
These buckets are claims<10,10–19,and>=20; "late" is not exclusively endgame.
The validation distribution and bootstrap targets change between rounds, so this
does not establish an improvement in playing strength.18 of26 fits selected500
updates; two selected0, three1,000, one1,500 and two2,000.

Collection accounts for99.06% of measured training, with recent rounds around
20minutes. GPU100%;99GiB disk free. No run settings changed during this review.

**Evaluation cadence issue:** the round8 evaluation cost75.52minutes, plus a
9.27minute calibration pilot, exceeding the initial30minute planning estimate.
The scheduler now reserves86.85minutes for the next evaluation. With its earned
20% budget rule, that becomes eligible at approximately11.44 training hours,
about3 additional training hours after this review. Consequently there is still
only one performance point despite substantial additional training. We cannot
yet assess the playing-strength learning curve or diagnose a plateau.

The original5v5 training VM remains unavailable at its provider; the36h recovery
worker is still retrying. This does not block PBS research or its frozen opponent.

### 6 November: paused for a frozen-network depth comparison

Training saved round29 and paused at10:43:46UTC (9.389 training hours,
28,248 targets). The same network is now being evaluated with depth2 throughout
and with a full depth4 opening followed by depth2. Each uses512 trajectories per
seat against74k, paired randomness, and live CIs after complete128-row cohorts.
Training stays paused afterwards. See the
[opening-depth comparison](2026-11-06_10-55-03_5v5_pbs_opening_depth_comparison.md)
for the sampling contract, implementation checks and GPU timings.

### 6 November23:32UTC results review

Training resumed after the comparison and has completed **round56**, with
18.365 measured training hours and52,044 collected target rows. Its scheduled
1,280-trajectory/seat evaluation is in progress. The latest completed normal
evaluation is **round36**:

| Network / deployment | Training hours | Trajectories/seat | P1 win [95% CI] | P2 win [95% CI] | Seat average [95% CI] |
|---|---:|---:|---:|---:|---:|
| Round8, depth2 |2.275|1,280|48.138% [47.342,48.935]|43.665% [43.004,44.327]|45.902% [45.384,46.420]|
| Round29, depth2 comparison |9.389|512|50.344% [49.417,51.271]|45.350% [44.460,46.240]|47.847% [47.204,48.490]|
| Round36, depth2 |11.657|1,280|50.789% [50.143,51.435]|45.235% [44.648,45.821]|48.012% [47.576,48.448]|

All scores use the frozen74k hybrid opponent. Training improved round8 to36 by
2.651pp as P1 and1.569pp as P2, or2.110pp on average. The round29-to36 difference
is small relative to uncertainty, so the available evaluations do not establish
further progress over that shorter interval. These are fixed-opponent results,
not exploitability measurements; the combined deficit declining8.196 to3.976pp
must not be described as an exploitability reduction.

The same-network round29 depth4-opening experiment improved P2 by1.144pp
[0.114,2.174], with no clear P1 change. Its seat-average gain remains uncertain.
See the [comparison report](2026-11-06_10-55-03_5v5_pbs_opening_depth_comparison.md).

Round56 held-out bootstrap RMSE is0.22793 (early0.04357, middle0.11014,
late0.26931), compared with0.25150 at round29. These use changing replay/target
distributions and cannot replace the pending playing-strength evaluation.
Latest collection1188.5seconds and fitting11.4seconds: collection still dominates.

Evidence: [6November dashboard snapshot](../../data/pbs55_progress_20261106.json).

### 7 November: round56 result and optimization pause

The round56 evaluation completed: P1 **50.167% [49.498,50.836]**, P2
**45.162% [44.593,45.731]**,1,280 trajectories/seat against frozen74k.
It took92.43minutes. This does not establish improvement over round36.

The user requested pausing research to investigate search throughput. A pause
marker lets round59 finish and save, after which the isolated
[range-cache/616-input screen](2026-11-07_01-30-00_5v5_pbs_value_search_speed.md)
starts under the same GPU lock. Main training stays paused; dashboard18810
shows the experiments separately from the original learning curve.
