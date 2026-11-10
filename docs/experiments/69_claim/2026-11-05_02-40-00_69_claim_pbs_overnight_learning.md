# 69-claim PBS learning: overnight launch

**Latest:** [5 November13:15UTC learning review](#learning-results5-november1315utc-review):
round31 reached; improvement against B confirmed through round15, modest
equal-seat advantage over J at23, best-policy match pending. Continuous run;
earlier deadline/pause notes below are historical.

## Question

Can depth-two local CFR+ with learned continuation values improve both seats
without freezing the early policy or handing later play to B?

The 30-claim recipe screen did not establish a benefit from extra fitting,
output clipping, or tiny action support. We therefore scale the existing
baseline recipe, retaining persistent Adam and full legal actions.

## Recipe

| Component | Setting |
|---|---|
| Game | Six ranks, four suits, four cards each; 69 claims, 126 private hand types |
| Search | Depth-two blocks; 512 alternating CFR+ updates |
| Deployment | Private linearly sampled iterate, retained through its block; resolve at the next block |
| Leaves | Learned PBS values, exact terminal payoffs; no B continuation teacher |
| Network | Width 512; fresh initialization with zero output layer |
| Fitting | 2,000 steps/round, batch 1,024; persistent Adam; initial LR 1.5e-4 with existing within-round cosine schedule |
| Replay | Latest four collected batches; existing fresh/replay and opening weighting |
| Exploration | Existing 25% unilateral collection exploration |
| Collection | Measured pilot selects episode count, then adjusts at round boundaries toward 15 minutes/round; 128–4,096 episodes |
| Run budget | Ten hours including evaluation; save resumable state after every round |

The episode count is not the number of supervised rows: every visited block
root contributes a PBS target. Search iterations and trajectory counts are
different compute controls.

## Efficient implementation and launch gates

The batch sweep covers 8, 16, 32, 64, 128 and 256 local roots, with inference
chunks of 16,384 and 65,536, at early, middle and late claims. At chunk 16,384,
64–256 roots gave effectively identical throughput. Chunk 65,536 with 32 roots
was fastest; 16 roots was within about 3.3%, with less padding on small groups.
The selection rule chooses the smallest batch within 5% of peak throughput.

The high-end sweep exposed CUDA graph memory pressure. Production retains
only one tree's captured engines at a time. The opening has one unique PBS,
so its numerical batch is one rather than a padded full batch.

Checks cover exact blocker-weighted deals and terminal truth, histories above
bit 63, legal normalized opponent probabilities, parity with reference neural
inference, live whole-game scoring, and collection/fitting. Reference exports
are individually SHA-256 verified. Training starts only after these gates pass.

## Evaluation

Each evaluation plays the new policy in both seats against these frozen opponents:

| Opponent label | Opponent P1 | Opponent P2 |
|---|---|---|
| B | B | B |
| J | J | J |
| best | mu11, 4,000-update opening tables + S1 | rho07, extended 5,000-update tables + S2 |

S is hybrid publication 13,500. Only the required policy exports were
transferred: approximately 481 MB compressed, without continuation tables.

Range evaluation integrates private hands with blocker weights and samples
independent public trajectories and private search draws. Confidence intervals
measure this evaluation sampling uncertainty. **These are head-to-head scores,
not exploitability estimates.** The combined deficit is 100% minus the two
candidate seat win rates against the selected frozen opponent pair.

- Periodic B: target 4,096 trajectories per seat, up to ten minutes per job.
- Midpoint J and best: target 16,384 per seat, bounded evaluation budgets.
- Final B, J and best: target 32,768 per seat, up to twenty minutes per job.

Evaluation is budgeted at approximately 20% of the window. Actual counts and
time-cap completion flags are recorded; the targets do not guarantee narrow
intervals. This avoids spending the overnight window entirely on online-search
evaluation. Training randomness is restored after evaluation.

## Operations

- Research VM: 58333403; separate 5v5 GPU continues independently.
- Output: `artifacts/pbs69_20261105/main/`.
- Tuning and checks: `artifacts/pbs69_20261105/tuning.json`.
- Trainer: `scripts/run_pbs69.py`, tmux `pbs69_main`.
- Dashboard: localhost **18809**, tmux `pbs69_monitor`.
- Pause at a round boundary: create `main/PAUSE`.
- Retain round policies, collected targets, optimizer/replay resume state, events and evaluations.

## Launch result

Launched **5 November 02:36 UTC**, with a ten-hour window ending around
12:36 UTC. The first collection round is advancing. Dashboard18809 is served
on the research VM and forwarded locally.

- Selected batch **16**, inference chunk **65,536**, opening numerical batch **1**.
- Collection smoke: 128 trajectories, 128 search updates, 134 PBS targets in
  **98.22 seconds**; no impossible joint beliefs. Eight fitting steps passed.
- Initial production collection: **128 trajectories**, 512 search updates.
  Collection size adapts after complete rounds; the pilot is not a measurement
  of mature-policy throughput.
- B/J/S neural probability parity error at most **3.58e-7**. All three live
  opponent smoke matches completed; their tiny-sample scores are not results.
- Nine remote unit tests passed before launch. All 22 local compatibility tests
  passed, including the unchanged 30-claim path. Dashboard partial-data, axes
  and zoom checks passed.
- Research disk: approximately **105 GB free** at launch.

Raw checks and sweep: [launch tuning](../../data/pbs69_launch_tuning_20261105.json).
No policy quality result is available yet.

## Production match timing (requested 03:00 UTC)

User requested pausing training to establish actual evaluation cost. A pause
marker lets the active round finish and save; the benchmark waits for the
same exclusive GPU lock. It uses the newest saved round, B as opponent,
512 CFR+ updates, 256 independent public trajectories in each seat, and the
production match batch of 256. Search remains canonical16, opening1.

Each search call is timed with synchronized CUDA boundaries, alongside total
match time, per-seat time and peak GPU memory. The 32-update launch smoke is
not used as a production throughput measurement. Training will remain paused
after this benchmark.

**First completed production seat:** round3 as P1 against B, 256 trajectories,
620.21 seconds including the shared opening solve. Win rate 47.986%
[44.770%, 51.202%]. This is a timing pilot, not a precise quality comparison.
At this measured batch throughput, 4,096 P1 trajectories project to about
165 minutes. The original ten-minute periodic-evaluation cap is inadequate:
it gives each seat only five minutes, shorter than this one batch, so it could
discard an incomplete batch and report no completed samples. Training remains
paused pending a revised evaluation approach. P2-seat timing follows below.

### Completed production benchmark

Finished 03:20:16 UTC; all 512 requested trajectories completed. Round3 training
is safely saved and remains paused; no further learning or evaluation is queued.

| Candidate round3 seat vs B | Trajectories | Time excluding shared opening | Candidate win rate [95% CI] |
|---|---:|---:|---:|
| P1 | 256 | 617.23 seconds (10.29 min) | 47.986% [44.770%, 51.202%] |
| P2 | 256 | 439.52 seconds (7.33 min) | 38.706% [35.989%, 41.422%] |

Shared opening solve: 2.91 seconds. Total evaluation: **1,059.73 seconds
(17.66 minutes)**. Timed local searches: **1,059.33 seconds (99.96%)**.
Loading B took0.073 seconds and is outside that total. Synchronization is
included in search timers. These are fixed-opponent matches, not D1 or exact
exploitability evaluations.

At this snapshot and batch throughput, 4,096 trajectories **per seat** project
to approximately **4.7 GPU hours per opponent**; 32,768 per seat to37.7 hours.
These are linear projections, not separate runs, and can change with policy,
opponent and caching. The original requested counts were not grounded in a
production match benchmark and were too optimistic for the configured caps.

#### Efficiency findings and next changes to test

- A partial trace covering96 nontrivial local calls had514 actual queries in
  1,744 numerical slots:29.5% nominal occupancy,37.9% when weighted by the
  number of neural leaves. These are nominal counts before possible identical
  belief deduplication, not a claim that padding removal gives that exact speedup.
-44 calls contained just one real query; these consumed242.7 seconds in that
  trace. A live pool larger than256 trajectories, bucketed by latest claim,
  should improve occupancy. Keep the numerical16-row solver initially to
  preserve the existing policy definition.
- Sorting queries within a claim by requested private iterate can reduce
  work performed for rows whose requested iteration was reached earlier.
  Validate reordered results against the current implementation.
- Smaller numerical batches for sparse groups are promising, but need
  policy/value parity checks because batch shape can change floating-point
  results inside CFR+. Reducing512 to128 is a different search policy, not a
  transparent evaluator optimization.
- Existing hand integration already helps: binary-outcome variance divided
  by measured trajectory variance is approximately3.62 for P1 and4.82 for P2.
  Remaining uncertainty is from public trajectories and hidden search draws.
  Stratification/control variates may further help, with appropriate CIs;
  assess variance times runtime rather than variance alone.
- Save completed trajectories safely, and choose a time budget that can finish
  a scoring block. Never report only the fast-finishing games from a batch:
  game length and score can be related, introducing selection bias.

Raw timings and scores: [production match benchmark](../../data/pbs69_production_matches_20261105.json).

## Learning results:5 November,13:15UTC review

The run is now continuous, with no time deadline. The current policy is
round31, after7.57hours of training and16,059 collected PBS target rows.
Round31's best-opponent evaluation is in progress; do not treat its partial
pool as a completed score. GPU activity was100%, with104GiB free space.
No training or evaluation settings were changed during this review.

### Completed fixed-opponent matches

All entries use512-update depth-two search blocks, independent public
trajectories, exact hand integration and independently calibrated controls.
Intervals cover evaluation sampling, not variation between training runs.

| Round | Training hours | Opponent | Trajectories/seat | P1 win [95% CI] | P2 win [95% CI] | Equal-seat mean win [95% CI] |
|---|---:|---|---:|---:|---:|---:|
|3|0.44|B|1,024|46.625% [45.516,47.733]|39.463% [38.529,40.397]|43.044% [42.319,43.768]|
|15|3.47|B|1,024|48.654% [47.813,49.495]|45.631% [44.925,46.337]|47.143% [46.594,47.692]|
|23|5.56|J|1,280|53.366% [52.485,54.247]|48.149% [47.394,48.904]|50.758% [50.177,51.338]|

![Completed match results and moving validation RMSE](../../figures/pbs69_learning_progress_20261105.png)

### Interpretation

**The improvement against B is supported by the sampling evidence.** From
round3 to15, P1 improves2.030pp (difference CI0.639–3.421pp), and P2
improves6.168pp (4.997–7.339pp). The equal-seat mean rises43.044→47.143%.
P2 accounts for most of the recovery, but P1 also improves. Round15 still
loses overall against B; this has not established superiority to B.

**Round23 has a modest equal-seat advantage over J.** Its50.758% mean has
CI50.177–51.338%. Individual-seat win rates need not be50% for equally
strong policies because seat advantage can differ. J is a different opponent
from B, so the jump between those rows is not a measured learning increment.

**There is not enough repeated-opponent evidence to diagnose a plateau.** We
have only two B checkpoints and one J checkpoint. The pending mu11+S1/rho07+S2
match assesses stronger historical opposition; the next B match will be the
cleaner check of continued improvement. None of these results measures D1
or full exploitability, and the dashboard's fixed-opponent deficit must not
be read as an exploitability gap.

### Learning and compute diagnostics

- All-bucket validation RMSE falls0.362 at round3→0.272 at15→0.248 at23→0.208
  at31. This supports learning the current targets, but the replay distribution
  and bootstrapped targets change; it is not a fixed oracle test.
- At31, early/middle/higher-claim RMSE is0.070/0.139/0.313. These buckets use
  claim indices<10,10–19,>=20; the last bucket includes much more than the
  literal endgame. Later continuation accuracy remains a plausible bottleneck,
  not an established explanation for the remaining match losses.
- Collection/local solving takes98.81% of training time; fitting takes1.19%
  (324seconds total). Adding network-fitting compute alone does not address
  the dominant cost of obtaining fresh target rows.
- The fitter tries2,000 updates, selecting the best validation checkpoint
  together with matching Adam state. Across31 rounds it selected0/500/1,000/
  1,500/2,000 updates in4/17/5/2/3 rounds. Thus the advertised2,000 updates
  are attempted, not necessarily retained. Four rounds kept the entering
  model. This warrants watching target coverage/validation selection, rather
  than assuming that more fitting steps automatically help.
- Current replay contains1,871 PBS rows from the last four rounds. Each row
  contains both players' hand-value vectors, so this count is not equivalent
  to the old hand-sampled neural-CFR traversal count.
- Completed production evaluations took29.06minutes against B and37.45minutes
  against J. All four newer seat intervals are below1pp half-width. Completed
  evaluation accounts for12.77% of logged training+evaluation time; the ongoing
  best match is not yet included, nor are one-off development benchmarks.

**Recommendation:** keep the existing run through the pending best match and
the next B repeat. Progress is real enough to justify this, while the data
does not yet show either a plateau or a new best69-claim policy. Further speed
work should focus on target collection/local solves; any recipe change should
be evaluated against a repeated fixed opponent and stable validation data.

Evidence: [compact analysis data](../../data/pbs69_learning_progress_20261105.json).
Reproduction: `scripts/report_pbs69_learning_progress.py`, using the saved
dashboard response `artifacts/pbs69_live_analysis.json`.
