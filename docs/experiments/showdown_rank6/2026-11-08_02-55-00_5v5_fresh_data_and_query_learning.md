# 5v5: fresh learning with broader replay and internal search queries

Started **8November2026,02:56:43UTC**. Research VM58333403; [dashboard18810](http://localhost:18810).
Output: `artifacts/pbs55_fresh_data_20261108`.

## Motivation

The previous three-hour branch regressed from48.694% to46.751% balanced wins
against frozen hybrid74k. It collected11,648 new PBS positions but retained
only4,763 in its final eight-round replay. More local search did not establish
better targets or better play. We are testing broader coverage and retention,
including positions where search actually queries its value network.

**Fresh means random network weights, new Adam, and empty replay.** No older
research weights, labels, hybrid policy initialization or opponent training
data are imported. Smoke-test fitting is discarded. Historical round49 and
hybrid74k are evaluation references only. This is a combined recipe experiment,
not an ablation isolating each change.

## Recipe

| Component | Setting |
|---|---|
| Game | Six ranks, four suits,5v5,69 claims;246 possible hands/seat |
| Value network | Existing616-input, width512 bounded two-head network |
| Local search | Depth2, alternating CFR+,1,024 updates; opening2,048 |
| Neural refresh | Every4 updates; exact calls/current ranges/current mass corrections stay fresh |
| Play sampling | Original linearly weighted private iterate per block |
| Collection | Start2,048 trajectories; adapt between2,048 and4,096 toward15min collection |
| Collection exploration | Existing0.25 component; same zero-support handling |
| Replay | Up to200k PBS rows; newest50k plus random-priority reservoir of older rows |
| Sampling mass |25% newest collection,50% recent20k other rows,25% older rows; renormalize absent groups |
| Opening rows |5% within each available age group |
| Hand weighting |90% own-hand posterior,10% counterfactual coverage |
| Fitting | Huber, batch1,024, LR3e-5; persistent Adam; up to6,000 steps with existing held-out early selection |
| Internal query labels | Separate1,024-update depth2 solves; budget20% of collection seconds |
| Old-label refresh | Additional2.5% of collection seconds; replace labels for sampled older training rows |
| Terminal leaves | Exact; forced-final-call root rows excluded from neural fitting |

Each row stores normalized reach factors for both players and value vectors
for both players. The200k capacity is roughly0.8GB for those four float32
vectors, before metadata and fit buffers. This is a capacity, not a promise to
collect200k positions overnight. The initial80k-150k forecast is unmeasured and
will be replaced with observed complete-round throughput.

## What an internal query is

At two randomly selected neural-refresh iterations of each local solve,
capture inputs immediately before the refresh. For each genuine batch row:

1. Sample one uniformly selected legal nonterminal action pair.
2. Sample one pair according to its current joint reach, conditional on
   reaching a nonterminal frontier. Factored sampling respects blockers.
3. Save the exact normalized factors passed to the network, latest claim,
   and acting seat. Reject jointly impossible conditional positions.

The capture RNG is separate from all strategy/trajectory draws. CUDA graphs,
regret updates and actual play are unchanged. Padding rows are excluded.
Up to16k candidate queries per collection are retained by random priority.
Public claim/actor groups are visited in randomized order, with batches within
each group. The time budget is checked between completed batches; a batch can
slightly exceed it. Actual uniform/reach sample counts are logged.

The network's old predictions are **not labels**. We run another local solve
at the saved query, then train on its linearly averaged root values. These
remain approximate bootstrapped labels; this does not introduce oracle values
or a safe-solving guarantee. Deeper generic teacher searches are replaced by
these cheaper query solves in this run.

## Validation and evaluation

- Stable actor-canonical PBS-group holdout; repeated exact groups remain on
  the same side of the split. Nearby ranges can still be correlated.
- Log training-subset and held-out errors separately for each seat, plus
  uniform-hand diagnostics.
- A fixed256-row early holdout is retained outside fitting. Its labels remain
  unchanged. It measures drift against **early approximate targets**, not
  progress toward equilibrium. This limitation is explicit on the dashboard.
- At45 training minutes:128 public trajectories/seat against hybrid74k.
- After each2 training hours:256 trajectories/seat.
- Final:1,024 trajectories/seat on separate streams, with CIs. Private hands
  are integrated inside trajectories; counts are not IID private deals.
- All matches use4,096 updates/refresh4 and fixedbatch8. Hybrid74k is loaded
  only in the evaluation function. No attacker is trained against it.
- Historical round49's48.694% is displayed as a separate reference. It is not
  the initial score of this fresh run and has a different training history.

Budget: approximately12h, including periodic matches and roughly45min final
evaluation. Collection completes at a round boundary, so runtime is approximate.
The job saves and finishes; the rented VM remains available. Evaluation should
consume roughly10-15%, depending on actual trajectory lengths.

## Efficiency and unattended operation

- Specialised two-action CUDA graphs and existing grouped traversal.
- Sweep batch sizes16/32/64/128 early,32/64/128/256 middle,
  64/128/256/512 late; choose the smallest batch within5% of best measured
  per-root throughput with a25GiB peak-memory ceiling.
- Repeat this sweep after round2 because a fresh policy can change workload.
- Rolling atomic checkpoint includes model, Adam, replay, schedule and RNG
  state for replay retention. Every round saves its model+Adam and target shard;
  full replay is stored only in the rolling checkpoint.
- Owner lock prevents overlapping research jobs; retry wrapper allows three
  attempts. Evaluation pools are individually resumable.12GiB disk guard.
- Existing hybrid GPU and previous experiments are unchanged.

## Checks and results

Local43 targeted CPU checks passed, including captured-range correctness in
both seat orientations, bitwise solver equality with capture enabled, unchanged
global random stream, replay retention and held-out group consistency.
Full246-hand CUDA gates passed for both actor orientations: policies, targets
and traces are bitwise identical with capture enabled; global RNG unchanged.
End-to-end64-trajectory collection,64 separate query labels, fitting and saved
checkpoint round-trip passed. Smoke weights were discarded before production.

The complete sweep selected **16 /32 /128** early/middle/late. Larger early
and middle batches were slower per root; late128 improved upon64. Selected
timings were0.2385 /0.08544 /0.01470ms per root per CFR update on synthetic
full batches. These are local-solve timings, not whole-trajectory throughput.
All planned high settings were tested; none exceeded6.1GiB allocated peak.
Full results are in `preflight.json`. Production GPU utilization was100% and
free disk93GiB. The dashboard passed live browser checks for CI rendering and
interactive axes. No playing-strength result is claimed at launch.

Deployed archive SHA256:
`bd6a3f18b421a79f8c622fe9a40bf7ffa9d0d3ca727bdf9cada7efae9af8f5b9`.

### First complete production round

Round1 finished in **186.4s** and round2 started automatically:

| Work | Positions / steps | Time |
|---|---:|---:|
| Self-play collection |2,048 trajectories;2,131 root labels|143.7s|
| Separate query solves |2,374 labels:1,607 uniform-pair,767 reach-selected|29.0s|
| Fitting |1,700 attempted steps; selected900|13.5s|
| Retained replay |4,505 rows:3,936 fitting /569 validation| |

Weighted held-out target RMSE fell **0.89379 ->0.27412**. Training-subset
seat errors after fitting were0.24175/0.28573; held-out seat errors were
0.24849/0.29754. This demonstrates that the fresh model learns its first
labels, not that the labels are accurate equilibrium values or play is strong.
The first fixed256-position diagnostic is saved separately.

The initial policy is cheap and these sampled query groups included many late
positions; this3.1-minute round is **not** a sustained-throughput forecast.
The collection scheduler increased the next round to4,096 trajectories. The
round2 retune, scheduled matches and final independent evaluation remain queued.

### Interim results and credit interruption, 8 November

All matches below use4096 search updates/refresh4 against frozen hybrid74k.
These are head-to-head wins, not exploitability. Intervals are95% Monte Carlo
confidence intervals; search/value approximation error is not included.

| Round | Training hours | Trajectories per seat | P1 wins | P2 wins | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|---:|
|5|0.88|128|47.322%|44.012%|45.667% [43.665,47.668]|
|10|2.23|256|49.630%|45.067%|47.348% [46.468,48.229]|
|18|4.13|256|48.502%|47.095%|47.798% [46.979,48.618]|
|27|6.18|256|47.578%|46.934%|47.256% [46.465,48.048]|
|35|8.10|256|48.707%|47.766%|48.236% [47.564,48.909]|
|43|10.22|256|49.065%|47.885%|48.475% [47.786,49.163]|

At the10:22UTC check,29 rounds had completed and round30 was collecting.
Cumulative labels253,100, including109,829 separately solved query labels;
retained replay200,000 rows. Training6.66h, evaluation35.34min. The fixed early
bootstrap-target diagnostic RMSE decreased approximately0.274->0.165; this
measures prediction of those frozen approximate targets, not equilibrium error.
Early match improvement has not continued clearly, and the run has not exceeded
the historical round49 reference48.694% [48.131,49.258].

By13:16UTC both rented VMs were stopped after credits ran out. After the user's
top-up the hybrid VM resumed; the research host could not immediately supply its
GPU. A bounded12h laptop recovery worker retries every5min and resumes this
saved run when available. Its results/status are under
`artifacts/pbs55_fresh_credit_recovery_20261108/`. Newer research scores and the
exact interruption checkpoint remain unverified while the VM is inaccessible.
The saved elapsed counter excludes downtime; the remaining scheduled training
and final1024-trajectories/seat evaluation are preserved.

At22:03UTC the automatic recovery succeeded and resumed from round38. By22:10,
round39 collection was advancing at100% GPU utilization;90GB free. The recovered
round35 match above is the highest balanced point estimate in this fresh run so
far, but remains below50% and does not establish an advantage over the older
research reference. Saved totals:8.90h training,45.53min evaluation,336,309 labels
(143,993 queries),200k retained replay. The remaining original runtime budget and
final evaluation continue; the outage did not consume the saved runtime budget.

At00:11UTC on9 November training had finished at round43, with379,513 total
labels (159,006 queries),200k retained replay and10.22h measured training. The
independent final evaluation was still running:768/1,024 trajectories per seat
completed, P1 50.558% [49.747,51.370], P2 47.255% [46.660,47.850], balanced
48.906% [48.403,49.410]. These are **partial** final-evaluation results, separate
from the256-per-seat periodic check above; do not treat them as a completed
score. P2 remains the larger weakness against the fixed hybrid opponent.

## Completed run and fitting review, 9 November

The run completed normally at round43. Final independent evaluation used
1,024 public trajectories per seat,4096 search updates/refresh4:

| Research policy | Win rate vs frozen hybrid74k [95% CI] |
|---|---:|
|P1|50.460% [49.787,51.133]|
|P2|47.358% [46.861,47.855]|
|Balanced|48.909% [48.491,49.328]|

These supersede the partial final-evaluation scores above. P1 is approximately
even against this opponent; P2 remains behind. The result does not demonstrate
an improvement over the older48.694% research reference, or lower exploitability.
Training10.22h; all evaluation100.47min, including43.64min final evaluation;
total saved active elapsed11.92h. The research job finished; VM retained.
Local evidence: `artifacts/pbs55_fresh_completed_summary.json`.

Fitting consumed2,003s,5.44% of measured training. Eight of the last ten fits
selected a step>=5,700 of6,000. At round43, per-seat hand-weighted RMSE averaged
equally across diagnostic rows was0.147/0.205 on a4,096-row training subset and
0.162/0.227 on24,611 validation rows. The main validation metric, which also
weights replay rows, was0.183. These compare predictions to approximate saved
search targets, not true game values. Most work remains collection/labeling.

Code review: loss uses posterior hand weights plus10% counterfactual coverage;
both heads are fitted; actor canonicalization, persistent Adam and selected
optimizer/model restoration are present. No weighting/sign failure was
established. A diagnostic issue was identified: the fresh-run caller supplies
one combined replay dictionary, so `fresh_start=0` and the logged `fresh` RMSE
equals overall RMSE. The explicit replay sampling weights still apply correctly;
the diagnostic issue does not change training or match scores. No code changes
or new experiments were launched during this review.

Target freshness deserves a separate test:3,577 old rows were relabeled across
the whole run;90 in the last round, versus200k retained rows. Frozen-data fitting
tests can isolate prediction quality, but cannot establish accuracy of these
bootstrapped labels. Comparing old targets, fresh1024-update targets and stronger
targets on the same PBSs would distinguish fitting error, target drift and
finite-search error. Full saved ranges allow new features to be constructed
without new game trajectories.

### Implementation files

- `scripts/pbs55_query_learning.py`: capture, query labels, replay.
- `scripts/run_pbs55_fresh_data.py`: gates, tuning, collection/fitting/evaluation.
- `scripts/monitor_pbs55_fresh_data.py`: dashboard.
- `scripts/start_pbs55_fresh_data.sh`: restart wrapper.
- `tests/test_pbs55_query_learning.py`: correctness checks.
