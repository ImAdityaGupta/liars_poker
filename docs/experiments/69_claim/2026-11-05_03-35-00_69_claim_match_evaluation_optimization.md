# 69-claim online-search evaluation: throughput and precision

## Objective

User requested more evaluation trajectories, using approximately10–20% of
total training/evaluation GPU time and aiming for95% CI half-widths of1
percentage point or less. Development benchmarks are accounted separately
from the eventual recurring evaluation budget.

The development tests used the frozen round3 policy. The separate5v5 run
is untouched. Production resumption uses `--precision-eval` below.

## Baseline

Production round3,512 local CFR+ updates, match batch256, numerical search
batch16, independent private search draws, exact hand integration:

| Seat against B | Trajectories | Seconds | Win rate [95% CI] |
|---|---:|---:|---:|
| P1 |256|617.23|47.986% [44.770%,51.202%]|
| P2 |256|439.52|38.706% [35.989%,41.422%]|

Shared opening2.91sec; total1,059.73sec. Local solves account for99.96%.
Measured variance implies approximately2,650 P1 and1,900 P2 trajectories
for±1pp, if variance remains similar. With old throughput, about2.7h per
opponent. These are fixed-opponent scores, not exploitability.

## Changes and correctness requirements

1. **Sort queries by requested private iterate.** Preserve the same draws,
   restore output order, retain numerical batch16. A48-query512-update test
   improved41.31→32.07sec with bitwise-identical sampled policies.
2. **Omit unused average-policy accumulation during match searches.** Match
   deployment consumes a sampled iterate, not `Engine.avg`. Keep the same
   regret updates and sampled policy; verify GPU equality before adoption.
3. **Pool both seats.** Independent RNG streams are keyed by seat, trajectory,
   public ply and draw type. Compatible local queries share batches across
   seats. The opponent and own-hand likelihood updates remain seat-correct.
4. **Action control variates.** For an action baseline b(a), add
   `sum_a p(a)b(a) - b(sampled action)` to the sampled score. Its conditional
   expectation is zero even when the baseline is wrong. One baseline uses
   exact CALL value plus neural estimates for raises; another isolates CALL.
   Actual scoring posteriors remain distinct from the resolver's internal PBS.
5. **Independent calibration and confirmation.** Fit control coefficients on
   a pilot, freeze them, and select a fixed confirmation sample count using
   pilot variance/time. Report confirmation CIs, not fitted-pilot CIs.

The scorer does not clip corrected observations to[0,1], which would bias
the estimator. Confidence limits may be bounded to the win-rate parameter
space. The played trajectories and search horizon are unchanged.

### Rejected shortcut

Adaptive numerical batches1/4/8 were faster but failed policy parity at512
updates: weighted block-policy TV differences reached0.058,0.039 and0.141
in the tested cases. Thus they are not silently substituted into this
evaluation. Sorted queries with fixed16-row math passed bitwise equality.

## Budget and stopping

Finish each prespecified trajectory pool before computing its score. Avoid
reporting only fast-finishing trajectories, whose outcome distribution may
be biased by game length. The old mid-pool time cap can discard all work;
new recurring schedules must reserve enough budget to complete their pools.

CI width per GPU minute, rather than variance or trajectories/sec alone,
determines whether a change helps. Achieving±1pp for a few final comparisons
is a different budget requirement from doing so at every checkpoint against
B,J and mu11/rho07.

## Evidence locations

- Baseline: `docs/data/pbs69_production_matches_20261105.json`.
- Remote tests/results: `artifacts/pbs69_20261105/eval_optimization/`.
- Pilot: `pool_pilot.json`; independent confirmation: `pool_confirmation.json`.
- GPU dispatcher gates: `dispatch.json`, `dispatch_sampling.json`.
- Implementation: `pbs69_fast_eval.py`, `pbs69_pool_eval.py`, `pbs_match_controls.py`.

Independent confirmation results follow below.

## Completed pilot and broader batching

The256-per-seat pilot against B completed in775.01seconds (12.92minutes),
versus1,059.73seconds (17.66minutes) for the original evaluator. These use
different random streams, so this is a workload comparison rather than a
paired timing measurement. Pilot control coefficients reduced sample
variance by2.35x for P1 and2.52x for P2. The coefficients were fitted on this
pilot; its adjusted scores are **not** independent evidence of precision.

The next improvement schedules roots in **ascending latest claim**, pooling
different turns as well as seats. Since every raise increases the claim,
all incoming trajectories can be collected before processing that claim.
This avoids rebuilding small batches for the same claim on successive turns.
Separate RNG streams indexed by trajectory and public ply preserve sampling.
Both players' internal search beliefs and the scorer's actual hand posterior
remain separate. All prespecified trajectories finish before a CI is reported.

CPU tests compare scores and controls against the prior turn-order evaluator,
including multiple opponents and deeper histories. A GPU end-to-end scheduling
check matched raw scores within0.000021percentage points. Control baselines
differed by at most2.8e-5 due to neural inference batching; an arbitrary
baseline is valid for the zero-mean correction. The stricter512-update
sampled-search policy check passed bitwise equality.

An independent1,024-per-seat confirmation against B completed with the pilot
coefficients frozen. This is a development measurement, separately accounted
from recurring training/evaluation time.

## Independent confirmation results

| Round3 against B | Trajectories | Win rate [95% CI] | CI half-width | Variance reduction |
|---|---:|---:|---:|---:|
| P1 |1,024|46.625% [45.516%,47.733%]|1.108pp|2.04x|
| P2 |1,024|39.463% [38.529%,40.397%]|0.934pp|1.98x|

Total1,596.70seconds = **26.61minutes** for both seats. This is four times
the trajectories in1.51times the baseline's time: **2.65x throughput**.
Random streams differ, so that throughput ratio includes workload variation.
Within the same confirmation sample, the controls approximately halved
variance. Together these changes give roughly5x more statistical information
per GPU minute. The confirmation variance reduction is smaller than the
same-sample fitted pilot suggested; this is why the independent check matters.

The unadjusted means were47.486% and39.240%. The adjusted estimator has the
same expectation and lower measured variance; these are not two different
played policies. Local searches took1,594.90seconds; control calculations
took only1.06seconds. Search remains almost the entire evaluation cost.

Measured variance implies about1,258 P1 and895 P2 trajectories for a1pp
half-width. Using1,280 per seat is approximately **33minutes per opponent**
at the measured rate. The production planner includes a15% variance cushion
and20% timing margin, then reduces final sample counts if the available
compute cannot fund them. Actual CIs are always displayed.

Thus a final B/J/best set is plausibly1.5–2hours, fitting near20% of a10-hour
run; this is an estimate, since only B has been measured with the new path.
It does **not** justify tight evaluations against all three opponents at
every checkpoint, nor guarantee sub1pp intervals throughout a changing run.
The original overnight deadline is retained after the development pause;
the current window may therefore fund less precision than an uninterrupted
ten-hour run.

Local evidence: `docs/data/pbs69_eval_confirmation_20261105.json`.

## Recurring schedule implementation

`run_pbs69.py --precision-eval` uses the measured confirmation throughput and
variance. Training and its search recipe are unchanged. Evaluation has a20%
compute allowance: each hour of training earns15minutes of evaluation credit.
At most one quarter of the nominal evaluation allowance can fund progress
checks. Unspent progress credit remains available for final B/J/best
comparisons; the final reservation accounts for remaining wall time and the
20% compute fraction. B progress evaluations run only when a complete useful
sample fits both credit and the remaining wall time.

Sample counts are fixed before observing each evaluation's outcomes. Final
counts may be smaller if the measured budget cannot fund the requested
precision; the dashboard reports the actual CI and whether it met1pp.
The B variance estimate is only a planning proxy for J and best, not a
guarantee of their precision. Coefficients remain frozen from the independent
pilot; poorer transfer can increase variance without biasing the expected score.

`pbs69_precision_eval.py` saves each completed pool independently and combines
individual observations across pools. Its saved pool files provide recoverable
partial results if a process fails; automatic mid-evaluation resume is not yet
implemented. It never truncates a pool based on which games finished fastest.

Eighteen targeted local tests passed, covering hand integration, controls,
pool scheduling, independent RNG streams, aggregation and budget logic.

Training resumed04:45UTC at round4 with `--precision-eval`; collection and
GPU activity were verified. Original12:36UTC stopping deadline retained.
Dashboard18809 shows the independent confirmation and production progress.
The separate5v5 experiment was not changed.

### Authorized overnight queue correction

The original progress planner's30-minute cap was lower than its48-minute
conservative precision-job estimate, so it would never schedule a progress
evaluation. The user authorized this replacement:

- **One midpoint B evaluation**,1,024 trajectories per seat, after the first
  completed round past07:36UTC and sufficient earned compute credit. Expected
  cost26.6minutes (31.9minutes including the planning margin); expected CI
  half-widths around1.11pp/0.93pp based on the round3 confirmation.
- **Final B/J/best evaluations**, with fixed counts selected before scoring
  from the remaining time and20% compute target. Their actual CIs are shown;
  sub1pp precision is an aim, not a guarantee.
- Retain the12:36UTC deadline. No repeated intermediate checks. A saved
  midpoint record prevents repeating it after a restart.

The update is applied through `queue_pbs69_midpoint.py`: finish and save the
current round, pause, then automatically resume with the new schedule.
Four budget tests passed, including the regression where the former cap
blocked all intermediate evaluations.

### Continuous operation supersedes the deadline

The user subsequently removed the time limit. `--continuous --precision-eval`
now keeps training until explicitly paused or a resource/error guard stops it.
The previous12:36UTC stopping time and final-evaluation phase no longer apply.

Keep the first B check after07:36UTC at1,024 trajectories/seat, then rotate
J, best, B repeatedly with1,280 trajectories/seat per check. Each check uses
the latest completed training round. Wait at least two measured training
hours after the previous check, and longer if needed to earn enough compute
credit: available evaluation seconds = training seconds/4 minus evaluation
seconds already spent. There is no ten-hour lifetime budget cap.

Measured per-opponent evaluation cost updates future timing estimates; a20%
timing margin remains. CI width depends on the policy/opponent and is always
reported. Completed evaluation records determine the next opponent after a
restart. Six budget/scheduler tests passed, including rotation, budget credit,
restart handling and operation beyond the former ten-hour window.
