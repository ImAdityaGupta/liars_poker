# 5v5 evaluation: cheap rollout controls and practical attackers

## Decision and scope

GPU B's modified CFR-AVG learner is paused at its saved round-30 boundary.
That round, including its deployment recipe, is frozen for evaluation against hybrid74k.
GPU A continues its representation-learning experiment. B stays paused after
this evaluation; neither VM is stopped or deleted.

The immediate experiment compares variance-reduction estimators of the **same
fixed-policy match**. No new value network, attacker, or defender is trained.
The broader attacker proposals below are discussion, not queued jobs.

## Why revisit evaluation?

Winning against hybrid74k is evidence of head-to-head strength, not a guarantee
of lower exploitability. A better equilibrium approximation need not exploit
all of hybrid's mistakes. We want three distinct measurements: fixed opponents,
a stable library of known attackers, and independent evaluations against new
attackers improved specifically against a frozen target.

Our current scorer already integrates private hands exactly along sampled
public trajectories, with combinatorial multiplicities and blockers. A terminal
observation is a fractional expected win. The 246 x 246 hand-pair entries are
**not independent games**. We still sample public actions and the defender's
private CFR iterate. Real scoring posteriors and the resolver's internal PBS
remain distinct.

The recent representation match spent 699 of 702 seconds on the search timeline
for 128 trajectories per seat; the shared opening cost only five seconds.
We already batch by latest claim, share the opening within a pool, and use
neural/CALL action controls. More deal enumeration or opening caching alone
will not supply another large gain. The metric to improve is estimator variance
times wall time per independent observation.

## A. Cheap-policy rollouts as local action controls

At an actual match decision, let W(x,y) be the scoring posterior and pi(a|x)
the actual acting player's policy (use y for P2). The candidate action's
posterior is proportional to W(x,y) pi(a|x). We sample compatible pairs from
this **post-action** distribution and roll out hybrid74k in both seats after
forcing the action. Each hybrid policy sees only its own hand and public
history; both hands are available to the simulation for terminal scoring.

For the resulting baseline b(a), add the correction

\[
\sum_a p(a)b(a)-b(A),\qquad A\sim p.
\]

Conditional on the current state and auxiliary baseline randomness, this has
expectation zero. Thus an inaccurate or noisy baseline does not change the
expected match score. It may improve or worsen variance. We use an independent
RNG for baseline rollouts; all candidate estimates form one vector, and both
terms of the correction use that vector. Do not clip corrected observations.
Coefficients are fitted on pilot data and frozen before independent confirmation.
This is the action-control principle used by [AIVAT](https://arxiv.org/abs/1612.06915).

This can use both hands without training a new network. It also follows the
history actually reached by the research agent: unlike a separate cheap game
from the opening, it does not lose context when the two policies choose
different early actions.

### Efficient implementation

- CALL values are exact, including the actual CALL likelihood.
- Nested 4/16/64/256/1024 rollout estimates share samples; they are compared on the same
  expensive research trajectories.
- Sample the acting hand conditional on its candidate action, then the other
  hand conditional on that acting hand. This avoids materializing an
  actions x hands x hands posterior and preserves blockers.
- Common pair quantiles across candidate actions; separate randomness from play.
- Batch positions, actions and hand samples; query only each rollout's own hand
  through the existing hybrid prefix/neural models. No native-Python loop over
  individual rollouts or hands.
- Preallocate action uniforms per rollout chunk. Compact terminated trajectories.
- Candidate actions of probability <=1e-15 use a zero raise baseline; this changes
  only the arbitrary control, never legal actions or actual play.
- Sweep action chunks and policy inference batches before the pilot. Production
  search numerical batches remain those saved by B; tuning the baseline does
  not redefine the searching policy.

## B. Cheap whole-game estimate plus a paired correction

For an expensive policy H and cheap policy L,
E[Y_H] = E[Y_L] + E[Y_H - Y_L]. Many cheap games estimate the first term; fewer
paired games estimate the correction. This still measures H when uncertainty
in both terms is included. A cheap hybrid or lower-search-budget version could
serve as L. Effectiveness depends on outcome correlation after histories
diverge. We now prioritize local rollout controls before this extension.

## C. Several continuations per expensive solve

One local solve could supply several correctly sampled iterates and their
matching belief states, then multiple continuations. Exact terminal branches
can be summed while raise branches are sampled. This may amortize expensive
early solves, but fewer independent roots and longer surviving continuations
can offset the gain. Descendants sharing a parent are correlated: calculate
uncertainty over independent root trees. Card quality matters in dealt games,
but our existing scorer already integrates the hand-pair uncertainty conditional
on a public trajectory. The remaining variance must be measured directly.

## D. Stratification and paired policy comparisons

Stratify private iterates by equal probability under their linear weighting,
not equal index intervals. Opening outcomes could also be stratified with
correct weights. For changes between snapshots, report paired differences on
common random streams, followed by fresh confirmation when selecting a winner.
These refinements are not part of the first rollout-control implementation.

## Best responders against a fixed searching opponent

An approximate model has different implications depending on its use:

| Use | Consequence of approximation error |
|---|---|
| Scoring control | Changes precision; zero-mean correction preserves expected score |
| Choosing attack actions | May miss defender-specific weaknesses |
| Replacing defender in final evaluation | Measures a different policy |

The old D1 construction repeatedly solved the target under hypothetical raises
and distributions over its hidden internal state. Its fresh iterate can often
be integrated locally, but past iterates affect later beliefs. A single averaged
action table does not generally preserve that process. Our 30-claim service
demonstrated useful exact local marginalization and persistent caches, but cold
construction remained expensive. Current CFR-AVG additionally requires the
matching average-belief handoff, so the old service is not a drop-in evaluator.

Proposed progression without a new learned attacker network:

1. Transfer legal attackers built against hybrid and score the actual research
   policy. This checks known weaknesses cheaply.
2. Rank candidate attack actions using a cheap frozen-policy rollout model.
3. Correct promising decisions with actual-target queries, including some
   candidates outside the cheap model's favourites to expose missed quirks.
4. Allocate more queries where actions are close, the cheap model disagrees
   with observed target behaviour, or the decision is common and consequential.
5. Cache/tabulate action-value corrections at visited public histories and
   attacker hands; leave the cheap policy as a fallback elsewhere.
6. Freeze the resulting attacker, then evaluate on independent games against
   fresh target search randomness. Never reveal the scored game's hidden
   target hand, iterate or internal belief state to the attacker.

Keep a fixed construction budget and previous attackers. With target win rates
w1 and w2 against legal attackers, 1-w1-w2 is our measured two-seat gap; its
expectation lower-bounds the exact gap. Small measured gaps do not certify low
exploitability, and scoring CIs do not cover undiscovered weaknesses.

## Fixed-policy experiment protocol

- VM: GPU B58333403, RTX5090, direct179.255.115.6:41237.
- Source: `artifacts/pbs55_seat_B_20261110`; round selected only after its PAUSE
  boundary. Copy and SHA256-verify the immutable round policy into the output.
- Output: `artifacts/pbs55_rollout_controls_20261110`.
- Defender: fixed P1/P21602-input model, two-ply modified linear CFR-AVG,
 4096 updates, refresh4, original B batches8/16/64; private current iterate
 and matching average-belief handoff. Hybrid74k opponent remains fixed.
- Calibration:256 independent public trajectories per seat, two128 pools.
- A prespecified extension after the initial pilot adds128 new calibration
  trajectories per seat for the256/1024-rollout methods. Original methods retain
  their original256-trajectory coefficients. See the extension rationale below.
- Confirmation:512 per seat, four128 pools, independent seeds. Counts fixed
 before observing confirmation outcomes. All trajectories in each pool finish.
- Compare raw scores, existing frozen coefficients, refitted existing controls,
 each rollout count alone, and each combined with neural/CALL controls.
- All coefficients, including both seats separately, frozen after the pilot.
- Save observations, control values, timings, hashes, seeds and representative
 baseline panels. Interrupted completed pools are reusable, never counted twice.
- Report P1, P2 and balanced win rates and95% CIs, variance ratios, and measured
 joint comparison time. Standalone costs inferred from baseline microbenchmarks
 are explicitly projections; do not report them as measured end-to-end speedups.

### Validation and implementation

CPU checks: posterior sampling against exact action-conditioned distributions,
blockers, both-seat terminal signs, nested estimator reproducibility, auxiliary
RNG separation, zero conditional correction expectation, and unchanged scorer
outcomes when extra controls are enabled. GPU gates check actual score/control
parity and direct own-hand hybrid inference against the existing all-hand path.

Code: `pbs_hybrid_rollout_controls.py`, optional hook in
`pbs69_claim_order_eval.py`, driver`run_pbs_rollout_control_eval.py`.
Ten initial CPU tests passed (new controls plus existing scorer controls).

## Results

B paused at round30,18:01:09UTC. Frozen source`round0030.pt`, SHA256
`8257b67400c31dd2f90a13844e4623c057cbd821f1c703c5dc2b1754fa4d075a`.
The GPU gate found zero differences in actual scores, existing controls, and
direct own-hand versus all-hand hybrid probabilities. Browser checks passed
with no JavaScript errors and working zoom; the existing18810 dashboard now
includes an evaluation-research panel.

### Rollout batching

Four recorded smoke panels were repeated eight times to populate realistic
batch sizes (duplicates used for timing only). All settings evaluated4112
candidate action roots x64 rollouts =263,168 cheap continuations.

| Candidate-action chunk | Inference rows | Panel seconds |
|---:|---:|---:|
|64|4096|0.9442|
|256|16384|0.2974|
|1024|65536|0.1133|
|256|65536|0.2950|
|1024|16384|0.1398|
|2048|131072|0.0777|

Selected2048 candidate actions /131072 policy rows. These are baseline-only
microbenchmarks, not whole-match speedups. Pilot started18:01:23UTC. Precision
results await the independent confirmation; no strength gain is being tested.

First completed pilot pool:128 trajectories per seat,653.37seconds overall;
rollout controls1.525seconds (0.23% overhead),3,998,208 cheap rollouts,
6,781,659 own-hand policy rows,461 research search queries. All controls,
including the pre-existing ones, took2.224seconds. The initial throughput
finding supports using cheap rollouts for scoring; precision remains a separate
empirical question.

The existing dashboard[18810](http://localhost:18810) displays the paused
learner's history plus the evaluation stage and confirmation table. All methods
estimate the same frozen policy pair; differences between their point estimates
are sampling differences, not policy improvements. Intermediate confirmation
pools are displayed for monitoring, while the prespecified512-per-seat endpoint
is used for the final comparison.

### Completed pilot: calibration only

Using the **pre-existing frozen scorer**, the 256-per-seat pilot measured:

| Research policy's seat | Win rate against hybrid74k | 95% CI |
|---|---:|---:|
| P1 | 52.194% | [51.244%, 53.145%] |
| P2 | 49.693% | [48.265%, 51.121%] |
| Balanced | 50.943% | [50.086%, 51.801%] |

Those coefficients were fixed before this pilot. The new coefficients below
were fitted on this pilot, so their apparent interval widths are calibration
diagnostics, not independent validation.

256 trajectories per seat completed. Balanced half-widths computed on the pilot
were0.858pp with the pre-existing coefficients,0.805pp after refitting the same
controls, and0.618pp with refitted neural/CALL controls plus64 hybrid rollouts.
The corresponding apparent variance improvement versus the current estimator
is1.92x. This is in-sample calibration evidence and may be optimistic. All
coefficients were then frozen. Independent confirmation, rather than these
pilot intervals, determines the final precision claim.

### Higher-rollout extension before confirmation

The pilot's rollout-control variance at4/16/64 samples suggests substantial
Monte Carlo noise remains at64. A rough variance-versus-1/N fit estimated
P1's noise component at64 as0.0130 against total variance0.0251; P2's as0.0127
against0.0395. These are diagnostic estimates, not guaranteed asymptotic gains.
Since the measured64-rollout overhead was only0.23%, we added256 and1024.

This choice was made before any confirmation pool completed. The unfinished
first confirmation pool was stopped and contributes no observations. Completed
pilot data are retained. An additional128-per-seat calibration pool fits only
the new methods; all coefficients are frozen before restarting the original
512-per-seat confirmation endpoint with independent streams. Every confirmation
match supplies all five rollout counts and the original controls.

Larger counts cap each chunk at131072 sampled hand pairs:1024 rollouts use128
candidate actions per chunk. This bounds memory for conditional-hand sampling
and preserves the existing131072-row inference limit. The high-count timing
probe and actual production overhead are recorded separately. GPU B remains
paused after the evaluation; GPU A continues unchanged.

Timing the extended baseline alone took approximately 0.079 seconds at 64
rollouts, 0.205 seconds at 256 and 0.704 seconds at 1024 across the same 4,112
candidate actions. The last setting therefore simulated 4,210,688 cheap
continuations. These timings exclude the expensive searching agent's matches.
The first four-rollout measurement after restarting includes initialization
overhead and should not be used for standalone cost comparisons.

## Follow-up: transfer the scorer to GPU A's policy

On 10 November the user requested continued evaluation, including GPU A's
policies. Freeze its latest available **representation round 9**, selected by
recency, and evaluate it on GPU B after B30's confirmation finishes. GPU A's
learner continues; B's learner remains paused.

- Source: `artifacts/pbs55_representation_learning_20261110/round0009.pt`
  on A55757575; compact snapshot 8,574,057 bytes (8.18 MiB).
- SHA256: `cd73f0c5b660662bb62ee468706c986752ea4b3e87deaa00a906ae69bcbbc925`.
- B output: `artifacts/pbs_fixed_eval_A9_20261110`.
- Network: augmented-density representation, 2,664 inputs, exact CALL baseline.
- Deployment: A's existing two-ply modified CFR-AVG, 4,096 updates, refresh 4,
  batches 8/16/128, original private-iterate sampling and average-belief handoff.
- Opponent: the same frozen hybrid74k in both seats.
- Evaluation: four complete 128-per-seat pools, **512 trajectories per seat**.
- **All coefficients transfer unchanged from B's calibration data.** There is
  no A-specific fitting. This directly tests out-of-policy generalization of
  the scoring controls and saves a separate calibration batch.
- Retain every estimator; prespecify combined neural/CALL plus 1,024 rollouts
  as the main displayed estimate. The B confirmation results do not select it.
- Reuse B's confirmation random streams for paired A9-minus-B30 differences.
  Both policies still receive their own correct search and belief updates.
  Histories may diverge; common randomness provides coupling, not identical play.
- Report per-seat and balanced wins, all estimator variances, and paired
  difference CIs over trajectories. No private-hand-pair pseudoreplication.

The runner waits for B's completed results and acquires the existing GPU lock.
It verifies the policy and implementation hashes, validates the compact model
on CPU, then requires a GPU check that adding controls leaves actual scores
and the original controls unchanged. Completed pools are resumable. Neither
training run is changed by the evaluator. Progress and results appear under
**Additional frozen policies** on dashboard 18810; each completed pool also
updates a machine-readable result and a compact `report.md` on B.

Driver: `scripts/run_pbs_fixed_snapshot_eval.py`. The local compact policy and
plan are in `artifacts/pbs_fixed_eval_A9_20261110`.

Queued at 18:46 UTC under `pbs_fixed_A9_after_B`. Transfer hashes matched on
A, laptop, and B; CPU compact-model validation passed at 2,664 inputs. Two
statistical checks passed: paired controls cancel shared variation as expected,
and the CI uses trajectory counts with independent seat streams. The GPU parity
gate runs after B's existing job releases the GPU. Both evaluations subsequently
completed; final results follow.

## Final independent results

Both targets completed **512 trajectories per seat**, with the specified fixed
endpoint. A9 completed at 20:11:31 UTC on 10 November. The main estimator is
neural/CALL plus 1,024 cheap hybrid rollouts. Its coefficients were fitted on
128 separate B calibration trajectories per seat and then transferred unchanged
to A. No confirmation outcomes were used to fit those coefficients.

![Independent precision and policy comparison](../../figures/pbs55_fixed_eval_comparison_20261110.png)

### Precision and cost

| Estimator | B30 balanced CI half-width | A9 balanced CI half-width |
|---|---:|---:|
| Raw, with private hands already integrated | 0.805 pp | 0.843 pp |
| Previous frozen neural/CALL coefficients | 0.556 pp | 0.601 pp |
| Refitted neural/CALL coefficients | 0.508 pp | 0.535 pp |
| Neural/CALL + 64 rollouts | 0.436 pp | 0.452 pp |
| Neural/CALL + 256 rollouts | 0.328 pp | 0.316 pp |
| Neural/CALL + 1,024 rollouts | **0.222 pp** | **0.223 pp** |

At 1,024 rollouts, empirical variance is **6.26x lower on B30** and **7.25x lower
on A9** than with the previous scorer. Relative to hand-integrated raw scores,
the factors are 13.14x and 14.23x. CI widths shrink by approximately 2.5x and
2.7x respectively; variance factors and interval-width factors are different.

| Target | Complete confirmation time | Extra rollout-control time | Share of runtime |
|---|---:|---:|---:|
| B30 | 42.04 min | 43.43 s | 1.72% |
| A9 | 46.87 min | 43.70 s | 1.55% |

The original and extended B calibration together took 32.61 minutes, a one-time
cost for these coefficients. Given the measured variances and control overhead,
the implied evaluation-compute savings at equal precision are approximately
**6.15x and 7.14x** once calibrated. These are projections from measured variance
and timings, not separately measured shorter end-to-end evaluations.

Most of the gain comes from the cheap rollout control itself: with exact CALL
and 1,024 hybrid rollouts but without the other controls, balanced half-widths
are 0.227 pp on B and 0.237 pp on A. This is evidence that a new learned
full-information value network is unnecessary for this initial scoring gain.
The additional neural/CALL controls help modestly. Larger rollout counts
substantially outperform 4/16/64 here because baseline Monte Carlo noise matters.

The transfer to A, without fitting on A matches, is the strongest validation
that the pilot gain was useful beyond its calibration data. Adding controls
preserved actual match scores in the parity gates. Their zero-mean correction
changes the estimator, not either player's decisions or the expected match value.
Generalization to very different opponents or trained exploiters remains untested.

### What this says about A9

All entries below are win percentages against the same hybrid74k opponent,
with nominal 95% CIs and equal weighting across seats for the balanced result.

| Target | P1 wins | P2 wins | Balanced wins |
|---|---:|---:|---:|
| B30 | 51.901% [51.586, 52.216] | 49.331% [49.018, 49.644] | **50.616% [50.394, 50.838]** |
| A9 | 51.763% [51.424, 52.102] | 49.012% [48.721, 49.304] | **50.388% [50.164, 50.611]** |

Paired differences, A9 minus B30:

| Measure | Difference | 95% CI |
|---|---:|---:|
| P1 wins | -0.138 pp | [-0.533, +0.258] |
| P2 wins | -0.318 pp | [-0.697, +0.061] |
| Balanced wins | **-0.228 pp** | **[-0.502, +0.046]** |

A9 has a small positive balanced head-to-head advantage over hybrid74k. It has
**not demonstrated an improvement over B30**: the point estimate favours B30,
and the paired interval includes zero. The result constrains any positive A9
advantage against this opponent to be small at this precision. Neither the
per-seat differences nor the balanced difference establishes a regression at
the two-sided 95% level.

This compares two frozen deployed policies with different training histories;
it is not an isolated feature ablation and says nothing directly about newer
A rounds. A9's earlier 256-per-seat result of 50.963% [50.089, 51.836] is
compatible with the new estimate. A tighter, lower point estimate does not
mean that the frozen policy changed. Individual seat win rates also contain
the game's seat advantage; the balanced result is the clearer head-to-head
comparison. None of these match scores establishes lower exploitability.

### Practical conclusion

Use the 1,024-rollout control with frozen coefficients for subsequent fixed
hybrid74k matches, retain the original scores/controls for audit, and continue
to report independent per-seat and balanced CIs. The scoring gain is established
for these two targets; constructing strong attackers remains a separate task.
No new experiments or training restarts were launched while analyzing these results.

Full B estimator comparison:

![B30 scores with all estimators](../../figures/pbs55_rollout_controls_20261110.png)

Local evidence:
`artifacts/pbs_rollout_control_eval_20261110/results.json` and
`artifacts/pbs_fixed_eval_A9_20261110/results.json`.

## A5 follow-up: smaller fixed evaluation budget

On10November the user authorized rescoring representation round5 at exactly
**128 trajectories per seat**. Its historical256-per-seat result was51.682%
balanced [50.760,52.603], using the older scorer. This earlier apparent peak
motivates an independent rescore; it does not establish superiority to A9.

- Frozen source:`artifacts/pbs55_representation_learning_20261110/round0005.pt`.
- SHA256:`543cc68a281e1ebfc5293291e79341e9ef3fd1d57a0e34206b4da26ec91ca0bf`.
- Output on B:`artifacts/pbs_fixed_eval_A5_20261110`; compact model and plan
  also saved locally. Original4096-update/refresh4 deployment retained.
- Reuse the first independent B confirmation pool and its frozen coefficients;
  no extra calibration. Primary estimator remains combined1024.
- The paired comparison uses the matching128 B30 trajectories, not its full512.
  The full B30 and A9 results remain their own more precise reference scores.
- Finite endpoint chosen before scoring. Expected runtime12–15minutes and
  balanced half-width around0.45pp are projections from A9, not A5 measurements.

CPU snapshot/model validation and two paired-statistics tests passed. GPU
parity check found exactly zero change to actual scores and existing controls.
Scoring began22:16:44UTC under tmux`pbs_fixed_A5_128`, with advancing queries
and100%GPU use. Dashboard18810 now uses each job's configured sample target.
GPU A continues learning; B stays paused after evaluation. Results pending.

### A5 completed

The fixed128-per-seat endpoint finished22:28:34UTC,710seconds (11.83minutes).
Primary estimator: P1 **51.871% [51.063,52.679]**, P2 **49.868%
[49.260,50.477]**, balanced **50.870% [50.364,51.375]**.
Paired A5 minus B30 on the matching128 trajectories per seat:
**+0.047pp [-0.577,+0.671]**. No demonstrated improvement over B30.
The difference from the full512-per-seat B30 point estimate is not the paired
estimate: those averages use different sample counts. Local results,
`confirmation_000.json`, and `report.md` are saved in
`artifacts/pbs_fixed_eval_A5_20261110`.
