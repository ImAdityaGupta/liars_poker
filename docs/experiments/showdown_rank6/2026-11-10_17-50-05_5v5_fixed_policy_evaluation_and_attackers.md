# 5v5 evaluation: cheap rollout controls and practical attackers

## Decision and scope

Pause GPU B's modified CFR-AVG learner at its next saved round boundary. Freeze
that round, including the deployment recipe, and evaluate it against hybrid74k.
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
- Nested 4/16/64 rollout estimates share samples; they are compared on the same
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
