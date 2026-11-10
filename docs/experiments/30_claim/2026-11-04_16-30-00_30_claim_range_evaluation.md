# PBS30: integrate private hands during evaluation

## Question

Can we obtain tighter win-rate intervals per GPU minute by integrating private
hands along sampled public trajectories, while evaluating exactly the same
resolver and approximate D1 attacker as before?

This changes evaluation, not training, search depth, CFR+ updates, the defender's
private iterate distribution, or the attacker's information.

## Estimator

Maintain a normalized joint posterior `W[x,y]` over the 35 by 35 rank-hand pairs.
Start from the existing exact combinatorial deal kernel, including multiplicity
and blockers (stored in FP32 by the game implementation, accumulated here in FP64).

For an action by P1, marginalize its actual behavioral probabilities:

\[
P(a)=\sum_{x,y}W(x,y)\pi_1(a\mid x),\qquad
W'(x,y)=W(x,y)\pi_1(a\mid x)/P(a).
\]

For P2, use `pi2(a|y)`. Sample one action from this marginal. There is one public
trajectory, not a branching expansion over all actions. On CALL, include the
CALL action's likelihood in this update and return expected terminal win
probability under `W'`. For example, a trajectory can score 0.73 rather than 0
or 1. Impossible hand pairs always retain zero weight.

The sampled defender iterates are conditioned on for scoring and remain hidden
from the attacker. Each new block independently draws an iterate with the same
linear weighting as the existing evaluator. D1 still queries its independent
128-particle defender approximation, using public histories alone.

### Two different beliefs, deliberately

The resolver's `xx,yy` continue to update using its computed local policy,
including its internal model of the opponent. These are its deployed decision
state. The evaluator's `W` updates with the **actual** opponent's behavior.
Substituting `W` for resolver inputs would change the policy and invalidate this
comparison. The implementation maintains them separately.

### Why this reduces sampling variance

Let `Z` be the public trajectory and private defender search choices, and `Y` a
binary terminal win from an ordinary dealt game. The new score is
`q(Z) = E[Y | Z]`. Marginal action sampling generates the same distribution of
`Z`. Therefore its expectation is the same match win rate, and

\[
\operatorname{Var}(Y)=\operatorname{Var}(q)+E[q(1-q)].
\]

The second term is private-hand uncertainty removed by the estimator. Public
action and search randomness remain. A posterior that nearly identifies the
outcome gives little reduction; no large gain is assumed in advance.

The 1,225 entries are not independent observations. Each independent trajectory
contributes one fractional sample. Intervals use its empirical variance and a
normal approximation, not Wilson's binomial formula. Two-seat gap intervals
combine independent seat standard errors. These cover trajectory sampling,
not D1 approximation error or attacker quality. Incomplete time-capped batches
are excluded and the job is marked incomplete; only completed fixed-count runs
are used for performance claims.

## Implementation and correctness

- [Range evaluator](../../../scripts/pbs30_range_eval.py): joint probabilities,
  posterior updates and terminal scoring on GPU; existing batched search and
  attacker paths retained.
- [Tests](../../../tests/test_pbs30_range_eval.py): hand blockers; action
  conditioning including CALL; exact expectation and variance decomposition;
  fractional confidence intervals; full-game comparison against independent
  exhaustive hand/action/hidden-iterate integration; real search plus D1 smoke.
- [Benchmark](../../../scripts/benchmark_pbs30_range_eval.py): frozen round61,
  512 full alternating CFR+ updates, historical opponent then D1.
- [Launcher](../../../scripts/start_pbs30_range_eval.sh): wait for existing
  evaluator's lock, pause at a completed-job boundary and automatically resume
  the original precision queue afterward, including after benchmark failure.

The exhaustive test uses a hand-dependent, private-iterate-dependent policy
whose later strategy also depends on its internal beliefs. Its opponent differs
from its internal model, testing the separation above. The independent reference
returns a payoff matrix for every concrete hand pair and sums every legal action
and iterate; it does not use the range-scoring helpers.

An optional posterior Bernoulli draw accompanies each range trajectory. This is
a diagnostic of variance decomposition, not an independent correctness proof;
the exhaustive test supplies the separate validation.

## Benchmark protocol and status

The original binary evaluator runs 1,024 games per seat. Range evaluation then
tests batches 1,024, 2,048 and 4,096, with that many trajectories per seat. The
batch is selected by completed throughput, not a lucky empirical variance.
Finally a separate D1 test requests 512 trajectories per seat with a 30-minute
total cap, including construction of its hypothetical-policy queries. Every
test retains full 512-update defender search.

After a completed, valid benchmark, the resumed precision queue enables range
scoring for remaining **fixed-opponent** jobs, retains their planned 8,192
samples per seat, and uses the selected range batch. Already completed scores
stay unchanged. If benchmark validation fails, the original binary path remains
enabled. A separate test checks this gate. These samples are public trajectories,
although the legacy dashboard count field is still named `games`.

For each seat, compare variance per trajectory and trajectories per second.
The efficiency statistic is variance times seconds per trajectory; lower is
better. Include query construction cost for D1. Throughput against the fixed
opponent is not evidence of the same improvement against D1.

Run files on research VM58333403:

`artifacts/pbs30_20261104/main/range_eval/summary.json`, per-test JSON files,
`events.jsonl`, and sibling `range_eval.log`. Completed range records are added
to the existing dashboard summary. No training starts as part of this task.

All 20 tests (seven new range/queue tests plus thirteen existing PBS30 checks)
passed locally and on the VM. These include an additional independent exhaustive
hidden-policy game check against D1, and the completed-benchmark queue gate.
The benchmark acquired the GPU at 16:32:52 UTC after the
large historical-opponent job completed. No job was interrupted mid-evaluation.

### Completed binary reference before the benchmark

| Round61 seat | Games | Win rate vs historical best | 95% Wilson interval |
|---|---:|---:|---:|
| P1 |65,536|49.7543%|[49.3716%,50.1371%]|
| P2 |65,536|48.6496%|[48.2670%,49.0323%]|

Runtime 4,567.20 seconds (28.70 games/second across both seats). These are fixed
opponent scores, not exact exploitability. The new benchmark also takes a fresh
binary timing measurement using its own seed and sample size.

### Initial completed range results

| Method | Samples per seat | Total seconds | Samples/sec | P1 variance | P2 variance | Variance reduction P1 / P2 |
|---|---:|---:|---:|---:|---:|---:|
| Binary |1,024|93.29|21.95|approximately0.25|approximately0.25|1x / 1x|
| Range |1,024|90.16|22.71|0.04023|0.04175|6.21x / 5.98x|
| Range |2,048|154.98|26.43|0.03950|0.04151|6.33x / 6.01x|
| Range |4,096|269.16|30.44|0.03534|0.04044|7.07x / 6.18x|

At batch1,024, variance reduction plus measured throughput gives approximately
**6.43x / 6.19x precision-per-compute efficiency** relative to the new binary
timing run. Equivalently, the same interval width should require roughly one
sixth the wall time against this fixed opponent at this batch. This is an
estimate from sample variances and one timing per configuration, not a repeated
timing confidence interval. It is not a6x reduction in interval width: width
falls approximately with the square root, about2.5x here.

The new1,024-sample intervals have half-widths1.229/1.252 percentage points,
versus roughly3.06 for binary outcomes. The2,048-sample intervals have
half-widths0.861/0.882 points. Batch4,096 was selected: half-widths0.576/0.616
points, at30.44 trajectories/second.

At4,096 trajectories/seat, P1 wins49.8081% [49.2324%,50.3838%], P2
wins48.7980% [48.1822%,49.4139%]. Both agree with the completed65,536-game
binary reference within sampling uncertainty. The range runs reuse a base seed
across batch sizes; do not pool their results as independent observations.

Evidence: [saved benchmark JSON](../../data/pbs30_range_eval_20261104.json).

### D1 result and resumed queue (17:10 UTC)

The D1 benchmark ended at16:59:55 UTC. It is **incomplete**: P1 did not finish
its first256-trajectory batch within its15-minute seat budget. The evaluator
reported255 cached probability-query histories and109,312 requested particles
at that cutoff. This is an attacker-query construction bottleneck; no P1 score
or combined D1 gap can be reported from this pilot.

P2 completed512 trajectories in112.16 seconds, scoring48.4737%
[46.2097%,50.7377%]. Empirical variance0.06831 versus approximately0.24977 for
binary outcomes gives **3.66x variance reduction**. Total pilot runtime,
including the unsuccessful P1 half, was1,015.29 seconds. This demonstrates
variance reduction for P2, not a3.66x end-to-end D1 speedup. The previously
completed8,192-game-per-seat binary D1 result remains the usable combined score.

The precision queue automatically resumed with validated range scoring. Round1
finished8,192 trajectories per seat in399.26 seconds: P1 wins47.2634%
[46.7002%,47.8267%], P2 wins38.9029% [38.2881%,39.5177%] against the historical
reference. Its fixed-opponent discovered gap is13.8337 points
[12.9998,14.6675], not exact exploitability. Round13 is active; rounds24 and42
follow. No extra training was started.

## D1 architecture review: mixing, query structure and next implementation

This review leaves the running evaluations unchanged. It combines source
inspection with a small CPU algebra/geometry check, not a new GPU benchmark.
Evidence: [audit script](../../../scripts/audit_pbs30_d1_structure.py),
[audit output](../../data/pbs30_d1_structure_audit_20261104.json).

### The present mixture is coherent but approximate

For a hidden defender seed path `z`, defender hand `y`, and public history `h`,
let `r_z(y,h)` be the product of the defender's own action probabilities on
that history. The correct behavioral mixture is

\[
\bar\pi(a\mid y,h)=
\frac{E_z[r_z(y,h)\pi_z(a\mid y,h)]}{E_z[r_z(y,h)]}.
\]

The prior over seed paths includes the linear probability of each newly drawn
CFR iterate. `Population` draws from that prior, so its unweighted sums across
sampled particles already account for those linear weights. Weighting each
sample again by its iterate number would double-count the prior.

Its `own` field, common rescaling across particles and hands, and weighted
numerator/denominator implement this identity for the finite population.
Opponent action probabilities from the defender's internal model must not be
multiplied into these seed weights: they are not the actual opponent likelihood.
Given public history and private hand, the actual opponent's reach factors
cancel in the defender's seed posterior. The opponent-model actions still
update each particle's internal PBS, because that is how the deployed resolver
constructs its future policies. These are different roles.

The existing tests establish equality with the finite population's full
realization-equivalent policy. They do **not** establish that128 particles
closely approximate all512 iterates and every subsequent draw. The expected
number of distinct opening iterates in128 independent linearly weighted draws
is only109.22 out of512; this is a coverage statistic, not an error bound.
Some hand/history posteriors may have much smaller effective support after
conditioning on raises. Effective sample size and zero-support fallback counts
are currently missing from the evaluation output.

Thus there is no newly established invalidation of the reported match scores.
Those evaluate a legal approximate attacker against independent defender draws.
They may understate vulnerability, and tighter game-sampling CIs do not cure
attacker approximation error.

### Exact next-action averaging is being discarded

`Engine.run` computes and returns an averaged `policy`, but `Search.solve`
returns only sampled policies, targets and optional traces. D1 consequently
uses sampled fresh iterates even where the desired marginal could be accumulated
exactly in the same solve. Opening construction even materializes all512
iterates before choosing128 of them.

Within our depth-two block, each player has one non-forced decision. Conditional
on the incoming latent state, the next defender-action distribution is simply
the linearly weighted mean of that action row over all512 iterates. For P2 at
the second node, the actual opponent's first action does not make the hidden
defender iterate more likely merely because the defender's internal model gave
that action higher probability. This lets one solve supply exact means for
all candidate first actions in that block.

The CPU check compared the current engine average with explicit linear
integration of every iterate, for positive incoming hand factors, and found
maximum absolute difference5.96e-8. Zero-factor rows need explicit weighted
action sums rather than trusting the current average's uniform fallback.

Recommended query equation, for a posterior over *previous* latent states `s`:

\[
\bar\pi(a\mid y,h)\approx
\frac{\sum_s R_s(y,h)\left[\sum_{t=1}^{512}w_t\pi_{s,t}(a\mid y,h)\right]}
     {\sum_s R_s(y,h)}.
\]

The fresh `t` sum is exact. Only the earlier-state representation remains
approximate. This integrates the current random draw; it does not require512
separate solves per incoming state. The existing batched sampled-draw path
usually already advances almost to update512 because it runs to the largest
draw in a batch. An exact mean requires finishing all512 updates, so it is not
literally free for a lone early-stopping query.

**Do not collapse the earlier latent states into one average PBS.** The next
CFR solution is nonlinear in its inputs. When an action is actually observed,
the hidden iterate also determines the internal beliefs used at the next block.
Retain that distribution, or make an explicitly measured approximation to it.
Exact marginal prediction for D1's truncated leaf is easier than exact
construction of every future policy.

### Why P1-target D1 is especially costly

At an attacker's opening against a P2 defender, all candidate openings lead to
second-node responses within the same initial block. One opening solve can
supply all of them. Against a P1 defender that opened `c`, each attacker raise
`r` reaches a new block rooted at `(c,r)`, with inherited beliefs depending on
the hidden opening iterate.

Across30 possible opening claims there are435 such two-claim histories.29 end
at the maximum claim and have an exact forced CALL;406 have nonterminal search.
At128 inherited particles, naive construction can request51,968 nonterminal
state solves just across that first family. Batching helps throughput but does
not remove the distinct conditional problems. The CPU mock confirms the
dependency geometry: one solved block for the P2 target's opening attack,
versus436 including the opening block for the P1 target's complete first family.
The mock is not a learned-policy speed benchmark and does not measure dead or
duplicate states in the real run.

### Concrete implementation waste

1. Full averages are accumulated and discarded, while marginal predictions
   sample the current iterate. Separate a sampled-play mode from an exact-mean
   query mode; avoid work whose output the caller never consumes.
2. D1 computes full mixed behavioral tables even at attacker nodes, where it
   only needs defender reach. Split `ensure_state` from `predict_response`.
3. Queries construct/copy entire two-action block policies for each particle,
   although a leaf prediction needs selected response rows or just their
   terminal-payoff contractions. Keep compact predictions and necessary latent
   transitions, rather than treating every query as full policy construction.
4. The solver's duplicate-state path only triggers at75% duplicates and
   materializes complete traces in small256MiB chunks. Exact deduplication with
   sparse requested-iterate recording could avoid that large-trace tradeoff.
5. Only three CUDA-graph engines are retained. There are many tree shapes and
   batch sizes; graph rebuilding and memory traffic deserve instrumentation.
   The code establishes possible churn, not its measured share of wall time.
6. D1 action values still use Python history/action loops and NumPy contractions.
   Batch the contractions over histories, actions and both hand axes on GPU,
   but do not assume this is the dominant cost versus local solves.
7. Query caches live inside one evaluation call. A timeout discards the partial
   batch and its in-memory construction state. The recent902.76-second P1
   half illustrates the cost:109,312 requested particle rows and no completed
   batch. Persist attacker state and pending trajectories under a model/solver/
   seed/version fingerprint, and resume them rather than starting over.

### Recommended architecture and sequence

**First: an integrated response service.** Compute the opening trace once and
use exact linear marginals. Provide `predict_response(public_history)` using
exact current-iterate means over a retained posterior of earlier states. Return
all-hand response rows or D1 action-value vectors in batches. Keep actual
defender private sampling unchanged.

**Second: spend inherited-state samples on ambiguous decisions.** Start with a
stratified, weighted small sample of earlier states, use shared samples across
candidate actions, and refine when candidate values or best-action choices
remain unstable. A16/32/64/128 progression is a benchmark proposal, not a
validated setting. Importance weights must preserve each hand's posterior;
naively merging beliefs or resampling equal weights would change the target.
Track effective support by hand and action stability against a high-resolution
reference. Concentrate exact early coverage where affordable. This is the main
plausible several-fold reduction in solve count; no speedup is measured yet.

**Third: separate construction, freezing and scoring.** Cache compact queries,
version any changes to attack decisions, retain unfinished trajectories, and
score frozen attackers using the validated range estimator. An adaptive
construction rule must be deterministic for a history or explicitly versioned;
silently changing cached choices while pooling scores would break the fixed
opponent interpretation. Use fixed completed sample counts for decisive scores.

An especially useful specialization of the second step is available at the
P1 defender's first response. After observing its opening claim `c`, the full
opening trace gives the exact joint posterior over its hand `y` and opening
iterate `t`, for every attacker hand `x`:

\[
P(t,y\mid x,c)=\frac{D(x,y)w_t\pi_t(c\mid y)}{Z_x(c)},\qquad
Z_x(c)=\sum_{t,y}D(x,y)w_t\pi_t(c\mid y).
\]

All quantities here are available from one opening solve, before any expensive
new-block search. CALL values and the normalizers can therefore be exact. For
a candidate raise `a`, sample opening states from a shared proposal `q(t|c)`
with support wherever any relevant hand posterior has support; for example a
mixture of the exact `P(t|x,c)` across attacker hands. Evaluate the conditional
new-block response for those states, integrating its fresh iterate exactly.

With `v_t(x,y,a)` denoting that D1 continuation payoff, an importance estimator is

\[
\widehat Q_x(a)=\frac{1}{N Z_x(c)}
\sum_{j=1}^{N}\sum_y
 D(x,y)\frac{w_{t_j}\pi_{t_j}(c\mid y)}{q(t_j\mid c)}
 v_{t_j}(x,y,a).
\]

This uses an exact denominator, unlike the current self-normalized finite-prior
estimate. It integrates hands, conditions sampling on the observation, and
shares sampled past states across candidate raises. It remains a stochastic
action-value estimate, and maximizing noisy estimates still needs care. Cases
with `Z_x(c)=0` are unreachable for that attacker hand under the true target;
define their fallback separately. The value estimates for supported hands are
unbiased when the conditional means are exact and proposal weights are correct.
Whether16/32 such states outperform128 prior particles is a hypothesis to test,
not a measured speed or accuracy result. At later histories the exact posterior
is harder; posterior filtering/importance sampling generalizes the idea without
claiming an exact denominator there.

**Fourth: remove measured kernel and scheduling waste.** Profile local search,
graph capture, transfers, posterior propagation and D1 contractions separately.
Batch the ready dependency frontier across trajectories and candidate actions.
The correct metric is wall time to a reliable score *and stable attack*, not
nominal particle count, game count, or nominal GPU utilization alone.

Validation should compare exact enumeration, old finite-population predictions
and new integrated predictions on a small terminal game; then compare all-hand
Q errors and action choices on saved30-claim histories; finally score old and
new attacks against fresh independent defender draws. A more accurate D1 leaf
model need not monotonically improve full-game attack wins because D1 still
uses its call-based truncated objective. Preserve the old attack as a reference.

A longer-term option is to amortize these response predictions into a frozen
opponent model, or train an attacker directly from play. That could bring scoring
closer to fixed-opponent cost, but requires its own coverage/quality validation.
The immediate priority is exact marginalization and reusable construction, not
adding another unvalidated learned model.
