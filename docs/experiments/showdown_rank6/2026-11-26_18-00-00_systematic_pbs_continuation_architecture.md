# Finding a continuation model that uses public beliefs effectively

## Current reading guide

As of the 26 November evening studies, **no replacement has demonstrated a
stronger whole-game policy**. The useful findings are:

- A single M genuinely misses some dependence on the acting player's range;
  independently solved targets change when that range alone changes.
- More expressive models can fit existing labels better without improving
  held-out decisions. Data coverage and target semantics need equal attention.
- Full teacher payoff matrices can be reconstructed cheaply and accurately,
  but directly fitting their entries was not better than value-vector fitting.
- CALL/continuation near-ties can destabilize the opponent's hand-value labels;
  this persists in float32 and is documented with a simple example below.
- Concentrating 640 PBSs at one claim exposed collapsed neural gates. A learned
  two-by-two continuation game improved prediction error by 17.7% over a
  matched single-M refit on 32 fresh real PBSs. This is the strongest current
  structural lead; full-policy validation remains outstanding.
- Longer fitting reduced the two-by-two error further to 0.12978. An
  equal-parameter, equal-budget control (four actor choices, no opponent
  choice) reached 0.14401. Giving the opponent a response therefore helps
  beyond merely adding actor options in this test.

**Status at 21:38 UTC:** the finite GPU studies completed successfully. The
research worker is idle; old production queues remain paused. Only about
559 MiB is free on the VM. No artifacts were deleted or production policies
replaced. The dashboard and this report retain the completed results.

The final **Live research results** section mirrors current numbers. All
local-gap tests in this document are explicitly distinguished from whole-game
own-D1 evaluations. The latest local dashboard is
[PBS research](http://localhost:18113/context).

## Objective

Improve actual policy strength with a richer PBS-dependent continuation model,
while retaining exact CALL and efficient matrix contractions. The failed first
two-expert screen is not evidence that PBS conditioning is useless. It tested
one scalar gate and a weakly discriminating target/evaluation pipeline.

## Hypotheses

1. **One scalar is insufficient.** The previous gate moved every hand-pair
   entry along a single direction for each latest claim. Different hands may
   need different adjustments as beliefs change.
2. **CALL can suppress useful fitting gradients.** When predicted continuation
   is below CALL, actor-value regression cannot raise it even if the teacher
   beats CALL. Other examples can still update the entries, but slowly.
3. **The dataset scarcely tests changes of belief at fixed history.** Add
   multiple compatible range configurations at the same history and solve each
   independently. Their targets must change because the solve changes, not
   because we re-average an unchanged teacher policy.
4. **Prediction accuracy is only a screening tool.** Better fits can still
   create worse decisions or inconsistent handoffs. Require local decision
   tests and actual own-attacker evaluations before declaring success.

No guarantee is assumed that any particular richer model will improve play.

## First finite GPU screen

Keep all existing frozen policies, M files, solver and evaluator sources intact.
Output: `pbs_sog_learning_lab_20261121/context_research_20261126`.

| Arm | Structure | Purpose |
|---|---|---|
| Dense | Ordinary projected M | Matched fitting control |
| Dense + auxiliary loss | Same inference as dense | Isolate the inactive-gradient issue |
| Old two experts + auxiliary loss | One linear public gate | Check whether fitting was the main limitation |
| Four public experts + auxiliary loss | Nonlinear PBS gate over four matrices | More than one direction of range dependence |
| Two hand-dependent experts + auxiliary loss | A separate gate for every hypothetical acting hand, from a shared public PBS encoding | Let range changes affect different hands differently |

The new encoders use log(1 + 246 times normalized reach), both complete reach
vectors, a latest-claim embedding, and 32 hidden features. No actual dealt hand
is an input. Hand-dependent gates are computed for **all** hypothetical hands;
both value heads contract the same effective payoff matrix. Expert convex
mixtures remain bounded in [-1,1]. Exact CALL remains a separate action.

The auxiliary loss applies only when the teacher acting-hand value exceeds
CALL by 0.02 utility: predicted continuation receives a lower-bound penalty
if below that target. Its coefficient is 0.5. This does not force every
hand-pair payoff above CALL, and does not change inference. This is a testable
fitting choice; approximate teachers can themselves be wrong.

### Data and sequencing

1. Fit each arm for 4,000 updates on the saved expanded-tree and fresh-frontier
   data. All arms start from the same original projected M. Shared Adam 0.003,
   Huber loss, mixed uniform/posterior hand weights, gradient norm limit 5,
   and 0.001 payoff correction regularization. Select on held-out frontier
   posterior RMSE; expanded-tree errors are retained as a separate diagnostic.
2. Select 64 real histories: 32 existing frontier histories and 32 odd-ply
   internal histories, stratified by latest claim. For each, retain the actual
   ranges and create three support-preserving perturbations: tilt P1's range,
   tilt P2's range, soften both. These are controlled sensitivity probes, not
   claims about the exact on-policy distribution.
3. Independently solve each resulting PBS: two initial plies, 16,384 extra
   edges, two growth passes, 16 selection updates, 1,024 final CFR+ updates,
   original projected M at remaining leaves. Exact terminal cutoff unchanged.
   Batch up to eight PBSs with a common latest claim and actor. These are
   approximate deeper-search labels, not exact full-game equilibrium labels.
4. Continue selected teacher trees to 2,048 updates to measure target drift.
   Preserve every completed batch. Split all variants of one public history
   together into training or held-out sets, avoiding family leakage.
5. Fit each arm up to 8,000 updates on expanded, frontier and new range data.
   Select by the average posterior RMSE on frontier and range-panel holdouts.
   Step zero is eligible; no requirement that a refit replace a better initial
   model. Report actor/opponent heads separately and CALL-bound violations.

Checks: independently materialized matrix agrees with efficient contractions;
range scaling, seat swap, payoff bounds, and posterior zero sum. Later solver
integration must also pass eager/CUDA graph and identical-expert checks.

## Promotion and economical evaluation

Do not build an expensive opening for every fit. First assess range sensitivity,
teacher convergence, held-out decision errors and actual inference cost. Then
promote at most a small number to unchanged uniform-four opening comparisons.
Reuse the existing evaluation machinery and shared seeds. Inspect the two
seats separately: N2's weak P1 attack can cancel its stronger P2 attack in the
summed gap. Fixed-opponent wins and fitted RMSE are not substitutes for this.

An additional structural avenue is a tiny learned **two-sided continuation
game**, where both players choose hand-dependent continuation modes. Beliefs
would affect its equilibrium through a fixed payoff tensor rather than a
public gate changing payouts during CFR. This could preserve more strategic
structure, but needs an efficient inner solve and a defensible fitting loss;
it is a research direction, not an implemented or validated result yet.

## Resources and safety of saved work

The research 5090 was idle before this screen. About 2.43 GiB free remains.
Use small model/data files, no new opening exports during screening, and no
deletions. Large raw tensors stay on the VM; only small reports come back.
No previous queue automatically resumes.

## Results and decisions

Implementation and first finite screen in progress. Findings are appended
here as they arrive; the initial hypothesis is not treated as a result.

### Initial saved-data screen

All five fits finished in about 3.3 minutes of measured fitting. Held-out
frontier posterior RMSE (52 rows), selecting among 0/250/1000/2000/4000 updates:

| Arm | Selected update | Frontier posterior RMSE | Expanded posterior RMSE |
|---|---:|---:|---:|
| Original / dense | 0 | 0.2111 | 0.2745 |
| Dense + auxiliary | 250 | 0.2005 | 0.2442 |
| Scalar range gate + auxiliary | 250 | 0.2053 | 0.2438 |
| Four global experts + auxiliary | 250 | 0.2008 | 0.2414 |
| Hand-dependent gate + auxiliary | 4,000 | 0.1992 | 0.1652 |

The auxiliary gradient has a useful predictive effect even without a new
architecture. The hand-dependent gate keeps improving on the expanded data,
whereas several other models overfit the frontier criterion early. These are
small validation sets and chosen checkpoints: no policy improvement is claimed.
Historical replay is excluded in this isolated screen; these numbers should
not be compared directly to the previous study's differently sampled fits.

### Teacher collection and speed correction

The first convergence probes changed posterior-weighted target values by only
0.00291 and 0.00144 utility RMSE between 1,024 and 2,048 updates. The restricted
teacher-game gaps in those batches were approximately 0.00103 and 0.00048.
These results suggest iteration noise is small on those probes compared with
model errors around 0.2; they do not establish correctness of the remaining
approximate continuation values or all teacher batches.

`LargeChoiceSearch.solve` closes its CUDA graph before returning. Initially,
continuing its engine for the convergence probe therefore fell back to eager
GPU execution. The research-only continuation now captures a graph and restores
all solver state in memory before advancing. Completed batches were retained;
only the active research worker was restarted. No frozen production solver or
policy was changed. Subsequent batches also save root action values/policies
for a cheap independent decision test, avoiding repeated teacher solves.

### Data-focused follow-up

After the balanced multi-range fit, compare dense+auxiliary and hand-gated M
with a second recipe: 24 expanded + 24 frontier + 96 new range examples per
batch, plus 16 paired perturbation examples. An additional loss matches
**changes** in both hand-value vectors between a base PBS and its perturbation.
It uses common supported hands and posterior weights. This explicitly trains
range sensitivity instead of relying only on absolute regression error.
All models still share the same history-level split. Range-sensitivity RMSE
is reported separately from absolute value error.

Before any full opening build, evaluate held-out first-action policies against
the same frozen deeper teacher action values. This tests whether the fitted
leaves lead search to choose better actions. It is a root-deviation diagnostic,
not whole-game strength or exploitability. Both value and action tests can fail
to transfer; a promoted candidate still needs actual policy evaluation.

### 18:52 UTC: target-quality and generalization findings

There is now evidence for a data problem, independently of architecture.
The expanded-tree labels evaluate the old average policy; they are not all
freshly optimized subgame values. On held-out expanded rows, 9.65% of the
acting player's posterior mass has a value more than 0.02 below immediate CALL.
A CALL-or-continuation model cannot reproduce that target. CALL violations
alone imply an unavoidable 0.1876 RMSE under the mixed fitting weights, or
0.0495 under posterior weights. Corresponding posterior floors on fresh
frontier/range solves are only 0.00012/0.00009.

This does not show that the old backups were calculated incorrectly. A fixed
average policy can make suboptimal decisions, especially in poorly reached
subgames. It shows a mismatch between those labels and an optimized leaf
game. The floor is only part of the total error, not an explanation of all
learning failures. A new ablation excludes internal labels entirely and fits
only independent frontier/range solves, without changing any saved targets.

The range-focused hand-gated fit also shows a large generalization gap:
posterior RMSE 0.0524 on its training range panel versus 0.2087 on held-out
histories. This argues for broader independent data before increasing capacity.
Note that existing M is indexed by **latest claim**, not full history; it
already sees different histories/PBSs at a claim. The new controlled variants
test its response to belief changes, rather than supplying the first such
signal it has ever seen.

On 15 held-out local decisions the same model reduces mean first-action regret
from 0.00336 to 0.00233 utility, but one root supplies most of the gain and
12/15 roots worsen slightly. This is not robust evidence of a stronger policy.
The gate engines pass equal-expert and eager/graph checks, but these small
local solves cost about 107 seconds per model versus 25 seconds for fixed M.
They should not be promoted solely on the favorable aggregate.

The compact structural probe uses one frozen M plus bounded, PBS-conditioned
row and column adjustments. Both heads still contract the same payoff matrix;
the matrix need not be materialized for each PBS. A separate per-PBS parameter
fit will measure representational capacity only: it is explicitly not a policy
or a generalization result.

### Broader independent data and fitting diagnostics

Collected another **1,024 independently solved PBS labels**: 256 new public
histories, each with four compatible range configurations. The histories come
from encountered teacher positions, stratified across plies 3--7, emphasizing
ply 4. The perturbed ranges are sensitivity probes, not claimed on-policy
samples. All variants of a history remain in the same train/validation fold.
Collection took **13.2 minutes**, using up to 24 compatible PBSs per GPU batch.
These labels use 512 final updates and selected 1,024-update checks; an early
probe changed targets by 0.00271 RMSE. They still use approximate M leaves.

On independent data only, the smaller dataset often selected the unmodified
original M. With the broader dataset, trained checkpoints now improve modestly:

| Model/recipe | Frontier RMSE | Range-panel RMSE | Fresh-panel RMSE |
|---|---:|---:|---:|
| Original M | 0.21115 | 0.21830 | see live data |
| Dense, broader data | 0.20612 | 0.21401 | 0.17435 |
| Hand-gated, broader data | 0.20599 | 0.21429 | 0.17372 |
| Dense, anchor original M | 0.20544 | 0.21381 | 0.17491 |
| Hand-gated, anchor original M | 0.20642 | 0.21252 | 0.17752 |
| Dense, smooth-choice training gradient | 0.20489 | 0.20935 | 0.17752 |
| Hand-gated, smooth-choice training gradient | 0.20737 | 0.21286 | 0.17470 |

Checkpoint selection uses the mean of frontier and range-panel RMSE, not the
fresh-panel metric. All are posterior-weighted errors, not playing-strength
measurements. These small, selected gains do not yet establish a superior model.
The richer gate has not separated itself convincingly from the dense control.

The original regularizer pulled M toward CALL. Anchoring it to the useful
original M instead gave only modest improvement. A training-only sigmoid
straight-through derivative at temperature 0.05 left hard CALL/continue forward
values exactly unchanged, but allowed gradients through the choice. This also
gave modest changes; it is a biased gradient surrogate, not a solver fix.

### Capacity versus generalization

Fit all 256 range-panel rows without a held-out split, solely to test capacity:

| Oracle fitting setup | Posterior RMSE after 1,500 steps |
|---|---:|
| One M per latest claim, ordinary gradient | 0.06891 |
| One M per latest claim, smooth-choice gradient | 0.06727 |
| Separate M for every PBS, ordinary gradient | 0.04662 |
| Separate M for every PBS, smooth-choice gradient | 0.05605 |

Initial error was 0.20215. Allowing a distinct matrix at each PBS helps more
than this gradient change. This supports investigating conditional structure,
but these oracle fits **do not generalize** and are not playable-policy results.
The larger gap to held-out errors around 0.2 also makes data/generalization a
central issue. A bounded row/column potential adjustment reaches roughly 0.075
in a separate per-PBS capacity fit, but its learned generalization is weak.

### Next finite probe: two-sided continuation choices

Instead of an external neural range gate, test a small fixed Bayesian game:
the acting hand chooses exact CALL or CONTINUE; the opposing hand chooses
between two learned latent responses to CONTINUE. Each response has its own
bounded matrix per claim. Neither choice sees the opponent's actual hand.
CALL has identical exact utility under both response modes. These latent
choices are **not extra literal poker plies**.

Solve this tiny game using batched alternating CFR+ and a linear average,
then obtain both value vectors from the same average profile. Ranges affect
the solution endogenously, while the payoff matrices remain fixed. Checks
cover collapse to ordinary M when the two modes coincide, explicit joint
payoff contraction, zero sum, seat swap, range scaling, eager/graph parity,
inner-game gap, and 32/64/128-update timings.

The initial fitting probe differentiates payoffs at the solved profile,
holding its strategies fixed. This is an **approximate regression gradient**,
not an exact derivative of equilibrium hand values. First test capacity on
saved labels, then history-held-out generalization. No production solver or
playable policy uses this structure yet. No large opening build is authorized
by a favorable training error alone.

One metadata-path error interrupted the broader-data fitter before training;
it was fixed and only that phase was resumed. All 1,024 collected labels were
retained. No data recollection or frozen-policy changes were required.

### Matched two-sided model check

The first two-sided fit improved fresh-panel RMSE to 0.1544 but worsened the
original frontier panel to 0.2168. Its loss differed from the earlier fits, so
that comparison alone could not establish a structural gain. A matched screen
uses MSE for both models, identical sample streams, Adam 0.0003, original-M
regularization 0.001, and 8,000 updates. Three seeds each test ordinary M and
the two-sided game, with/without the auxiliary continuation lower-bound loss.
Only the first seed's four selected model files are kept; other seeds retain
metrics, limiting additional disk use.

The next decision check integrates the two response choices directly into
the outer CFR engine. It does **not** run 64 nested inner updates at every
search leaf/update. Both leaf choices retain regrets and own-reach-weighted
averages; both seats' restricted best responses include their latent choices.
This is still an experimental engine: no growth-state transfer or frozen
production-policy replacement has been enabled.

The same-history data also enables an important structural test: change only
the acting player's reach vector, keeping the opponent's vector fixed. A
single fixed M leaves every acting-hand value unchanged; a genuinely
strategic continuation need not. Measure teacher changes, model changes and
the best possible error of any own-range-invariant predictor on those pairs.
This separates an architectural restriction from a generic fitting failure.

For intuition, consider two possible acting hands, one opponent hand, and
CALL worth -1. The opponent has two continuation responses:

| Acting hand | Response L | Response R |
|---|---:|---:|
| Hand A | +1 | -1 |
| Hand B | -1 | +1 |

If the acting range is 90% A, the opponent chooses R; if it is 90% B, the
opponent chooses L. The values of A and B therefore change even though the
opponent's hand distribution is unchanged. A single fixed payoff matrix
cannot reproduce both cases. A tiny fixed game with opponent choices can.
This is the motivation for endogenous range dependence; no actual opponent
hand is revealed and no neural range gate is needed.

![Matched continuation model fitting curves](../../figures/pbs_context_matched_20261126.png)

The figure shows all sampled fitting checkpoints. Its bands are the range
across fitting seeds using the same held-out histories, not confidence bounds
on playing strength. Current numerical results are mirrored below.

Live status: <http://localhost:18113/context>.

### Results through 20:12 UTC: conditional models still need better decisions

Across three matched seeds, the two-sided model without auxiliary loss
consistently selects 8,000 updates and reaches fresh-panel RMSE
0.1457/0.1468/0.1475. Selected ordinary-M fits reach
0.1644/0.1640/0.1647, but select 2,000 updates on the original holdouts.
**At an equal 8,000 updates the dense baseline also improves on the fresh
panel, to about 0.153; the structural advantage is smaller than the selected
checkpoint comparison suggests.** The plot displays this distinction.

For the first seed, a history-clustered bootstrap estimates fresh encountered-
range RMSE improvement of 0.0203 [0.0061,0.0384] versus its selected dense fit.
This uses 51 histories and a reused research holdout; it is not a confirmatory
test. The original frontier panel instead worsens by 0.0107, with its interval
including zero. The auxiliary version has no convincing fresh-panel advantage.

On own-range-only changes, the teacher acting-hand values move by 0.0600 RMSE
on the original range panel and 0.0361 on the broader panel. Dense M moves by
essentially zero, as required mathematically. Its unavoidable actor-value
error on these paired examples is at least 0.0278/0.0172. The two-sided model
does move, but its **change-prediction error is not better** than the invariant
baseline. The fresh absolute-fit gain therefore does not demonstrate that it
has learned the desired sensitivity correctly.

The first-action tests remain mixed:

| Model | Original 15-root regret | Fresh 24-root regret |
|---|---:|---:|
| Original M | 0.003363 | 0.002060 |
| Matched dense refit | 0.003568 | 0.002037 |
| Two-sided, no auxiliary loss | 0.003884 | 0.002549 |
| Two-sided, auxiliary loss | 0.003489 | 0.001965 |

These are mean utility losses against fixed deeper-teacher action values,
not whole-game gaps. The fresh panel uses real encountered ranges from
24 held-out histories, emphasizing ply4. The absolute differences are small
and the best predictive model is not the best decision model. No large
opening build is justified by these results alone.

### Efficient implementation of the two-sided leaf

The initial PyTorch research engine was 4--5 times slower than ordinary M.
Fused input/averaging and output/regret kernels, with a grouped three-matrix
product, improve it by 3.79--4.74 times. Measured per-update costs:

| Actor / last claim / batch | Ordinary M | Fused two-sided | Relative cost |
|---|---:|---:|---:|
| P1 / 20 / 1 | 3.022ms | 3.537ms | 1.17x |
| P2 / 30 / 4 | 2.983ms | 3.549ms | 1.19x |
| P1 / 50 / 16 | 1.467ms | 1.581ms | 1.08x |

Both normalized value and best-response checks pass against the unfused
reference. Maximum normalized value difference was 8.8e-6; maximum policy
RMS difference was 3.95e-5. This is a validated implementation improvement,
not evidence of improved playing strength. Existing frozen policy code is
unchanged.

### Richer teacher targets are nearly free after a solve

Instead of retaining only two averaged hand-value vectors, reconstruct the
**joint payoff matrix of the frozen solved profile**. For every terminal or
abstract frontier outcome, its probability factors into each player's
strategy reach. Group by payoff matrix and accumulate the outer products
with matrix multiplication. Deck compatibility is applied when contracting
the resulting matrix with a PBS; it is not embedded in its conditional payoffs.

Two four-PBS checks, one from each seat, used about17,866 public edges:

| Actor | Teacher solve | Full matrix extraction | Maximum value reconstruction error |
|---|---:|---:|---:|
| P1 | 15.97s | 0.073s | 4.17e-7 |
| P2 | 14.96s | 0.054s | 2.98e-7 |

Each PBS supplies 246 x246 = **60,516 payoff entries**, versus492 averaged
values. These are not60,516 independent observations or equilibrium values
at other beliefs: they describe one frozen approximate teacher profile.
Off-range behavior can be poorly trained, so weighting/coverage still matter.
Float16 storage needs121,032 bytes per PBS; on these checks, re-averaging the
rounded matrices changed posterior values by only1.8e-5--2.6e-5 RMSE.

This gives a concrete data improvement to investigate: train on strategic
payoff structure, rather than asking492 numbers to identify60,516 matrix
entries indirectly. It also makes **cross-payoffs between real teacher
strategies** cheap to recover.

### Final small probe: real teacher strategy banks

For four latest-claim/actor cases, choose a training history and a different
held-out history. Select the16k-edge public tree using training ranges only;
solve each PBS independently for1,024 updates on that fixed tree. Two
training-range teacher profiles provide two complete frozen strategies per
player. Reconstruct their four cross-payoff matrices. The compressed leaf
game is then CALL/two actor modes versus two opponent modes. It has no
neural gate and no matrix fitting; the PBS affects its equilibrium through
the players' choices.

Test the resulting values on all four range configurations of the held-out
history. This is a small test of a more structured, range-responsive
continuation representation. It does not yet measure a full policy or prove
scalability, and the teacher still has approximate M at its distant leaves.

### Strategy-bank warning: its own tiny gap is not enough

The four local tests did not justify promoting a two-strategy bank. Values
were sometimes much closer to the teacher and sometimes worse. More
decisively, reconstructing the bank's **realization-weighted behavioral
mixture** and attacking it in the entire larger teacher tree exposed large
weaknesses at the held-out history. This reconstruction reproduced the
compressed game's values within 7.8e-7, so the result is not from naively
averaging behavior probabilities.

| Actor / last claim | Original-M held-out value RMSE | Bank held-out value RMSE | Mean larger-tree gap at held-out ranges |
|---|---:|---:|---:|
| P1 / 13 | 0.0980 | 0.1543 | 0.6399 |
| P1 / 24 | 0.3140 | 0.2197 | 0.7232 |
| P2 / 27 | 0.1843 | 0.2749 | 0.5672 |
| P1 / 41 | 0.1660 | 0.0265 | 0.0343 |

Gaps here are **local [-1,+1] utility units**, not whole-game percentage
points. The bank's own restricted gaps were below 1e-5, while the larger
teacher-tree gaps were much greater. Even accurate aggregate values or a
solved tiny menu can conceal missing responses. Only two profiles from one
training history provide poor strategic coverage at a different PBS. This
supports the user's data-coverage concern and argues against simply adding
latent modes without representative supervision and a stronger local test.

### Next matched data experiment

Collect 512 fresh independent solves: 128 histories drawn reproducibly from
the broader panel, retaining all four range configurations. Each uses the
same 512-update, 16k-extra-edge teacher recipe. Recover its full payoff matrix,
both hand-value vectors, and first-action values; validate their contraction
agreement before saving. Batch up to 16 with the same actor/latest claim.
Store payoff/action arrays in float16 after float32 correctness checks.

Then compare, at the same learning rate, sample stream and 8k-update budget:

1. **Dense M, vector targets:** the usual two averaged value vectors.
2. **Dense M, payoff targets:** direct supervision of every compatible entry.
3. **Hand-gated two-expert M, payoff targets.**
4. **Four-global-expert M, payoff targets.**

The matrix loss is half true PBS joint-probability weighting and half
compatibility-only deal weighting; the vector control retains the established
half posterior/half supported-hand weighting. Thus this compares supervision
recipes, not just a loss rescaling. All arms retain the original-M prior
regularizer. Select on held-out **value-vector** RMSE, report encountered
ranges separately, and retain the old frontier set as an external diagnostic.
All variants of a history stay in one fold. No full-game policy strength is
inferred from these fits. Completed batches and selected models are preserved;
no old artifacts are deleted.

### 20:55 UTC: stronger checks and a concrete fitting discontinuity

All 512 dense-labelled PBSs were collected in 482.6 seconds. The matched
8k-update fits did **not** establish a better model. Vector supervision reached
held-out RMSE 0.18544. Payoff supervision selected an early 500-update checkpoint
at 0.18828; continuing to 8k worsened it to 0.30085. Conditional experts followed
the same pattern. Removing off-posterior payoff weighting reduced this damage,
but did not remove it: at 4k updates, posterior-only matrix fitting had held-out
value RMSE 0.22229, versus 0.23707 with mixed weighting and 0.18544 for vectors.
The corresponding training errors were 0.14119, 0.14100 and 0.10407. This is not
evidence that dense payoff extraction is wrong; it shows that fitting frozen
profile entries is a different objective from predicting optimized values.

The 24-root first-action tests barely separated the models. A stronger test
replaced each candidate's first two plies in a common larger teacher profile
and computed exact best responses **within that restricted teacher tree**.
On 12 roots, mean local gaps were 0.07179 (original), 0.07545 (vector refit),
0.07147 (matrix refit), and 0.07110 (conditional matrix). The teacher itself
averaged 0.000418. These are local utility units, not whole-game percentages;
the fixed common continuation also limits what this test establishes. There
is no convincing new-model win here.

An additional target-semantic audit found a useful problem:

1. A separate reconstructed teacher matrix at each PBS reproduces its labels
   with posterior RMSE 0.0000199 after float16 storage.
2. Wrapping that same matrix in a freshly optimized CALL-versus-M choice raises
   RMSE to **0.03886**: actor error 0.000422, opponent error 0.05496.
3. This is not mainly quantization. Two fresh float32 batches showed the same
   effect, despite raw reconstruction errors below 8e-8.
4. The finite teacher profile is often almost indifferent between CALL and
   its mixed continuation. A small actor-value shortfall causes the hard
   envelope to replace the entire row by CALL, substantially changing the
   opponent's conditional hand values while scarcely changing actor value.

A bounded, PBS-specific upward row adjustment can make the teacher profile
feasible as a continuation option at the generating PBS. With a 0.0001 margin,
the average actor-value lift was only 0.0001305 and envelope error fell to
0.000802. This is an **oracle label-consistency diagnostic**, not a deployed
policy improvement or permission to add favorable value bias everywhere.
It suggests that preserving the teacher's relevant mixed choices, or handling
near-indifference explicitly during supervision, deserves attention. It does
not explain all generalization error, which remains much larger.

A minimal example explains the asymmetry. Suppose there is one acting hand,
two equally likely opponent hands, CALL payoffs `(1, -1)`, and continuation
payoffs `(0, 0)`. Both actions give the actor expected value zero. Continuing
gives the opponent hand values `(0, 0)`; calling gives `(-1, 1)`. Perturbing
both continuation entries to `-0.0001` makes a hard optimizer choose CALL.
The actor's best value hardly changes, but the opponent's conditional vector
changes dramatically. This is a discontinuity in the optimized profile,
not an arithmetic error in blocker weighting or matrix contraction.

The first four-row numerical probe initially hit a loader assertion requiring
both training and validation folds. That loader was inappropriate for a pure
numerical check; the diagnostic now constructs its tensors without a split.
The corrected float32 checks completed successfully. Production solvers and
saved policies were not changed.

![Matched supervision curves and local decision test](../../figures/pbs_supervision_audit_20261126.png)

### Concentrating supervision before adding more model complexity

The broad panel spreads relatively few independent beliefs over many claims.
The next finite study holds one latest claim, acting seat and 16k-extra-edge
teacher tree fixed. It creates 640 valid PBSs by mixing and mildly tilting
empirical reach vectors: 512 training positions and 128 fresh sampling seeds
for validation. Tree selection uses training positions only. Each teacher is
solved independently for 512 CFR updates; two batches continue to 1,024 to
measure convergence. Batched collection uses 32 PBSs together.

Compare dense M, four conditional experts, and a two-sided continuation game
on the same 512-position training set. Fit the conditional model on 128
positions too, to isolate the effect of more data. All fits use the same loss,
8k updates, Adam at 0.0003 and a small original-M regularizer. Save compact
single-claim models rather than duplicate entire matrix collections.

**Limitation:** this is interpolation over new beliefs drawn from the same
empirical range bank, not generalization to unseen anchor histories. Its
purpose is to distinguish inadequate data per claim from representational or
optimization limitations before paying for another whole-game policy build.

### 21:20 UTC: a more useful structure, and why the gate tests were misleading

The concentrated study selected claim 26, P1 to act, with a bank of 13 real
histories. It collected all 640 independent labels in about 6.6 minutes on
one 17,369-edge tree. Doubling teacher iterations changed values by 0.00324
and 0.00290 RMSE on the two convergence batches.

The single-M fit reached validation RMSE 0.10469. Four conditional experts
reached 0.10420 with 128 training PBSs and 0.10366 with 512. Inspecting the
gates revealed that both had **collapsed to essentially one constant expert**:
mean gate entropy about 1e-6, and probabilities approximately `(0,0,1,0)`.
The expert matrices differed; routing had stopped using that difference.
This explains why these particular conditional models resembled one M and
prevents interpreting their failure as evidence against PBS conditioning.

I tested fixed soft routing using eight principal components and four
centroids derived **only from training inputs**, plus a version with a bounded
learned correction to those routing logits. Both used every expert and varied
substantially across ranges. They improved interpolation only modestly and
did not improve the fresh real-range test below. Preventing collapse alone
was insufficient; those partitions need not reflect strategic distinctions.

The more promising representation is a **small learned zero-sum continuation
game**. Exact CALL remains available. Each acting hand chooses among CALL and
several abstract continuation modes; each opposing hand chooses a response
mode without observing the acting hand. Every mode pair has a bounded hand-pair
payoff matrix. Both ranges affect the equilibrium of this little game. There
is no neural routing gate, and its payoffs are fixed during the solve.

These are learned abstract actions, not guaranteed executable real-game
strategies. Training still uses approximate gradients holding the solved
average profile fixed. Consequently, a solved tiny game or a lower fitting
error does not certify real-game safety or strength.

| Continuation structure | Held-out interpolation RMSE at 8k fit updates |
|---|---:|
| Single M | 0.10469 |
| Four conditional experts | 0.10366 |
| One actor continuation / two opponent responses | 0.09595 |
| Two actor continuations / one opponent response | 0.08944 |
| Two actor continuations / two opponent responses | 0.08404 |
| Four actor continuations / four opponent responses | 0.07844 |
| Four fixed-routed experts | 0.10195 |
| Four routed experts with bounded learned adjustment | 0.09973 |

The new packed solver shares each matrix across the PBS batch and uses GEMM
over hand/action axes. The three richer-game fits each took about 45--49
seconds for 8k updates. Its two-response special case matched the earlier
solver within 3.7e-6; seat swapping and posterior zero sum passed. Raising
inner solving from 64 to 256 iterations changed the selected two-by-two and
four-by-four errors only to 0.08431 and 0.07863. Their mean restricted-game
gaps were 4.7e-6 and 1.2e-5, respectively. Those gaps check the tiny solver,
not exploitability of a poker policy.

![Concentrated-data learning curves](../../figures/pbs_density_20261126.png)

### Fresh real beliefs: the improvement is not limited to synthetic mixtures

To test transfer, I selected 32 real PBSs uniformly from 111 available histories
outside the 13-history fitting bank, before scoring any model. Neither their
inputs nor their new labels entered the concentrated fit. Fresh 1,024-update
teachers used the training-selected tree recipe; collection took 45 seconds,
with mean local teacher gap 0.0002605. This is still one claim and one approximate
teacher game, not a whole-game validation.

| Model | Fresh real-range posterior RMSE |
|---|---:|
| Original M | 0.19218 |
| Single M refitted on the concentrated data | 0.16518 |
| Conditional four-expert refit | 0.16092 |
| One actor continuation / two opponent responses | 0.15015 |
| Two continuations / two responses | **0.13601** |
| Four continuations / four responses | **0.13467** |
| Fixed soft routing | 0.17654 |
| Soft routing with bounded learned adjustment | 0.17534 |

The two-by-two game reduces error by **17.7% over the matched single-M refit**;
the four-by-four reduces it by 18.5%. Paired history-bootstrap RMSE differences
versus the refit are -0.02917 [-0.04766, -0.01358] and -0.03050
[-0.05149, -0.01295]. Four-by-four versus two-by-two is unresolved:
-0.00133 [-0.00737, +0.00432]. These are exploratory predictive intervals.
They do not establish a win-rate gain, and the 32-history panel is small.

**Current candidate:** two continuations against two responses is the economical
structure to take forward. The four-by-four game is a capacity comparison.
This result supports both parts of the user's intuition: better coverage helped
the single M, and a representation that responds strategically to both ranges
improved further on the same data.

The 8k learning curves were still falling, so the final finite check extends
both small-game fits to 32k updates on unchanged data and settings. The cheap
first 8k is reproduced from scratch to retain continuous Adam/sampling state;
older selected models stay intact. Select using same-family validation only,
report the fresh real-range panel without using it for checkpoint selection,
and retain compact resumable files. Full-policy integration and strength
evaluation remain outstanding; no production policy has been replaced.

One final equal-parameter control gives the actor four continuation modes and
the opponent only one, using the same four payoff matrices as the two-by-two
game. It receives the same 32k fitting budget and the same data. This separates
the benefit of more actor options from the benefit of allowing an opponent
response. The earlier one-by-two versus two-by-two comparison changed both
model capacity and game structure, so it cannot settle that question alone.

![Longer fits on unchanged data](../../figures/pbs_small_game_extended_20261126.png)

### 21:38 UTC: final budget and capacity checks

Each small-game arm received 32,000 fitting updates on the same 512 training
PBSs. Checkpoint selection used the separate 128-position interpolation set.
The following results reevaluate selected checkpoints with 256 inner CFR+
updates on the 32 fresh real PBSs. No new labels were needed for this check.

| Continuation model | Payoff matrices | Fitting budget | Fresh real-range RMSE |
|---|---:|---:|---:|
| Single M refit | 1 | 8k | 0.16518 |
| Four actor choices / one opponent response | 4 | 32k | 0.14401 |
| Two actor choices / two opponent responses | 4 | 32k | **0.12978** |
| Four actor choices / four opponent responses | 16 | 32k | 0.12510 |

The **fair equal-parameter comparison** is two-by-two versus four-by-one:
RMSE difference **-0.01423**, paired history-bootstrap 95% interval
**[-0.02461, -0.00285]**, a 9.9% relative reduction. The gain is not explained
solely by adding more actor actions or fitting longer. The four-by-four versus
two-by-two difference remains unresolved: -0.00468 [-0.01336, +0.00254].
These are exploratory prediction intervals after several model comparisons,
not confirmatory policy-strength intervals.

The two-by-two model's 21.4% reduction relative to the single-M refit mixes
architecture and fitting budget; use the earlier matched 8k result (17.7%)
to isolate that comparison more cleanly. The selected two-by-two checkpoint
is at 24k; four-by-four is at 32k. Both final resumable states and the earlier
8k selected models are retained. The equal-budget small-game fits take minutes,
so fitting itself is inexpensive once useful labels are available.

#### What this suggests about data and architecture

1. **Generate several independently solved PBSs per public situation.**
   Reaveraging one frozen teacher profile at new ranges cannot teach how
   strategy itself changes with those ranges. Our concentrated study makes
   this dependence learnable and testable.
2. **Hold out real range families, not only perturbation seeds.** The first
   128-position validation set measures interpolation within the fitting
   range bank. The separate 32 real PBSs expose transfer problems that this
   easier split misses; the routed-expert models are an example.
3. **Let both players adjust inside the continuation approximation.** Exact
   CALL plus a small learned zero-sum game is the best current structural
   lead. Its payoffs stay fixed during a solve; changes in the two ranges
   change the equilibrium choices. It does not need a neural network to
   select an expert.
4. **Validate the resulting policy before scaling collection.** Better
   conditional-value fits can still distort decisions or handoffs. The
   earlier dense-payoff supervision experiments already demonstrated this.

#### Next decisive experiment

Use two-by-two as the economical candidate. First integrate its leaf actions
into the outer CFR solver, updating their regrets alongside the other nodes;
avoid running a separate 64-iteration inner solve at every leaf on every
outer iteration. Validate against the standalone small-game solver and time
its memory/throughput. Then collect multiple real range families at a modest
set of frontier claims and fit both a single-M control and the small game on
the same labels and budget. Compare matched policy solves, followed by the
same own-D1/min-raise attackers. Keep a fresh test panel untouched by model
selection.

This has **not** yet been implemented for the two-by-two model or scored as a
whole-game policy. The existing one-by-two integrated solver is a starting
point. The 559 MiB disk margin also precludes casually building another large
opening artifact. Existing policies and all earlier results remain intact.

<!-- LIVE_CONTEXT_RESEARCH -->

## Live research results

Last mirrored 2026-11-26T21:40:10Z; stage **small_game_final_check_complete**.

Finite concentrated-data and compute-scaling tests complete. No whole-game policy promoted.

| Data / model | Fit update | Expanded posterior RMSE | Frontier posterior RMSE | Range-panel posterior RMSE | Fresh-data posterior RMSE | Range-sensitivity RMSE |
|---|---:|---:|---:|---:|---:|---:|
| anchored / dense_aux | 2000 | pending | 0.2054 | 0.2138 | 0.1749 | 0.1494 |
| anchored / row2_aux | 1000 | pending | 0.2064 | 0.2125 | 0.1775 | 0.1499 |
| broader / dense_aux | 2000 | pending | 0.2061 | 0.2140 | 0.1743 | 0.1503 |
| broader / row2_aux | 2000 | pending | 0.2060 | 0.2143 | 0.1737 | 0.1503 |
| broader / potential_aux | 2000 | pending | 0.2001 | 0.2211 | 0.2048 | 0.1521 |
| choice_gradient / dense_aux | 250 | pending | 0.2049 | 0.2093 | 0.1775 | 0.1411 |
| choice_gradient / row2_aux | 1000 | pending | 0.2074 | 0.2129 | 0.1747 | 0.1498 |
| independent / dense_aux | 0 | pending | 0.2111 | 0.2183 | pending | 0.1434 |
| independent / row2_aux | 0 | pending | 0.2129 | 0.2198 | pending | 0.1472 |
| independent / potential_aux | 0 | pending | 0.2269 | 0.2263 | pending | 0.1609 |
| multirange / dense | 0 | 0.2745 | 0.2111 | 0.2183 | pending | 0.1434 |
| multirange / dense_aux | 250 | 0.2506 | 0.1980 | 0.2118 | pending | 0.1526 |
| multirange / ranges_aux | 250 | 0.2503 | 0.2025 | 0.2123 | pending | 0.1538 |
| multirange / global4_aux | 250 | 0.2464 | 0.1963 | 0.2096 | pending | 0.1468 |
| multirange / row2_aux | 250 | 0.2485 | 0.1998 | 0.2088 | pending | 0.1503 |
| prior / dense | 0 | 0.2745 | 0.2111 | pending | pending | pending |
| prior / dense_aux | 250 | 0.2442 | 0.2005 | pending | pending | pending |
| prior / ranges_aux | 250 | 0.2438 | 0.2053 | pending | pending | pending |
| prior / global4_aux | 250 | 0.2414 | 0.2008 | pending | pending | pending |
| prior / row2_aux | 4000 | 0.1652 | 0.1992 | pending | pending | pending |
| range_focus / dense_aux | 250 | 0.2559 | 0.2074 | 0.2171 | pending | 0.1541 |
| range_focus / row2_aux | 2000 | 0.1893 | 0.2067 | 0.2087 | pending | 0.1604 |
| small_lr / dense_aux | 0 | pending | 0.2111 | 0.2183 | pending | 0.1434 |
| small_lr / row2_aux | 250 | pending | 0.2093 | 0.2156 | pending | 0.1485 |
| small_lr / potential_aux | 0 | pending | 0.2269 | 0.2263 | pending | 0.1609 |

Independent labels completed: 256 / 256.

Broader independent panel: 1024 / 1024 labels.

Two-sided leaf **capacity**, selected step 1500: all posterior RMSE 0.07897.

Two-sided leaf **generalization**, selected step 3000: frontier posterior RMSE 0.21685; range_panel posterior RMSE 0.20380; fresh posterior RMSE 0.15436.

### Matched two-sided continuation screen

Same MSE loss, sampling stream, learning rate and update budget. Auxiliary lower-bound loss is a separate factor. Seeds test fitting variability, not independent validation data.

| Model / seed | Selected step | Frontier RMSE | Range-panel RMSE | Fresh-panel RMSE | Range sensitivity |
|---|---:|---:|---:|---:|---:|
| dense_aux0_seed261126 | 2000 | 0.2052 | 0.2005 | 0.1644 | 0.1396 |
| dense_aux1_seed261126 | 2000 | 0.2068 | 0.2107 | 0.1705 | 0.1506 |
| game_aux0_seed261126 | 8000 | 0.2158 | 0.2016 | 0.1457 | 0.1445 |
| game_aux1_seed261126 | 2000 | 0.2073 | 0.2077 | 0.1642 | 0.1404 |
| dense_aux0_seed271126 | 2000 | 0.2066 | 0.2002 | 0.1640 | 0.1397 |
| dense_aux1_seed271126 | 2000 | 0.2040 | 0.2102 | 0.1704 | 0.1488 |
| game_aux0_seed271126 | 8000 | 0.2125 | 0.1980 | 0.1468 | 0.1432 |
| game_aux1_seed271126 | 2000 | 0.2044 | 0.2014 | 0.1636 | 0.1362 |
| dense_aux0_seed281126 | 2000 | 0.2055 | 0.2010 | 0.1647 | 0.1395 |
| dense_aux1_seed281126 | 2000 | 0.2058 | 0.2104 | 0.1708 | 0.1485 |
| game_aux0_seed281126 | 8000 | 0.2086 | 0.1942 | 0.1475 | 0.1426 |
| game_aux1_seed281126 | 8000 | 0.2038 | 0.2056 | 0.1506 | 0.1528 |

### Dense payoff supervision

Collected 512 / 512 independently solved PBSs with full payoff targets.

| Model / target | Selected update | Held-out vector RMSE | Encountered-range RMSE | Original-frontier RMSE |
|---|---:|---:|---:|---:|
| dense_vector | 4000 | 0.1854 | 0.1982 | 0.2149 |
| dense_matrix | 500 | 0.1883 | 0.1982 | 0.2095 |
| row2_matrix | 500 | 0.1892 | 0.1989 | 0.2105 |
| global4_matrix | 500 | 0.1887 | 0.1983 | 0.2058 |

### Matched supervision: local decisions

Same 24 held-out roots and saved float32 teacher action values. Lower is better; this diagnostic can miss errors in mixing proportions.

| Model | Roots | Mean action regret |
|---|---:|---:|
| original | 24 | 0.002060 |
| dense_vector | 24 | 0.002018 |
| dense_matrix | 24 | 0.001997 |
| global4_matrix | 24 | 0.001984 |

### Stronger local check: common teacher continuation

Replace the first two plies of a larger teacher profile with each candidate, then compute both best responses in that larger restricted tree. The remaining teacher policy is fixed. These are local utility-unit gaps, **not whole-game exploitability**.

| Model | Roots | Mean local gap |
|---|---:|---:|
| original | 12 | 0.071790 |
| dense_vector | 12 | 0.075449 |
| dense_matrix | 12 | 0.071472 |
| global4_matrix | 12 | 0.071097 |

### Saved-data loss-weighting audit

Latest update from each matched arm. Matrix RMSE is weighted by the actual joint hand posterior. All models reuse the same exploratory validation histories.

| Loss / model | Update | Train value RMSE | Held-out value RMSE | Held-out matrix RMSE |
|---|---:|---:|---:|---:|
| vector | 4000 | 0.1041 | 0.1854 | 1.2830 |
| posterior_matrix | 4000 | 0.1412 | 0.2223 | 1.2206 |
| mixed_matrix | 4000 | 0.1410 | 0.2371 | 1.1730 |
| conditional_posterior_matrix | 4000 | 0.1400 | 0.2209 | 1.2360 |

### Concentrated-data test

Latest claim 26, actor 1; 640 / 640 labels collected on one fixed 17,369-edge teacher tree.

Validation has fresh mixture/tilt seeds from the SAME empirical range bank, not unseen anchor histories or a whole-game test.

| Model / training PBSs | Selected update | Train RMSE | Held-out RMSE |
|---|---:|---:|---:|
| dense_512 | 8000 | 0.0970 | 0.1047 |
| conditional_128 | 8000 | 0.0858 | 0.1042 |
| conditional_512 | 8000 | 0.0954 | 0.1037 |
| game_512 | 8000 | 0.0867 | 0.0959 |
| actor2_opponent1 | 8000 | 0.0845 | 0.0894 |
| actor2_opponent2 | 8000 | 0.0761 | 0.0840 |
| actor4_opponent4 | 8000 | 0.0714 | 0.0784 |
| routed_fixed | 8000 | 0.0915 | 0.1019 |
| routed_residual | 8000 | 0.0853 | 0.0997 |

### Fresh real-range transfer test

32 real PBSs from histories outside the concentrated fitting range bank. Fresh 1,024-update teachers use the training-selected tree recipe. Predictive accuracy only; no new policy fit or whole-game score.

| Model | RMSE | Change vs original [paired 95% interval] |
|---|---:|---:|
| original | 0.1922 | 0.0000 [0.0000, 0.0000] |
| dense_512 | 0.1652 | -0.0270 [-0.0497, -0.0032] |
| conditional_512 | 0.1609 | -0.0313 [-0.0531, -0.0083] |
| game_512 | 0.1501 | -0.0420 [-0.0627, -0.0198] |
| actor2_opponent2 | 0.1360 | -0.0562 [-0.0724, -0.0409] |
| actor4_opponent4 | 0.1347 | -0.0575 [-0.0737, -0.0426] |
| routed_fixed | 0.1765 | -0.0156 [-0.0412, 0.0113] |
| routed_residual | 0.1753 | -0.0168 [-0.0423, 0.0097] |

### Longer fitting on the same data

Checkpoint selection uses the 128 same-family validation PBSs. The fresh real-range set is reported as a diagnostic only. Earlier 8k artifacts are preserved.

| Model | Fitting update | Training RMSE | Same-family validation RMSE | Fresh real-range RMSE |
|---|---:|---:|---:|---:|
| actor2_opponent2 | 0 | 0.1781 | 0.1715 | 0.1919 |
| actor2_opponent2 | 8000 | 0.0761 | 0.0840 | 0.1351 |
| actor2_opponent2 | 16000 | 0.0695 | 0.0783 | 0.1377 |
| actor2_opponent2 | 24000 | 0.0671 | 0.0768 | 0.1285 |
| actor2_opponent2 | 32000 | 0.0658 | 0.0769 | 0.1282 |
| actor4_opponent4 | 0 | 0.1781 | 0.1718 | 0.1922 |
| actor4_opponent4 | 8000 | 0.0714 | 0.0784 | 0.1354 |
| actor4_opponent4 | 16000 | 0.0627 | 0.0723 | 0.1321 |
| actor4_opponent4 | 24000 | 0.0600 | 0.0687 | 0.1251 |
| actor4_opponent4 | 32000 | 0.0576 | 0.0683 | 0.1255 |
| actor4_opponent1 | 0 | 0.1802 | 0.1735 | 0.1941 |
| actor4_opponent1 | 8000 | 0.0793 | 0.0843 | 0.1429 |
| actor4_opponent1 | 16000 | 0.0743 | 0.0796 | 0.1411 |
| actor4_opponent1 | 24000 | 0.0727 | 0.0787 | 0.1436 |
| actor4_opponent1 | 32000 | 0.0723 | 0.0794 | 0.1486 |

### Final selected models, checked with 256 inner updates

| Model | Fresh real-range RMSE | Acting-head RMSE | Opponent-head RMSE |
|---|---:|---:|---:|
| dense_512 | 0.1652 | 0.1192 | 0.2009 |
| actor2_opponent2 | 0.1298 | 0.0978 | 0.1553 |
| actor4_opponent4 | 0.1251 | 0.0944 | 0.1496 |
| actor4_opponent1 | 0.1440 | 0.1205 | 0.1642 |

### Held-out local decisions

Root action regret against frozen deeper teacher action values; not whole-game exploitability.

| Model | Roots | Mean root action regret | Seconds |
|---|---:|---:|---:|
| original | 15 | 0.00336 | 25.3 |
| dense | 15 | 0.00336 | 25.2 |
| dense_aux | 15 | 0.00344 | 25.3 |
| ranges_aux | 15 | 0.00347 | 104.6 |
| global4_aux | 15 | 0.00348 | 109.2 |
| row2_aux | 15 | 0.00335 | 107.1 |
| focus_dense_aux | 15 | 0.00348 | 25.3 |
| focus_row2_aux | 15 | 0.00233 | 107.2 |
