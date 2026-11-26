# Refreshing M from the overnight opening, and making it PBS-dependent

25 November 2026. **Authorized refit now running; execution log below.**
The original large-opening evaluation queue is paused. This document records
the reasoning, a concrete first refit experiment, and alternatives for a more
expressive continuation model.

## 1. Why this is the next question

The overnight 3.12M-edge opening has a CALL/M-game gap of 0.0495 pp at 4,096 updates
and 0.0172 pp at 8,192. Actual-play scores do not improve consistently between the
two. This points toward the continuation approximation and its relationship to
actual later play, rather than opening convergence alone. It does not isolate
matrix fitting, tree allocation, or handoff consistency as the sole cause.

Current M is the frozen cycle 21 table followed by the 4,000-update projected refit:
`artifacts/pbs_sog_learning_lab_20261121/matrix_fit_review_20261122/projected_payoff.pt`.
The overnight CFR updates did not train it. See the
[overnight results](2026-11-25_07-30-00_large_opening_overnight.md) and
[M explainer](../../explainers/learned_continuation_matrix_and_call.md).

Two hypotheses need separating:

1. **Training distribution:** the old M was fitted on different PBSs and smaller
   teacher searches. Refreshing supervision from the larger policy may help.
2. **Representation:** one fixed matrix per claim cannot express every
   continuation response to both ranges, even with unlimited fitting.

The PBS is retained in training records and used in the loss. What is absent
from M is a separate range-dependent payoff rule. For an acting hand h, its
prediction depends on the opponent's compatible range, but not on the actor's
overall range. In the real continuation, the latter changes how the opponent
responds. That is a genuine structural restriction.

There is an important qualification: for a fixed pair of continuation policies,
fixed public history and fixed pair of hands, the expected payoff is fixed.
A hand-pair matrix can represent that object without taking ranges as input.
PBS dependence becomes necessary when we want to represent continuation play
that adapts to the ranges, such as a new local equilibrium solve. Sharing one
matrix across histories with the same latest claim is another approximation.

## 2. Teacher identity and target meaning

Use the **overnight 8,192-update opening** as the first frozen teacher, with the
same frozen M, real-action strategy average and averaged CALL/M frontier actions.
The reason to choose 8k is its smaller residual in the approximate game, not a
claim that it has already beaten 4k in whole-game evaluations.

Teacher artifacts on the existing VM, under
`artifacts/pbs_sog_learning_lab_20261121/large_opening_20261125/`:

- `opening_8192/`: playable committed opening and handoff metadata;
- `checkpoint.pt.zst` plus its identity JSON: retained 8k solver state, including
  `sums` and `choice_sum` needed to reconstruct the full average profile;
- `manifest.json`: frozen source, topology and code identities.

Verify the checkpoint's counter and source hashes before using it. All teacher
extraction is read-only; do not destructively export the sole loaded teacher
state before collecting the necessary values.

### Important code distinction

`export_large_engine` saves playable real-action probabilities and **opponent
best-response handoff bounds**. Those bounds are not ordinary policy-value
targets. The playable export also does not retain the complete averaged
artificial CALL/M policy. The resumable checkpoint does retain it.

We must reconstruct the same reach-weighted average strategy, including the
frontier average, and evaluate that strategy. Do not substitute:

- the latest CFR iterate;
- a fresh greedy CALL/M choice at averaged beliefs;
- the average of per-iteration value vectors;
- the saved best-response bounds or gadget opt-out values.

These objects differ. This proposal deliberately distils the **saved average
profile in its approximate game**. It does not call those labels exact full-game
equilibrium values or values of recursively resolving to the end of the game.

## 3. First source of labels: work the overnight solve has already done

Consider a four-claim history h that the larger opening expanded through further
real decisions before eventually using CALL/M. The subtree below h contains
more information than asking the old M directly at h.

For each selected expanded public history:

1. Reconstruct both own-reach vectors x_h and y_h from the **same average
   policy**. Never average beliefs independently of their policies.
2. Use the known deal matrix D. The compatible joint weights are
   `D(i,j) * x_h(i) * y_h(j)`; this is not an independent product of marginal
   hand probabilities.
3. Back up the frozen subtree policy, with its averaged frontier CALL/M actions.
4. Convert counterfactual values to conditional values with opponent-compatible
   masses: P1 divides by `D @ y_h`, P2 by `D.T @ x_h`.
5. Save the two 246-hand vectors, ranges, actor, latest claim, full public history,
   teacher identity, reach weight, and remaining explicit subtree depth.

This yields 492 conditional targets per PBS without rerunning local CFR at each
selected history. It is not 60,516 separately supervised hand-pair values.

### Why this is not teaching M to copy itself

The teacher performs actual decisions beyond the candidate input h. The student
is asked to approximate that more detailed calculation with CALL/M at h.

At an **unexpanded** frontier, by contrast, the teacher has only its old CALL/M
game. Simply copying that output supplies no new continuation information.
Exclude such rows from the claimed stronger-label set, or explicitly mark them
as preservation/replay examples. Expansion alone also does not prove that the
teacher is correct: it still ultimately relies on old M.

### Initial sampling proposal

Start with **up to 8,192 unique expanded histories**, prioritizing public plies 4
and 6. Include useful odd-ply histories for the opponent-anchored later solves,
and report them separately. Do not manufacture duplicates to reach a quota.

- Half the sample budget: teacher average-play reach.
- One quarter each: histories highlighted by the two unilateral deviation-reach
  proposals already used in expansion.
- This is a **history sampling proposal**, not a change to the label's PBS:
  initial targets still use the frozen teacher profile's own x_h,y_h.
- Cap heavy concentration in one history/claim/depth stratum and record the
  sampling probabilities. Report naturally reach-weighted errors separately
  from errors on the deliberately oversampled diagnostic distribution.
- Split by public history before fitting; keep all variants of one history on
  the same side. Reserve 20% for validation.

The purpose is a cheap, informative first refit, not proof that 8k examples
exhaust the training need. Increase extraction if fitting/generalization curves
justify it. Cheap internal targets and stronger new frontier targets are separate
data sources, with separate error reports.

### Extraction efficiency

Use one bounded inspection/backup pass where feasible, gathering only selected
rows; do not call the solver separately for each history. Reuse the existing
fused tree operations. Release unnecessary current-regret/probability buffers
only in an independent analysis process after the averages are reconstructed.
Do not allocate every node's normalized targets or duplicate both full value
heads. Record loading, reach propagation, backup and output time separately.

Because teacher loading/inspection competes for VRAM with the active evaluator,
actual execution should use a deliberate pause/resume handoff when authorized,
not launch a competing CUDA process. This document does not perform that handoff.

## 4. Genuine current frontiers need additional work

Internal expanded histories are useful but are not automatically representative
of the unexpanded frontier where the new opening currently consults M. This
distribution gap must remain visible.

Proposed second phase: collect a small batch, initially **64 actual frontier
PBSs**, from the overnight policy's average play and selected deviations. Record
the actual x,y producing each PBS. Reuse existing matching later solutions only
if their complete policy and input identity are available.

There are two different possible targets; do not silently mix them:

| Target | What it measures | Main cost/limitation |
|---|---|---|
| Actual frozen overnight policy after handoff | How the deployed continuation fulfills the opening's expectation | Must evaluate both actual policies, with their separate resolving/gadget behavior; a gadget objective is not this value |
| Additional joint local solve at the supplied PBS | An improved approximate continuation value | Use the overnight solver, frozen M and comparable budgets, but this is a new teacher solve, not exact replay of the deployed policy |

For a first additional-search dataset, use the second target explicitly tagged
as `extra_joint_pbs_solve`: same optimized engine, up to 64k extra edges and 1,024
updates, terminal expansion where the existing cutoff permits. It is an
unprotected PBS solve with the supplied x,y, not a root gadget objective passed
off as a state value. A few matched 2,048-update probes establish whether the
targets are dominated by local solving error before scaling collection.

Use these rows as a separately reported addition to the internal-teacher fit.
If actual handoff mismatch is the concern, evaluate the first target on a
smaller diagnostic subset; a stronger new joint solve does not answer that
question by itself.

Batch compatible roots and reuse compiled topology buffers while keeping
distinct ranges. A shared topology is acceptable when documented; pooling
ranges or returning one value vector for all roots is not. Time 16 roots first.
The previous 18–25 s individual later-solve timings cannot be used to promise a
particular batch throughput. New labels, not Adam fitting, may dominate cost.

## 5. Refit procedure

Keep the current `ChoiceMatrixValue` architecture and explicit CALL action.
Initialize the student with M_old. Teacher policies and all labels remain frozen
throughout this first fit.

Proposed first settings, chosen to preserve the established projected recipe:

| Setting | Proposal |
|---|---|
| Optimizer | Fresh Adam for the new distribution; do not assume the frozen projected artifact contains optimizer state |
| Learning rate | 0.003 |
| Batch | 128 PBSs |
| New/replay | 64 new teacher rows + 64 valid historical replay rows |
| Updates | Up to 4,000; save/score at 0, 250, 1k, 2k, 4k |
| Loss | Two-head Huber; existing half-uniform/half-posterior hand weighting, with explicit compatible-support accounting |
| Regularization | Existing 0.001 mean squared correction from CALL |
| Projection | Clamp each M entry into [-1,+1] after every update |

Use historical replay only with known target conventions and available inputs;
do not import the legacy raw-fitting versus deployed-clipping mismatch. Preserve
the all-hands/counterfactual and posterior-weighted metrics separately. Validate
impossible-hand masks rather than allowing tiny denominators to invent labels.

Report:

- old and new M on the **same** held-out teacher data;
- both player heads and actor/opponent role, by ply and latest claim;
- posterior-weighted and uniform-compatible errors;
- CALL-versus-CONTINUE decision changes and errors on CONTINUE-selected hands;
- old-data regressions, payoff saturation, and differences between teacher and
  student row/column predictions;
- teacher CALL-floor violations and local deviations, especially for low-reach
  hands. A globally small root gap does not certify every internal policy row.

Do not repair an actor target below CALL by clipping that head alone: it can
break zero-sum compatibility. Flag it, check local policy regret/support, and
either improve the teacher or report the resulting approximation limitation.

## 6. Turning the refit into an actual policy comparison

Lower fitting error is not the final success criterion.

1. Keep the overnight **public tree fixed**, including its 3.12M edges.
2. Compare M_old and the selected M_new with the same 4,096-update solver budget,
   initialization and fresh-average window. If these differ from the saved 4k
   run, run the matched M_old solve too; do not mislabel historical scores as an
   exact control. Regrets may be a shared warm start, but old averages must not
   be silently mixed across different payoff games.
3. Export/verify new policies. Preserve the original M and policies unchanged.
4. Keep the established later 64k/1,024 search and commit-to-frontier rule. Use
   the chosen M consistently in each complete policy, including later solves.
   Thus this first test changes the continuation model across the policy; it
   does not isolate opening-M effects from later-M effects.
5. Evaluate both seats against own D1 and minimum-raise 1/2 then own D1, using
   matched public seeds and the existing action controls. Start 64/seat/panel
   as a screen; extend promising or unresolved comparisons to 256. Report
   individual win rates and paired changes, not only the combined gap.

The historical 8k/4k scores remain reference points. Prefer one bounded refit
test before restarting an indefinite learning loop. If it helps, regenerate
PBSs under the new policy and repeat: old teacher values are not refreshed
merely by taking more fitting steps.

## 7. What multiple M matrices means

This is not a requirement to hand-design disjoint categories such as "strong
range" and "weak range". One possible model has K bounded matrices per claim
and a small common-public-state gate:

$$
M_c(\beta)=\sum_{k=1}^{K}\alpha_k(\beta,c)M_{c,k},\qquad
\alpha_k\geq0,\quad\sum_k\alpha_k=1.
$$

For example, one PBS might receive weights `[0.8,0.2]` and another `[0.1,0.9]`.
Both still average over opponent hands explicitly, but their payoff matrix also
responds to the PBS. The same weights must be used for both value heads; the
gate cannot see the actual private deal or the sampled search randomness.

The gate and matrices could be fitted together using the same 492 targets.
Start with K=2, then 4 only if held-out evidence warrants it. Initialize near
M_old with small expert differences; exactly identical experts and symmetric
initialization can fail to differentiate. Include shrinkage toward the shared
base and report whether the gate actually uses multiple experts.

Possible inputs are both normalized reach vectors, or a compact summary of
blocker-corrected rank-count probabilities, pair/trips mass, range concentration
and last claim. Those summaries are lossy; compare against full range inputs on
the same saved dataset rather than presuming a hand-crafted split is adequate.
Describing a learned expert as "strong range" afterwards is interpretation, not
a constraint imposed on its meaning.

K=4 uses about 64 MiB for the payoff tables, but inference can require several
matrix contractions. Compute weighted contractions directly; never materialize
one 246×246 matrix per public frontier. The memory advantage disappears if we
store dense M(beta) for millions of leaves.

## 8. Can we still use CFR+?

**Yes. My earlier fixed-payoff warning was not a claim that belief-dependent
values prohibit CFR+.** It distinguishes three possible solver designs.

### A. Freeze a PBS-specific continuation game during each solve

1. Use a reference policy to obtain a reference PBS at each public frontier.
2. Select mixture weights there and freeze them for the inner solve.
3. Run the existing explicit CALL/M CFR+ against those fixed leaf payoffs.
4. At an outer refresh, recompute the reference PBSs/mixtures and solve again.

Different public histories, even with the same latest claim, can now have
different M matrices. Only K coefficients per frontier need storage. This is
still a fixed approximate game within each inner solve. During it, ordinary
range weighting of the frozen matrices continues to change as policies change.

The outer refresh is a new approximate game, so restart the played average;
retained regrets are an initialization, not a proof of convergence across the
refreshes. Monitor gate/PBS drift, use damping if needed, and do not claim the
outer process is globally convergent. This is the least disruptive way to test
whether PBS-specific M helps while retaining the existing inner solver.

### B. Treat the structured model as a belief-dependent value oracle

Update its predictions from the current or averaged PBS during the solve,
using a deliberate decomposition/averaging convention. ReBeL explicitly uses
changing PBS-dependent leaf values. Its CFR-AVG alternative and practical
modification are distinct; the paper leaves the modification's general
depth-limited guarantee open. See [ReBeL, section 5.1 and Appendix I](https://arxiv.org/html/2007.13544v2#A9).

For our proposed model this means auditing conditional-to-counterfactual value
conversion, both alternating player updates, reach-aware averages and handoff.
Shared bounded matrices make predictions coherent at a supplied PBS, but do
not by themselves make an arbitrary gate a correct equilibrium-value oracle.
An apparent residual computed with the current payoffs frozen would no longer
measure convergence of the whole dynamically changing system. CFR+ clipping
alone does not resolve that issue.

This route can retain the explicit CALL action. Start with the documented
current-PBS convention and exact small-game oracle checks before adding the
modified average-PBS calculation; our old validated modules are useful starting
points, not permission to mix target or policy-averaging conventions.

### C. Let both players choose continuation options inside a fixed small game

Keep a collection of fixed continuation-policy payoffs, with both players able
to select strategy options under specified information rules. The chosen mixes
then adapt to the PBS through optimization, rather than through a neural gate.
This can remain an ordinary fixed zero-sum leaf game suitable for CFR+.

It is a different object from gating among M tables: merely letting the actor
take whichever M is most optimistic does not model the opponent's adaptation.
This alternative needs a clear definition of both players' options, what they
observe, and how pairwise option payoffs are obtained. It is a later design
direction, not part of the first refit experiment.

## 9. Validation and decision criteria

Before production extraction/fitting:

- Reconstruct the saved 8k average and reproduce saved root behavior/value
  diagnostics within existing float32 tolerances.
- On a small terminal tree, check extracted per-hand values against explicit
  hand-pair evaluation. Check zero sum using the compatible joint posterior.
- Verify actual-policy backup differs from BR backup where expected; never use
  a `bounds` array as a value-label shortcut.
- Check that an unexpanded frontier produces only the old-model label, and
  that a selected expanded history actually includes additional real decisions.
- Check whole-history train/validation separation, support masks and consistent
  actor-relative orientation in both seats.
- Fit with identical inputs/targets for before/after reports; projection and
  inference must use the same bounded payoff matrices.

Success of the first refit requires a coherent held-out improvement and then
evidence of improved actual policy scores. If fresh errors fall but play does
not improve, investigate handoff/target relevance before adding experts. If
errors are systematically related to own-range changes at fixed opponent range,
that supports testing PBS conditioning rather than simply more fitting steps.

## 10. Current status and proposed order

1. **Now:** documentation and code review complete. Existing evaluation unchanged.
2. Extract reusable internal labels from the frozen 8k checkpoint; fit one M.
3. Add a small, explicitly tagged batch of true-frontier teacher solves if needed.
4. Re-solve/evaluate matched old/new-M policies.
5. Test 2-matrix conditioning on the same frozen dataset; use frozen-per-solve
   gating first if the data justify deployment.
6. Consider a dynamic value-oracle implementation or a two-player continuation
   menu only as separate algorithmic experiments.

Implementation references: `scripts/pbs_large_choice_export.py`,
`scripts/pbs_sog_committed.py`, `scripts/pbs_sog_explicit_choice.py`,
`scripts/pbs_sog_batched_teachers.py`,
`scripts/check_pbs_matrix_fit_objective_20261122.py`, and
`scripts/pbs_broad_avg.py`.

## 11. Execution log — 25 November

### 16:51 UTC: original evaluation paused

User authorized pausing scoring, collecting sufficient teacher data, fitting a
separate copy of the single M, and evaluating the resulting policy. VM 61054688
is unchanged. Owner 331279 is stopped; reloadable scorer 338066 was released to
free CUDA memory. It had just started loading the next 4k panel. Completed
records and both original openings remain intact. The 8k teacher checkpoint is
6.5 GiB compressed. There was about 15.5 GiB free disk and 375 GiB available RAM.

New isolated outputs:
`artifacts/pbs_sog_learning_lab_20261121/matrix_refit_20261125/`.
`original_M.pt` is a byte-verified copy; the source artifact is an immutable input.
The stopped old evaluation owner must not be blindly resumed: its child was
released. Resume it deliberately after this experiment if desired.

### 17:00 UTC: validated queue launched

Seven CPU/CUDA checks passed, covering reconstructed average-policy values,
explicit hand-pair values at CALL/M leaves in both seat orientations, zero-sum
compatibility, impossible support, zero-own-reach counterfactual support,
history splitting and unique sampling. A CPU reference-path initialization
issue in the new extraction helper was caught and fixed before launch; the
reference backup accumulates into a zeroed buffer whereas the fused GPU backup
overwrites it. Existing solver/policy code was not changed.

The extraction budget is increased to **32,768 distinct expanded histories**,
up to 16,121,856 scalar targets. The same backup provides these rows cheaply;
actual coverage and counts will be reported rather than padding duplicates.
Stratified target allocation: plies 2/3/4/5/6/7 receive 5/10/40/15/25/5 percent,
with unused capacity filled from remaining expanded nodes. Within each stratum,
sampling uses the 50/25/25 reach mixture. Label ranges always remain the frozen
teacher profile's ranges, even when deviation reach selected the history.

Queue owner: 338353. Stages:

1. Verify the reconstructed real-action averages against both saved export
   hashes, extract coherent labels, save coverage/support/zero-sum diagnostics.
2. Fit a separate projected M for up to 4,000 Adam updates. Select among the
   nonzero checkpoints using held-out weighted fitting error; report historical
   replay regression and per-ply errors too. This is model selection, not an
   unbiased final generalization test.
3. Build the refitted policy on the exact 3.12M-edge tree with 4,096 updates.
4. Run four trajectories per seat and attacker panel as an integration smoke.
5. Build a matched original-M control with the same cold initialization,
   fixed tree and 4,096 updates. The historical opening had growth warm starts,
   so its scores alone would not isolate the refit.
6. Score both policies at 16, 64, 128 and 256 trajectories **per seat per panel**:
   own D1 and minimum-raise 1/2 followed by own D1. Later search remains 64k
   extra edges and 1,024 updates, committing to the solved frontier.

No additional large resumable solve checkpoint is planned: preserve the teacher
checkpoint, new labels, all small M checkpoints and both verified playable
exports. This keeps the two new roughly 3–4 GiB exports within current capacity.

Dashboard: [localhost:18113](http://localhost:18113/). It now shows the refit
stages, coverage, fitting curves and resulting policy scores. Original results
remain at [/large](http://localhost:18113/large), earlier experiments at /history.
The queue is finite at the stated evaluation budget; it does not automatically
resume any old learning or evaluation owner.

### 17:07 UTC: data review and additional frontier supervision

The 32,768-row extraction finished in **94.2 seconds**, mostly checkpoint load;
both saved real-action policy array hashes match exactly. Maximum posterior
zero-sum discrepancy is **8.39e-7** and largest absolute target is 1.00000095
(float32 roundoff). There are 112,726 expanded positions with positive teacher
reach. The selected dataset has 1,638/7,827/2,146/20,003/109/1,045 rows at plies
2/3/4/5/6/7 respectively. Every available positive-reach nontrivial expanded
ply-4 and ply-6 position was included; quota shortages were filled elsewhere.
Thus the large total alone would overstate coverage of the current frontier.

The first fit stopped on a zero-compatible-mass check in historical replay.
No fit or new policy was published from that attempt. Added explicit historical
validation: normalize positive ranges in float64 first, reject empty or mutually
incompatible ranges, nonfinite/unbounded labels, and posterior zero-sum errors
above 0.001. Reject counts are recorded; invalid ranges are never silently
replaced with uniform. A new test distinguishes tiny positive reach factors
from genuinely impossible PBSs. Eight CPU/CUDA tests now pass.

Before refitting, **256 actual unexpanded frontier PBSs** from the frozen
teacher will receive additional local solves. This addresses a real coverage
gap; it is not merely increasing the internal-row count. Same-latest-claim
batches share a growth-selected topology but keep independent ranges, regrets
and averages. Targets use the same optimized engine and original frozen M,
64k extra edges, four growth stages and 1,024 final updates. They are tagged
`extra_joint_pbs_solve`, not values of the deployed protected handoff policy.

Revised fit batches: **32 internal teacher rows + 32 frontier teacher rows +
64 validated historical rows**. Checkpoint selection gives equal weight to
internal and frontier held-out fitting error; separate posterior-weighted,
uniform-compatible and replay errors remain visible. This deliberately gives
the smaller, more relevant frontier dataset substantial fitting weight.

The first six frontier batches (16 roots) took 17–30 seconds per batch. Local
game gaps were 0.00083–0.00156 payoff units, and zero-sum discrepancies were
below 1.4e-8. These are local approximate-game checks, not whole-game guarantees.
The frozen internal dataset was reused. Refit queue owner is now 338733; original
owner remains stopped. Original manifest v1 is preserved alongside revision 2.

### 17:31–17:43 UTC: data collection and refit complete; policy built

The 256 additional frontier solves finished in **1,315.5 seconds** (21.9 minutes):
166 at ply 4 and 90 at ply 6. Their average local approximate-game gap was
0.000446 payoff units, maximum 0.001556. These are stronger new local targets;
their calculation is separate from the 94-second reuse of existing internal
teacher work.

Historical replay audit retained **71,049 of 71,725** records. It excluded 675
mutually incompatible PBSs and one record with inconsistent target heads. There
were no empty ranges or nonfinite/unbounded target records. The surviving
maximum posterior zero-sum error was 0.000799. This audit describes the new fit's
input selection; it does not invalidate the previous whole-game score records.

The new fit has 26,229/6,539 internal training/validation histories and 204/52
frontier training/validation histories. All 4,000 Adam updates, checkpoint
metrics and small model saves took **25.1 seconds**. The 4k fit was selected:

| Data | Original M posterior RMSE | Refitted M posterior RMSE |
|---|---:|---:|
| Internal training | 0.273202 | 0.194255 |
| Internal held-out | 0.274479 | 0.199996 |
| Frontier training | 0.220009 | 0.110244 |
| Frontier held-out | 0.211149 | 0.187860 |
| Historical held-out | 0.230619 | 0.230845 |

Internal validation improves 27.1%, frontier validation 11.0%, while historical
posterior error changes little. The uniform/posterior blended frontier error
improves less: 0.261759 to 0.254142 (2.9%). It is important to report this rather
than implying every error measure improved by 11%.

**Data limits remain:** the frontier training/validation gap is substantial,
and 52 held-out frontier PBSs do not establish convergence with respect to
dataset size. Internal teacher targets also have a mean posterior-weighted
actor CALL shortfall of 0.01308 payoff units, versus 0.0000366 for the fresh
frontier teachers. The root's small gap does not ensure a good policy in every
low-reach subtree. Targets were not independently clipped, which would break
their coherent pair of heads. These diagnostics motivate better weighting or
more frontier labels if this first actual-policy comparison is promising.

At 17:43:32, the refitted opening completed **4,096 CFR+ updates on the fixed
3,121,385-edge tree**, around 0.172 seconds/update, and began export/verification.
The old M is unchanged. New files include `original_M.pt`, `M_step_*.pt`,
`refitted_M.pt`, `teacher_rows.pt`, `frontier_inputs.pt`, `frontier_rows.pt`, and
`refit/opening_4096/`. The matched original-M policy is built separately.

### 18:38 UTC: matched-original arm cancelled

At the user's request, spend the remaining evaluation budget only on refitted M
and compare it with the existing historical original-M scores. The matched
original opening had already completed its build and 16 trajectories per
seat/panel; no further matched work is scheduled. Its ~3.7 GiB opening export
was deleted, while the small score records and provenance remain archived.

The new refit-only scheduler adopted the running 64/seat/panel refit scorer
without restarting it, then schedules 128 and 256. The dashboard and current
result plots exclude the cancelled arm. Frozen M files, the refit policy and
the original historical 4k/8k policies are unchanged. The historical openings
used growth warm starts; the refitted opening used a cold solve on the same tree.
This difference remains part of the comparison rather than being measured
with a separate control.

### Historical precision audit after cancelling the matched arm

Read-only audit of saved records; no queue changes or new GPU scoring.
Original 4k/8k policies have 256/320 trajectories per seat/panel. The 8k
individual 95% interval half-widths are D1: P1 0.745pp/P2 0.469pp;
N=1: 0.893pp/0.786pp; N=2: 0.996pp/0.921pp.
The existing action controls reduce empirical variance by roughly 7–29 times
relative to scores that already integrate compatible hands. Optimizing the
single control coefficient on these records suggests at most a further 1.28x
variance reduction (about 12% narrower intervals), not a major free gain.
That coefficient fit is descriptive and has not replaced the published estimator.

At recent per-trajectory timings, raising only the historical 8k ordinary-D1
panel from 320 to 1,024 per seat would take roughly two GPU hours plus reload
overhead; projected half-widths are about 0.42pp/0.26pp. Raising all three
panels to 1,024 would take roughly ten hours. These are estimates assuming
recent variance and runtime persist; later-solve cache reuse can change runtime.
Concentrating on one historical reference/panel is cheaper than uniformly
extending every historical row. Exact integration of opening-only contributions
with sampling conditional on frontier exits is a possible larger evaluator
improvement, but is not implemented or benchmarked by this audit.

Audit: `scripts/audit_pbs_historical_precision.py`; compact local output
`artifacts/historical_precision_20261125.json`. Refitted-M scoring continues.

### 20:47 UTC: refit evaluation resumed; exact-opening precision adopted

The user's requested focus is now the refitted policy. The same scorer resumed
in memory, preserving its active trajectory and later-search caches. A new
refit-only owner takes it through **64, 128, 256 public trajectories per seat
and attacker panel**. No new fitting, opening construction, matched control,
or historical games are scheduled.

At each completed batch, ordinary D1 is rescored as:

1. Integrate all safely accessible opening outcomes exactly, stopping before
   any D1 query needs a defender row outside the frozen opening.
2. Integrate an immediate-CALL baseline across that unresolved frontier.
3. Add the sampled residual from completed tail games, retaining suffix-only
   hybrid action controls. Opening controls are replayed and removed so their
   already-integrated randomness is not counted twice.

This estimator was selected using the prior historical pilot, not by choosing
whichever refit interval happened to look best. N=1/2 keep the original scorer
because historical precision gains were inconsistent. Original raw games and
controlled scores remain intact. Historical4k/8k ordinary-D1 rows receive the
same saved-data treatment once, after the64 batch; no further searches required.

**Validation:**19 tests passed (exact integration, actual-D1 agreement, replay,
CPU/CUDA parity, uncertainty combination and display selection). Initial refit
replay took35 seconds including loading. All51 completed games wholly inside
the integrated opening reproduced their original controlled scores exactly.
Exact termination probability is39.795% for P1 and92.938% for P2.

At the43-games-per-seat validation snapshot, the exact-opening estimator gave
P1 **49.130% [48.032,50.228]**, P2 **49.706% [48.749,50.663]**, gap
**1.164pp [-0.293,2.620]**. These are provisional: only32/P1 and3/P2 trajectories
entered the unresolved tail. In particular, a normal CI from three observations
is not strong evidence about policy quality. The scheduled top-ups are necessary.
The dashboard labels estimator, sample count and tail count separately; its
live trajectory counter advances between precision refreshes.

Implementation: `rescore_pbs_refit_precision.py`, `refit_precision_stats.py`,
`queue_pbs_m_refit_precision.py`. Cached replays are keyed by frozen opening
identity and each original game record's SHA256. Frozen solver/manifest files
were not changed. Scorer339718, owner342678, dashboard342679 at localhost18113.

## 26 November review: preserved results and interpretation

The refit evaluation is paused at 228 completed games per seat/panel while
the G50 handoff experiment runs. The ordinary-D1 precision pass last completed
at 128 per seat, so its displayed 80/9 unresolved tails refer to that smaller
pool. N=1/2 show all 228 completed samples; these are not silently discarded.
The table below has been refreshed from the saved results, including original
4,096- and 8,192-update policies that are no longer both on the default view.

The refit has **not established improved playing strength**. Its ordinary-D1
gap is 0.567pp [-0.395,1.529]; N=1 gives 1.643pp [0.204,3.081]. N=2 is
particularly asymmetric: P1 wins 52.834% [51.806,53.861], P2 46.888%
[45.615,48.161]. A small sum-based gap can therefore hide a substantial
seat-specific weakness against a restricted attacker. The held-out fitting
improvement remains real for the measured teacher dataset; it is not sufficient
evidence of a policy improvement.

The [G50 report](2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md)
now includes the historical 8k reference and consistent N=0/1/2 tail counts.
It changes the later gadget while keeping this refitted opening and M exactly
fixed. At this review its sample pool is too small to rank G50 and G100.

<!-- M_REFIT_LIVE_RESULTS -->
## Live refit and policy results

Updated 2026-11-26T00:18:30.788126+00:00. Stage: **later_search**.

![Fitting and actual policy scores](figures/2026-11-25_m_refit_results.png)

Teacher dataset: **32,768 distinct PBSs**, 16,121,856 scalar targets. Both saved action-policy hashes match. Maximum target zero-sum discrepancy: 8.39e-07.

| Public ply | Reused expanded positions |
|---:|---:|
| 2 | 1,638 |
| 3 | 7,827 |
| 4 | 2,146 |
| 5 | 20,003 |
| 6 | 109 |
| 7 | 1,045 |

Additional actual-frontier targets: **256**. These are separately tagged new joint local solves using the frozen original M; they are not claims of exact deployed handoff values.

Historical replay validation: `{"empty_range": 0, "incoherent_target": 1, "incompatible": 675, "invalid_target": 0, "retained": 71049, "total": 71725, "zero_sum_max": 0.0007988269077306182}`.

### Fitting errors

| Adam updates | Internal train RMSE | Internal held-out RMSE | Frontier held-out RMSE | Historical held-out RMSE |
|---:|---:|---:|---:|---:|
| 0 | 0.273202 | 0.274479 | 0.211149 | 0.230619 |
| 250 | 0.237952 | 0.240052 | 0.203716 | 0.231220 |
| 1000 | 0.211378 | 0.213753 | 0.199526 | 0.232321 |
| 2000 | 0.201299 | 0.204240 | 0.192992 | 0.232643 |
| 4000 | 0.194255 | 0.199996 | 0.187860 | 0.230845 |

All errors use the same dataset within each column. Held-out histories used for checkpoint selection are validation data, not a separate final test set.

Selected refit: **4000 Adam updates**. Internal train/validation 26,229/6,539; frontier train/validation 204/52.

### Whole-game scores

Both seats are shown from the defender’s perspective. Brackets are 95% sampling intervals. The gap is 100 − P1 win% − P2 win%; these restricted attackers do not certify Nash exploitability.

Ordinary D1 uses exact opening integration, a fixed CALL baseline at the unresolved frontier, and suffix-only hybrid action controls. This estimator was selected from the historical pilot, before inspecting refitted-policy precision. It refreshes at evaluation batch boundaries. Minimum-raise panels retain the original estimator. The gap CI combines independent seat variances by addition; it is not an average of seat scores.

| Policy / estimator | Prefix before own D1 | Trajectories P1/P2 | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| refit / exact opening | 0 | 128/128 | 49.236% [48.350, 50.122] | 50.197% [49.822, 50.572] | 0.567 [-0.395, 1.529] |
| ↳ unresolved tail observations | | 80/9 | | | |
| refit / action controls | 1 | 228/228 | 49.390% [48.272, 50.508] | 48.968% [48.063, 49.873] | 1.643 [0.204, 3.081] |
| refit / action controls | 2 | 228/228 | 52.834% [51.806, 53.861] | 46.888% [45.615, 48.161] | 0.278 [-1.358, 1.914] |
| Historical 4096 / exact opening | 0 | 256/256 | 49.519% [48.990, 50.049] | 50.064% [49.944, 50.185] | 0.416 [-0.127, 0.960] |
| ↳ unresolved tail observations | | 156/24 | | | |
| Historical 4096 / action controls | 1 | 256/256 | 49.864% [48.848, 50.881] | 48.229% [47.261, 49.196] | 1.907 [0.504, 3.310] |
| Historical 4096 / action controls | 2 | 256/256 | 51.676% [50.576, 52.775] | 49.210% [48.283, 50.137] | -0.886 [-2.324, 0.553] |
| Historical 8192 / exact opening | 0 | 320/320 | 49.892% [49.390, 50.393] | 50.086% [49.976, 50.196] | 0.023 [-0.490, 0.536] |
| ↳ unresolved tail observations | | 194/24 | | | |
| Historical 8192 / action controls | 1 | 320/320 | 49.261% [48.368, 50.154] | 48.870% [48.084, 49.657] | 1.868 [0.679, 3.058] |
| Historical 8192 / action controls | 2 | 320/320 | 51.541% [50.545, 52.537] | 47.823% [46.902, 48.744] | 0.636 [-0.721, 1.993] |

Only refitted M is being evaluated. The matched-original arm was cancelled at the user's request; historical original-M scores remain on the dashboard for comparison. Historical openings used growth warm starts, whereas this refit used a cold solve on the fixed tree.
