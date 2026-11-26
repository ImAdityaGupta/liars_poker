# Getting substantially stronger PBS policies: diagnose the learning loop first

14 November 2026. **Review and proposed experiments, not a new run.**

**Execution update, 14 November 14:02 UTC:** the subsequently authorized small
diagnostics are recorded in Section 12 and summarized in Section 13 below.
Learning remains paused at A21/B12; no long run was launched. GPU A developed
a CUDA/device fault and has now been stopped with explicit user permission;
its disk remains intact. GPU B completed the remaining CUDA checks and is idle.
The paragraphs immediately below describe the original pre-experiment review.

I reviewed the current A/B collector, replay, fitting, representation, search,
query labelling and evaluator, plus the previous representation and search
experiments. Training was not paused or changed for this document. No new GPU
experiments were launched. Numerical evidence below is the completed overnight
review through A19/B11 evaluations and A21/B12 fitting.

## Recommendation in brief

We have not established that we are near equilibrium, nor that the present
representation has reached its ceiling. We have established that the current
recipe has reached a fairly flat **fixed-opponent score**, while its opening
policy continues to move and its supplied-target error generally improves.

My leading hypothesis is a problem in the feedback between **which values search
needs, which positions receive fresh labels, and which errors fitting rewards**.
That deserves priority over another generic architecture screen. A second,
particularly cheap hypothesis to investigate is the interaction between modified
CFR-AVG and infrequent neural refresh. Neither is a proven bug.

I would first answer four questions:

1. **Are the opening changes costly, or are many mixtures almost equivalent?**
2. **Does a longer solve reliably improve its local problem with the network
   frozen?** In particular, is refresh 4 still appropriate for this solver?
3. **Are we training on the beliefs and hand coordinates that determine important
   decisions, using targets consistent with the current teacher?**
4. **When we supply demonstrably better targets, can the network learn them and
   does search use that improvement?**

Only then choose a new long-run recipe. A few targeted batches can discriminate
these possibilities; repeatedly running complete opening solves and whole-game
matches for every idea cannot.

## 1. What the results do and do not establish

The [overnight review](2026-11-12_02-35-00_5v5_stronger_target_timing_and_storage.md#overnight-review-14-november-approximately-1100-utc)
contains the numerical scores, CIs and timing. The main evidence is:

- A15/A17/A19: **50.759 / 50.747 / 50.676%** balanced wins against hybrid 152k.
  B9/B11: **50.486 / 50.562%**. Overnight differences are unresolved.
- A's high-card opening mass at rounds 17–20 is **64.89 / 49.00 / 54.47 / 65.31%**.
  These are exact marginals of the computed opening policies, not frequencies
  estimated from 128 games.
- A11→A21 reported held-out RMSE improves 0.1273→0.1190, with early error
  0.0823→0.0661. B5→B12 improves 0.1533→0.1252. Sets and targets evolve.
- Fits select updated models, but stop well before their 16000-step cap. A21
  selected 2700 updates and B12 selected 1700. Fitting costs tens of seconds;
  a complete round costs about 2 h on A and 3.7 h on B.
- Earlier independent matches confirmed A11's small hybrid-facing advantage,
  but did not resolve A11 versus the older depth-two L030 policy. Greater depth
  has not yet demonstrated a large general strength improvement.

### A small margin against hybrid 152k is not a ceiling estimate

Let `W(P1,P2)` be the P1 win probability. For a complete policy pair `H`, define

\[
g(H)=\max_a W(a,H_2)-\min_b W(H_1,b).
\]

This is the win-probability version of the two-seat exploitability gap used in
our progress tables. If we could use both exact best responses against H, their
seat-balanced win rate would be

\[
\tfrac 12\{\max_a W(a,H_2)+1-\min_b W(H_1,b)\}
=\tfrac 12+\tfrac 12g(H).
\]

Two distinctions matter:

- A D1 estimate substitutes restricted attackers. Apart from sampling error,
  it is a **lower bound on what some attackers can extract**, not an upper bound
  on H's true exploitability. A measured 5% gap would demonstrate an attack pair
  scoring 52.5% balanced; it would not prove 52.5% is the ceiling. This is an
  illustrative conversion, not a claim that 152k's measured gap is exactly 5%.
- An equilibrium policy is not required to extract every opponent mistake.
  Its balanced score against an exploitable opponent can still be 50%. Therefore
  a much less exploitable policy need not beat H dramatically.

Our benchmark may be relatively insensitive to the improvements we want. But
its insensitivity cannot be assumed to explain away the plateau. We need both
decision diagnostics and a legitimate attack lower bound for our own policies.

### Opening instability has at least three explanations

| Explanation | Expected evidence | Appropriate response |
|---|---|---|
| Nearly equivalent opening mixtures | Large probability changes, small loss under common stronger continuation/response checks | Do not force category stability; improve evaluation |
| Insufficient or numerically sensitive local solving | Same network/PBS changes materially with solver budget, refresh or arithmetic | Fix search before retraining |
| Moving or inaccurate learned continuation values | Stable frozen solves, but action values and policies swing after fits | Improve labels, sampling, representation or update stability |

These can coexist. The 12 November diagnostic already found 23.47% early policy
TV between 512 and 4096 updates, but only about 0.006 utility change under a common
4096-action-value calculation. That calculation was a local surrogate, not an
exploitability certificate. It is nevertheless direct evidence that large
probability movement need not imply equally large value movement.

## 2. The actual algorithm we need to diagnose

```mermaid
flowchart TD
    N[Freeze value network for a collection round] --> S[Local CFR-AVG searches]
    S --> P[Sample a private linear-weighted iterate for a block]
    P --> R[Handoff using average-policy belief factors at the block boundary]
    R --> S
    S --> T[Final average-policy root values become labels]
    S --> Q[Capture a small sample of internal leaf queries]
    Q --> L[Separate local solves label selected queries]
    T --> B[Replay of targets from multiple teacher rounds]
    L --> B
    B --> F[Weighted fit and validation selection]
    F --> N
    F --> E[Periodic matches against fixed hybrid152k]
```

Both roles' values are predicted at a PBS; this is not training a P1-only value
function. The acting player and the value's owner are different concepts.
In B, nonterminal blocks end at even depths, so many labels have P1 to act even
though both P1 and P2 value vectors are learned and used. An actor imbalance
alone is not evidence of a missing P2 head or a sampler bug.

The physical deal/blocker matrix `D` is fixed. Public likelihood factors `x,y`
give the joint distribution proportional to `D[h,g] x[h] y[g]`. There is no need
to predict the beliefs with the neural network. Given the latest claim, actor
and these factors, the ordinary game's continuation rules are known exactly.

### Confirmed implementation choices worth measuring

| Component | Current implementation | Why it matters |
|---|---|---|
| Teacher | Network frozen throughout collection, extra query labelling and old-label refresh | Stable within a round, but later query improvements do not revise earlier parent labels until a later round |
| Local targets | Final average local policy, freshly evaluated neural frontier | Not terminal truth; a longer solve may improve optimisation without removing continuation bias |
| Query capture |16 refresh times per solve; both alternating phases; uniform-frontier and reach-based samples | Sample count does not directly measure coverage of decision-relevant leaves |
| Candidate reservoir |16000 query rows, random priorities | Shared opening and thousands of later solves compete in one pool |
| Query labelling | At most 8192 rows and 50% of collection time; whole `(last, actor)` groups in random order | Neither a fixed 50% data mixture nor uniform inclusion of candidate rows |
| Replay fitting |25% current-label-round,50% latest 20000 older rows,25% older remainder, adjusted for missing groups | Actual source/stage/teacher-age mixture depends on counts and refreshes |
| Opening rows |5% of fitting mass inside an age group when other rows exist | Root is always solved; its network prediction is not a search leaf. This allocation needs a reason |
| Hand weights |90% posterior +10% counterfactual-support distribution | Rare own hands can have important deviation values despite low posterior mass |
| Objective | Huber beta 0.1; selection by weighted validation RMSE | Large errors and strategic action differences are not weighted the same way |
| Validation | Hash of rounded canonical PBS; same replay-age weights as training | Good exact-group separation, but not a fixed fresh-label or ancestry-held-out test |
| Old refresh |10% time allowance, at most 1024 rows; updates `birth` and resets count to 1 | Creation age and last-label age are conflated; actual refresh can be much smaller |
| Output | Exact CALL plus residual, bounded zero-sum projection | Correct aggregate accounting does not establish correct per-hand values or derivatives |
| B's tree | Frozen hybrid/history/PBS guide chooses extensions | Finite teacher depends on history even though value-network input omits it |

Source map: `scripts/run_pbs_depth_learning.py`, `pbs55_query_learning.py`,
`pbs55_weighted_learning.py`, `pbs_broad_avg.py`, `pbs_broad_collection.py`,
`pbs_selective_search.py`, `pbs_representation.py` and `pbs_broad_eval.py`.

## 3. Highest-priority data question: where does supervision actually go?

Latest completed rounds provide a useful warning:

| Quantity | A21 | B12 |
|---|---:|---:|
| Ordinary block-root labels |5377|2400|
| Captured query candidates |327360|139904|
| Selected new query labels |8192|8192|
| New-query share of newly added rows |60.4%|77.3%|
| Refreshed older rows |1024|391|
| Replay rows |271494|118675|

The ordinary/query shares above are **row counts, not fitting probabilities**.
Opening counts, replay age weights and relabelled rows change their fitting mass.

### Shared computation can accidentally mean less supervision

The shared opening emits at most 32 uniform plus 32 reached queries at each of
16 capture times in each of two half-steps: **2048 candidates per round**.
Thousands of later searches generate the rest. Under simple uniform candidate
subsampling, only about 51 of A21's8192 selected query labels would originate
from those opening captures. The actual grouped/time-limited selector can differ
substantially; this is an allocation illustration, not a measured lineage count.

Crucial qualification: surviving trajectories also create ordinary labels at
the opening frontier. We do **not** have only 51 total training positions relevant
to the opening. The concern is coverage of its *internal/counterfactual beliefs*
and whether sharing one costly solve accidentally removed its importance from
the query allocation.

Uniform selection over a large tree is also not uniform over useful decisions.
For the 69-claim four-ply opening, its nonterminal four-raise frontier has
`choose(68,4)=814385` public histories. Only `choose(23,4)=8855`, about 1.09%,
end by claim 23. A uniform frontier draw strongly favours high latest claims.
This is not necessarily wrong—reach and deviation contributions must decide—but
"half uniform" does not imply adequate early-action coverage.

### B's batching changes the query sampling distribution

`BroadAvgEngine._queries` samples over the entire packed forest. A uniform
boundary draw favours roots with more frontier nodes; a reached draw uses their
unnormalised joint masses. It does not first allocate one sample to each input
PBS and then sample within that PBS. Thus batching preserves independent search
solutions while still affecting which roots supply training examples.

That may be an acceptable allocation, but it is presently implicit. Test it
against explicitly per-root sampling before treating B's deeper teachers as a
clean comparison with A's data.

### Diagnostic D0: a sampling and fitting mass account

**First task; mostly CPU summaries plus small batched inference.**

Report fractions at four stages: captured candidates → labelled rows → replay
rows → actual fitting probability. Slice by:

- originating opening versus later solve;
- trajectory, uniform query, reached query and refreshed label;
- latest claim/category, actor and block depth;
- posterior effective support, counterfactual support and hand coordinates;
- teacher checkpoint, creation round and last-label round;
- high versus low current influence on root action values.

Calculate effective sample size as well as counts. Thousands of near-identical
queries should not look like thousands of independent strategic situations.

Existing replay does not retain all required lineage: uniform/reached kind and
half-step are not retained by the final labelled rows, and `birth` changes on
refresh. Add compact provenance to the diagnostic path; do not invent an exact
historical breakdown that the files cannot support. A bounded instrumented
collection batch can reveal selection behaviour without waiting for a full round.

**Decision:** if important opening/early counterfactual regions get little fresh
supervision, test explicit quotas before adding more trajectories. Choose quotas
by measured missing coverage; a plausible initial candidate reserves one quarter
of query labels for shared-opening queries and balances the remainder per root.
That quarter is a test setting, not a theoretically correct constant.

## 4. Separate solver sensitivity from teacher and network error

### Diagnostic D1: same network, same PBS, different solver effort

Start with **32 actual PBSs**, including early opening-frontier and middle-game
positions, plus a small late group. Keep batches homogeneous enough to be fast.
Do not replace this with a panel consisting almost entirely of cheap late roots.

Compare 4096 updates at refresh 1 versus refresh 4. On a smaller subset, add 8192
updates. Record:

1. Root policies, per-hand values and common-reference action values.
2. Own-posterior and counterfactual-weighted policy TV.
3. Changes between the first and second half of the solve; regret magnitudes.
4. Leaf correction magnitude, residual-refresh jumps, clipping activity and
   sensitivity to support thresholds.
5. Runtime for the entire solve, not just neural forward passes.

Use two exact controls on a few of these shapes: terminal branches and a fixed
history/hand payoff continuation with an independent backup. Existing tests
already cover much of this; extend only to the longer budgets and sparse beliefs
actually in question. No new 18-claim training campaign is needed.

#### Why refresh 4 deserves another check

Our linearly weighted modified CFR-AVG correction is

\[
\widetilde F_t=\frac{t+1}{2}F_t-\frac{t-1}{2}F_{t-1},
\]

where `F` is the counterfactual leaf-value vector, not a bare normalised win
probability. A sudden residual change at a refresh can create a much larger
temporary correction. Its effect on clipped regrets and alternating updates
can matter even when ordinary prediction RMSE barely changes.

This is **not** proof that refresh 4 is wrong. Weighted corrections telescope,
average beliefs often move slowly, and the baseline/masses remain fresh. But
those facts do not make the intermediate regret updates identical to refresh 1.
The old refresh comparison is not a complete answer for this 4096-update
modified-CFR-AVG/deeper-tree combination. Do not "fix" it by clipping effective
corrections to[-1,1]; they are not ordinary bounded terminal utilities.

The ReBeL paper distinguishes its proved CFR-AVG construction from the practical
finite-difference modification, whose general guarantee it leaves open. It also
motivates reusing values as average beliefs move slowly. Our refresh and CFR+
combination therefore needs empirical validation, not an appeal to a theorem
for a different implementation. [ReBeL, Appendix I](https://arxiv.org/pdf/2007.13544)

**Decision:** if fresh leaves materially stabilise/improve local values, consider
an adaptive refresh based on belief/residual change, or refresh 1 in sensitive
early regions. If4096→8192 remains materially different with fresh leaves, more
iterations has a specific justification. If values are stable and only tied
actions move, more iterations may be low value.

### Diagnostic D2: one fixed set, several teachers

Use a common, explicitly sampled panel—not an undefined list of "important"
states. For example 128 unique PBSs:

- 64 reached block boundaries from saved A and B collections, sampled within
  each source;
- 32 uniform-frontier queries;
- 32 reached-frontier queries.

Include both actors where the actual runtime queries them, broad and narrow
supports, and retain source weights for a separate deployment-weighted summary.

Reserve part of the panel from every subsequent fit. Current checkpoints may
already have trained on old replay rows; label that part a **diagnostic panel**,
not an unbiased held-out generalisation test. For a fresh test use unlabelled
captured queries or a small post-freeze collection, and keep ancestry groups
together.

At the same `beta`, compare:

- old saved target;
- current network prediction;
- fresh target from the current production teacher;
- longer-solve target under the same frozen network;
- selected deeper target under the same frozen network.

Interpret disagreements separately. They are not independent errors whose RMSEs
can simply be subtracted:

| Dominant discrepancy | What it suggests |
|---|---|
| Old label vs fresh same-budget label | Teacher drift / stale replay |
| Network vs fresh teacher, with stable stronger teachers | Fitting / coverage / representation |
|4096 vs 8192 with identical leaves | Local optimisation still matters |
| Depth 2 vs selective depth 4, stable with more updates | Frontier approximation or horizon bias |
| All agree, but restricted attacks find weakness | Shared bootstrap bias or deployment mismatch |

Neither deeper nor longer is an oracle. On a few affordable real late-game
subgames, solve to terminal with a convergence check to anchor the scale. This
is a diagnostic reference on the same 5v5 game, not a proposal to train primarily
on rarely visited terminal regions.

### Measure directional and decision error, not only value RMSE

Search needs the *relative values of alternatives as beliefs change*. A small
common value offset can be harmless; a smaller error with opposite signs on
two close actions can reverse a decision.

For panel positions, retain a few actual consecutive search-belief pairs and
measure the predicted versus teacher change in counterfactual values along
those directions. Include the CFR-AVG finite-difference quantity itself. A
representation could improve pointwise RMSE yet have worse local variation.

Also score candidate root policies under common reference action values and,
where possible, against an independently improved local responder. Report the
former as a **local surrogate loss**, not full-game exploitability. A policy
whose action distribution barely changes can still be worse; a policy with
large TV can be equivalent on a flat part of the objective.

## 5. Replay and fitting: a small causal screen

### Diagnostic D3: refresh labels, then change their allocation

After D2, select roughly 256–1024 PBSs for relabelling, with the same source
strata. The exact size follows measured early-root cost. Keep an untouched
fresh-label test subset. On a saved model/replay copy, compare at most three
fits initially:

1. Current fitting recipe.
2. Same recipe, replacing those training labels with refreshed labels.
3. Same refreshed labels, a more deployment/counterfactual-aware allocation.

Compare predictions, directional error and local decision loss. This isolates
label freshness from fit allocation. It is more informative than giving a new
architecture different data, extra fitting and a cold initialization at once.

If the age audit implicates stale targets, first test reducing the old-label
share or replacing labels in affected regions. Simply enlarging the buffer can
preserve more obsolete targets. Conversely, discarding all older PBSs can remove
useful coverage: retain the states and refresh their labels when worthwhile.

If the hand-error audit implicates low-own-probability deviations, compare the
current 10% counterfactual component with a larger component on the **same**
labels. Do not abandon posterior weighting everywhere. A small hand probability
does not imply that its counterfactual regret contribution is small.

If large strategic errors are being discounted by Huber, compare MSE with the
same hand/row weights. An earlier MSE screen helped on a different replay;
that is a reason to test, not evidence that changing today's loss must help.

### Fitting correctness and validation limits

The reviewed fitter does use training-only minibatches, persistent Adam, and
restores the selected model **and optimizer**. Its current `fresh` mask is
explicit. I found no evidence here of training on validation rows or of a
silent zero-learning loop.

However, validation weights follow the replay mixture. Selecting the minimum
of that metric may favour old targets over strategically important fresh ones.
Use a small fixed **freshly labelled** test alongside it. Preserve exact group
separation and also test a parent-search/collection-cohort split; rounded-PBS
hashing does not necessarily separate very similar sibling examples.

The current 5% opening-target allocation is particularly easy to question. The
network is not queried at the empty opening during these searches. Repeated
identical opening inputs also receive targets from successive teachers. Try
zeroing or reducing their fitting mass only if the audit shows a measurable
opportunity cost; do not pretend reclaiming 5% alone is a10x breakthrough.

## 6. Representation and baselines: test the right property

Current inputs retain full likelihood factors, blocker-corrected marginal
vectors, claim descriptors, rank-count summaries and log-density features.
They contain substantially more information than just the 24 per-rank count
probabilities proposed earlier. The two global-seat output vectors are CALL
plus a learned correction, followed by bounded zero-sum projection.

There is no obvious missing physical state variable for the ordinary continuation
game. Removing full factors in favour of rank marginals would lose correlations.
Adding more information is therefore less promising than making the necessary
interactions easier to learn.

### What previous screens already tell us

- Exact CALL features were a large useful change in the earlier cold screen.
- Extra summaries/log-density were modest improvements, not a new order of
  magnitude. Shared hand decoders did not win the saved-data tests.
- Fixed continuation baselines reduced raw baseline error, but did not produce
  a convincing downstream fitting/search advantage. With all 89159 training
  groups, CALL+continuation inputs improved cold test RMSE by only about 1.5%;
  warm extra fitting favoured CALL alone.
- Small-subset screens understated the benefit of more data. Cold versus warm
  comparisons did not isolate representation quality. A better saved-target fit
  has previously led to worse immediate play.

See [representation and baseline results](2026-11-10_11-35-00_5v5_pbs_representation_screen.md)
and the [earlier pipeline audit](2026-11-09_01-15-00_5v5_pbs_pipeline_research.md).

### Diagnostic D4: two justified alternatives, not another broad sweep

Choose from these **after** locating the error:

| Observed issue | Candidate | Main check |
|---|---|---|
| Errors track claim deficits / hand compatibility | Explicit hand-local claim-deficit and conditional opponent features; retain full PBS factors | Improvement on fresh labels and action-value directions, including sparse support |
| Incorrect saturation despite interior targets | Smooth residual parameterisation or revised projection | Error specifically on wrongly saturated coordinates, gradients and local search; not just fraction clipped |
| CALL baseline badly misses most sensitive continuations | CALL residual plus a cheap fixed-policy continuation feature, with exact fresh range contractions | Better decision/directional error per search second |
| Strong cross-head inconsistency or sensitivity | Shared scalar component plus per-hand deviations, keeping fixed P1/P2 identities | More than aggregate zero-sum; check both heads and local deviations |

For baseline experiments distinguish an **additional feature** from **replacing
the offset**. A fixed-policy baseline evaluates that pair of policies, not Nash
continuation. It can inject useful structure or an unhelpful bias. Actual hybrid
rollouts are expensive inside billions of leaf queries; a compressed fixed
last-claim policy can be contracted cheaply but is a different policy.

We already have this compressed baseline mechanism: exact fixed-policy payoff
matrices for both actors, 70 latest-claim states and 246-by-246 hand pairs take
about **32.3 MiB**. Multiplication by the fresh opponent likelihood vector gives
each hand's continuation value after dividing by its compatible opponent mass.
There is no rollout at query time. Its weakness is the policy being evaluated,
not a need to relearn deck arithmetic. Rebuilding the same baseline is not a
new experiment. A genuinely different follow-up would construct its policy from
representative current PBSs rather than only uniform likelihoods, or retain a
small bank of fixed policies as features. Only try that if D2 shows the existing
baseline misses the strategically sensitive directions; a bigger bank also
increases every leaf query's cost and does not itself produce equilibrium values.

Baseline caching must update with the current beliefs. A baseline that looks
good in a static prediction screen can be bad for CFR-AVG if its variation with
beliefs is wrong. Measure both.

Keep cold comparisons matched to cold comparisons and warm to warm. Use two
seeds and the full practical training pool. A 2–5 minute fit can reject a poor
candidate; it cannot establish the eventual 10-hour learning ceiling. Promote a
candidate only after a short *closed-loop* continuation shows that improved
targets/predictions survive the changed query distribution.

### A more ambitious structural option

Our two value vectors are constrained to have opposite expected values, but
that alone does not make them a consistent local value response as beliefs
change. A scalar unnormalised game-value model with derivative-based hand
values, or a structured payoff operator plus learned correction, could impose
more coherence. This could be particularly relevant to the finite-difference
solver. It also introduces derivative-fitting and inference costs.

I would reserve this for evidence of directional inconsistency in D2. It is a
potentially substantial change, not the first overnight architecture gamble.

## 7. Uneven depth: spend search where its errors matter

B already does uneven search. Its current selection combines 75% guide reach
with 25% guide response `p(1-p)`, plus a deterministic coverage quota. It ranks
branches by that score and then packs them within a node budget.

Two limitations are visible in the code:

1. Probability mixing is not the same as strategic indifference. `p(1-p)` is
   not an action-value gap, and the guide's beliefs/policy differ from the new
   solver's policy. It is a heuristic.
2. Branch costs vary, but ranking is not by estimated improvement per unit cost.
   More importantly, joint reach can undervalue a branch relevant to a unilateral
   deviation. An opponent can choose to visit a place self-play rarely visits.

There is also a target-definition issue: B's guide uses full public history,
while the value net sees latest claim/actor/ranges. Exact continuation-game
values need not depend on the discarded history, but **this finite heuristic
teacher can**. That creates a possible avoidable source of label variation.

### Diagnostic D5: measure the marginal benefit of an extension

On16–32 actual roots, compare the current tree with a few alternative **fixed**
extension sets of equal measured work:

- current hybrid-guided selection;
- selection from a short preliminary solve of the current network;
- error/sensitivity-guided selection, with a counterfactual coverage reserve.

On a smaller affordable subset compare the union of candidates or full depth 4
to determine which heuristic missed useful extensions. Measure changes to root
decisions, common-reference local loss, and frontier supervision coverage.

A useful approximate priority is

\[
\frac{\text{counterfactual influence on root decisions}
\times\text{estimated continuation error reduction}}
{\text{measured extra solve cost}}.
\]

It is a heuristic, not an exact value-of-information formula. Estimate influence
from actual backup weights or small leaf perturbations; estimate uncertainty
from teacher/ensemble disagreement rather than raw range entropy alone. Keep
some unselected legal branches eligible for exploration. No preference for
numerically adjacent raises is justified by this game.

Freeze the chosen tree before the main CFR run for the first test. Growing a
tree halfway through a solve changes infosets, regrets, average reaches and
the previous-value histories used by the correction. That extension deserves
separate validation after static selective depth earns its cost.

For B's history issue, repeat the same continuation PBS with a few compatible
public histories sharing actor/latest claim. Compare selected trees and targets.
If differences are large, either make the teacher selection depend only on the
represented state, encode the relevant guide context, or reduce dependence on
that guide. This is a finite-teacher consistency check, not a claim that public
history is always irrelevant to every deployed policy.

## 8. Better use of repeated compute: two promising algorithmic changes

These follow evidence from D0–D5; they are not additional required screens.

### A. Refresh strategically important targets, then propagate improvements backwards

Claims increase strictly. That gives us a useful acyclic dependency: an earlier
value depends on later values, never vice versa inside the same continuation.
Currently an extra solve labels a child PBS, but its better value does not update
the parent target in that round. We fit once after everything has been collected.

A bounded alternative is to keep a sampled worklist of PBSs, label/fix later
regions first, fit, then regenerate selected earlier targets using the improved
network. Store teacher versions so old and new labels remain distinguishable.
We still solve only sampled roots; there is no recursive expansion of the whole
game and no claim of a monotonic guarantee under function approximation.

This is attractive if D2 shows a large bootstrap lag: the same compute can pass
information through several stages instead of repeatedly fitting incompatible
generations. Latest claim is useful here as a dependency order, not as a claim
that only late states deserve training.

### B. Train on the errors search exposes

Keep a bounded stream of unlabelled queries from the teacher solves themselves
for the **next** cycle. Today query labelling disables further query capture,
which prevents an explosion but also discards that second-generation exposure.
Do not recursively label it immediately. Mix a small, capped amount with the
ordinary stream and select by estimated root influence and coverage.

Likewise, interior nodes of a deeper solve can provide cheap additional targets
when their beliefs and continuation-value contract are recorded correctly.
They are values of the inherited solved continuation, not automatically the
result of a fresh independent solve. Verify against independently solved samples
before treating them as equivalent labels.

Both ideas aim to improve **feedback per GPU-hour**, not just increase the number
of fitting steps on the same old targets.

## 9. Evaluation: what will convince us a run is better?

Use three levels, with increasingly expensive promotion gates:

1. **Local diagnostics:** fresh-label error, directional error, action-value
   loss and exact/stronger local response checks. Cheap and diagnostic; not
   substitutes for whole-game strength.
2. **Fixed-policy panel:** hybrid 152k plus L030 and one frozen earlier search
   policy. Reuse openings across opponents and use paired trajectories/control
   variates for differences. Do not choose a checkpoint from a noisy peak and
   then treat that same score as independent confirmation.
3. **Restricted attackers against the candidate:** freeze the target, optimise
   an information-set-valid attacker using one budget, and score on independent
   trajectories. Start with a baseline-assisted local deviation/short-prefix
   attacker, not an unrestricted recursive D1 evaluator at every possible node.

An attacker selects actions from its own hand and public information. It must
not see the target's sampled private search iterate or its actual hidden hand.
If it averages target behaviour, it needs the appropriate reach-conditioned
mixture; averaging policies uniformly or revealing a seed changes the problem.
An inadequate attacker gives a weak lower bound, not a small-exploitability
certificate. Keep attacker construction and evaluation samples separate.

Build attackers to our policies for evaluation, not an H152-specific training
reward. Beating hybrid is useful evidence; it should not become the definition
of success once differences get small.

For opening instability, a small cross-play panel of saved adjacent checkpoints
can later test whether they exploit one another cyclically. It is not the first
diagnostic: search/search matches were expensive in the last panel. Try local
common-reference comparisons first. Do not average opening tables and silently
reuse one model's suffix; a complete-policy mixture or an explicitly re-evaluated
value ensemble is a separate, coherent candidate.

## 10. Concrete order, budgets and decisions

These are **provisional diagnostic budgets**, not measured promises. The earlier
256-PBS four-budget diagnostic cost 9.12 GPU-minutes, but used a cheaper earlier
search setup and many late positions. Do not extrapolate that rate to arbitrary
early depth 4 forests. A current full opening alone costs about 32 minutes.

| Order | Work | Initial budget | Stop / promotion rule |
|---|---|---|---|
|1|D0: replay/query/fitting mass account, provenance and same-model telemetry consistency|5–15 min of analysis/inference; no new opening|Identify actual missing coverage; avoid changing ratios blindly|
|2|D1:32 frozen PBSs, refresh 1/4; small 8192 subset|10–20 GPU-min target, hard sample cap if slower|Separate solver sensitivity from model drift|
|3|D2:128-PBS teacher comparison, deeper/exact only on affordable subset|15–30 GPU-min target|Rank stale labels, fit error, horizon error and directional instability|
|4|D3: two or three matched frozen-data fits|10–20 GPU-min including diagnostic solves|Require fresh-test and decision improvement, not train RMSE alone|
|5|D4 **or** D5, chosen from evidence|15–30 GPU-min|One focused representation/baseline or tree-selection test|
|6|Whole-game confirmation of one finalist|One new shared opening plus paired matches; allow roughly 40–60 min for an A-like candidate, measure B-like cost first|Confirm generalisation; keep uncertainty visible|
|7|Short repeated-learning pilot|About 3 A-like rounds, currently~6 training hours, or~11 h for current B|Check whether the gain survives data/teacher updates before a new indefinite run|

Do not run every row mechanically. If D1 exposes a substantial solver issue,
fix and repeat it before spending on architectures. If D2 shows reliable
teachers but poor fitting, prioritise D3/D4. If locally strong policies remain
globally weak, prioritise handoff/attacker validation instead of more RMSE work.

### What a convincing result would look like

- The new mechanism reduces a specific measured failure on held-out PBSs.
- The improvement survives a stronger teacher or independent local response,
  rather than only agreeing with the old network.
- Equal-compute whole-game testing shows no material regression against the
  fixed panel, with independent confirmation for a selected winner.
- Repeated learning retains or compounds the improvement across several rounds.
- A legitimate restricted attacker has less success at a matched construction
  budget. This is closer to the objective than extracting an extra fraction of
  a point from hybrid 152k alone.

## 11. My ranking of likely high-impact avenues

1. **Better supervision allocation and fresher strategically relevant targets.**
   Sharing the opening, pooled query reservoirs, groupwise truncation and
   replay weights interact in ways we have not measured adequately. This is
   the strongest current candidate for substantial learning efficiency gains.
2. **Numerically and algorithmically reliable local improvement.** Test the
   finite-difference/refresh interaction and early convergence before paying
   for more updates everywhere.
3. **Uneven depth selected by actual marginal benefit, with matching data.**
   B is a first heuristic, not evidence that selective depth cannot work.
4. **Representation/output changes guided by the discovered error.** Especially
   conditional hand interactions and belief-direction behaviour; less confidence
   in a large win from another collection of redundant summaries alone.
5. **Backwards target propagation and coherent value modelling.** More ambitious,
   potentially better at making compute compound, but justify the complexity
   with the earlier diagnostics.

Evaluation is an enabling requirement across all five, not an optional last
step. My conclusion is **we should not declare peak performance**. We should
also not assume that another night of the same loop will uncover a much stronger
policy. The next useful expenditure is a small set of experiments that identifies
which part of the loop is failing to turn additional compute into better decisions.

---

## 12. Execution log: 14 November diagnostics

### Learners paused; completed state preserved

Following authorization, both strong learners are paused at their last saved
states: **A21 and B12**. Unsaved collection work for A22/B13 was interrupted;
resuming later repeats that partial collection. Completed models, replay, Adam
state, scores and logs are retained. No automatic training resume or long run
is scheduled. Dashboards remain available. Pause receipts and isolated results
are under `artifacts/pbs_plateau_20261114/{A,B}` on their respective VMs.

### D0: measured replay allocation and errors

The complete saved-replay inference audit took **3.91 seconds on A and 2.45
seconds on B**, excluding process/import startup. These are the actual training
sampling probabilities, renormalized after excluding validation rows:

| Training allocation | A21 | B12 |
|---|---:|---:|
| Empty-opening labels | 5.67% | 5.67% |
| Early nonempty PBSs, latest claim index <23 | 11.38% | 7.29% |
| Middle PBSs, indices 23–47 | 29.92% | 27.03% |
| Early PBSs from extra query labelling alone | 2.30% | 2.21% |
| All extra-query-labelled PBSs | 63.29% | 75.42% |

Thus the nominal 50% query **time** budget gives much more than 50% of fitting
mass to query labels, but very little of that mass goes to early positions.
Whether that is harmful remains to be tested; it is not sufficient to compare
raw label counts or claim that all early states are missing.

| Belief-weighted RMSE against stored labels | A21 P1 | A21 P2 | B12 P1 | B12 P2 |
|---|---:|---:|---:|---:|
| Training, actual fitting weights | 0.0593 | 0.0767 | 0.0557 | 0.0723 |
| Validation, actual selection weights | 0.0861 | 0.1446 | 0.0846 | 0.1555 |
| Validation, counterfactual hand weights only | 0.1100 | 0.1901 | 0.0902 | 0.2013 |

The per-head generalisation difference is substantial. B's all-P1-to-act PBS
distribution is expected for its even-depth blocks; both value heads are still
trained. These errors do **not** establish which head is closer to the true
game value because stored targets come from changing approximate teachers.

The initial solver panel contains 124 A PBSs and 121 B PBSs, all from the saved
validation split, stratified by region/public key and ordinary/query source.
The first pass uses four per key (32 per GPU), including very early roots at
indices 5 and 14. Both GPUs passed the actual-5v5 eager/graph, repeated-reset
and root-backup numerical gates before the comparisons began. No opening
reconstruction or whole-game evaluation is needed for this pass.

### First completed solver panel and short fitting screen: A21

The 32-position A panel finished in **8.93 GPU-minutes**, including numerical
gates. Four current-model configurations were compared where relevant:
production budget, 4,096 updates with refresh4, 4,096 with refresh1, and 8,192
with refresh1. Early positions also received a 1,024-update comparison.

**Important finding: a longer solve is not a reliable oracle here.** At the
two early public keys, production 4,096/refresh4 differs from 8,192/refresh1 by
13.2% mean root-policy TV, but by only -0.00162 signed utility under the latter
solve's common action-value surrogate. Middle keys show similar separation
between policy movement and this small surrogate difference.

One later sparse PBS is a counterexample to treating 8,192 as the reference:
at latest-claim index55, the 8,192 target differs by about **0.210 weighted
RMSE** from the 4,096 target for one position. Its average root policy also
falls substantially below immediate CALL on some hands. An acting player's
locally optimal continuation cannot be worse than the action of calling now
on a supported hand. This does not identify the cause, but it is a stronger
warning than a category-frequency change. We are testing arithmetic precision
and the finite-difference formula before drawing a convergence conclusion.

Conversely, the last four-raise region is stable: longer solves barely change
targets or actions, while prediction RMSE remains about **0.104** on these
eight PBSs. The group at index64 is terminal within the local tree, so its
remaining prediction error cannot be explained by stale neural leaf values.

Four isolated warm refits took **44.2 seconds total**, retaining the same
initial network/Adam and the same original validation-selection weights.
Fresh solver targets were used only for diagnostic scoring, never fitting or
checkpoint selection:

| Warm refit | Selected additional updates | Original validation RMSE |
|---|---:|---:|
| Unchanged A21 | — | 0.118997 |
| More of the current Huber fitting | 0 | 0.118997 |
| MSE with unchanged sampling | 300 | 0.118442 |
| 30% early / 40% middle / 30% later training allocation | 1,200 | 0.118725 |
| Only recently labelled rows, unchanged validation | 0 | 0.118997 |

MSE and the early allocation improve some early fresh-target errors, but MSE
worsens the late group. Neither produces a broad improvement sufficient to
justify a training restart. Extra ordinary fitting does not recover a large
missed gain on this frozen replay. This screen is not a test of collecting
better data or running several learning rounds with a new distribution.

An additional cheap diagnostic checks the acting head against exact CALL.
At middle indices23 and35, A21's prediction is more than0.01 below CALL on
39.0% and29.3% of the tested hand-weight mass, respectively; mean shortfalls
are0.0116 and0.0132 utility. Targets usually violate this much less, although
the unstable long solve above is an exception. An actor-specific lower bound
could be useful eventually; applying it to both heads would be incorrect,
and preserving zero-sum consistency requires care. No such change has been
made to the learner.

### Follow-up: GPU B, numerical stability, and independent positions

B's selective-tree comparison completed **24 PBSs across six public keys in
25.62 GPU-minutes** and stopped at the diagnostic time cap. It did not cover
the two latest keys. These are frozen B12 solves, not comparisons of B12
against A21 on identical positions.

| B12 region | Prediction versus fresh production target, mean PBS RMSE | Stored label versus fresh production target | Production versus 8,192/refresh1 root-policy TV | Production policy's signed common-Q difference |
|---|---:|---:|---:|---:|
| Early: indices 5,14 | 0.0713 | 0.0303 | 12.66% | -0.00176 |
| Middle: 23,35 | 0.0776 | 0.0305 | 8.09% | -0.00002 |
| Later: 48,54 | 0.1475 | 0.0159 | 3.32% | -0.00485 |

The common-Q column freezes the comparison solve's action values. It is a
local surrogate, **not a whole-game gain, best-response value, or proof that
8,192 is better**. A large policy change can have little value difference
when several actions are close. That weakens the argument that changing
opening category frequencies alone establish distance from equilibrium.

The numerical follow-up uses the exactly equivalent linear-CFR-AVG correction:

```text
old:       ((t + 1)/2) F_t - ((t - 1)/2) F_(t-1)
candidate: F_t + ((t - 1)/2) (F_t - F_(t-1))
```

The candidate avoids subtracting two large, almost equal products. Three
unit checks pass: weighted telescoping, first-update semantics, and a
float32 cancellation example. Production solver files have not been changed.

A 2-by-2 experiment separated this algebraic change from PyTorch's `high`
versus `highest` float32 matmul setting. On the problematic index55 PBS,
target discrepancy from the highest-precision/stable reference was:

| Arithmetic | Target RMSE on the problematic PBS |
|---|---:|
| Current `high`, original formula | 0.2100 |
| `high`, stable formula | 0.000076 |
| `highest`, original formula | <0.000001 |

This identifies **real numerical sensitivity**, not a reason to call the
8,192-update result an oracle. The stable algebra was effectively free in
this test; `highest` matmuls cost about 6–25% more on the tested groups.
The complete 2-by-2 test took **4.46 GPU-minutes**.

We then tested **32 different held-out PBSs** in **2.71 GPU-minutes**. At
normal production budgets, changing precision and algebra together moved
values by mean RMSE 0.0037, 0.0141, 0.0169, 0.0178 and 0.0239 at indices
5,14,23,35,48 respectively. At the latest two keys the differences were
only 0.00014 and 0.00003. CALL deficits generally decreased in the middle
groups, but there were exceptions: at one index55 stress-test position the
new result had a larger deficit. **This is not a uniform improvement or a
measured playing-strength gain.** Fixing cancellation is sensible numerical
hygiene; its effect on the learning plateau is still unproven.

### Fitting: little evidence for a large gain from more of the same

B's four warm refits took **90.5 seconds**. Original validation RMSE was
0.125166:

| B12 warm refit | Selected additional updates | Validation RMSE |
|---|---:|---:|
| Current Huber | 3,100 | 0.124614 |
| MSE | 3,900 | 0.123899 |
| 30/40/30 regional allocation | 2,400 | 0.124703 |
| Recently labelled rows only | 0 | 0.125166 |

The largest reduction is about **1.0% relative RMSE**, not an order-of-magnitude
change. Training and selection used the original replay; fresh solver panels
were kept out of fitting and model selection. These short warm tests cannot
rule out better cold training or better labels.

### Value-head structure: a useful warning, not yet a remedy

Two additional checks cost roughly **1.5 seconds per model**:

1. **Seat symmetry.** In equal-hand-size 5v5, swapping the two range factors
   and the actor should swap an exact continuation game's two value vectors.
   An exact-CALL control satisfies this. The networks can disagree substantially:
   weighted swap discrepancies are about 0.43/0.50 for A's two heads and
   0.66/0.69 for B's. Much of B's swapped input is outside its training support:
   its even-depth blocks supply P1-to-act PBSs. This is evidence against treating
   the network as a generally calibrated value function, but does **not** show
   B actually queries those swapped positions during play.
2. **Belief-direction consistency.** For a differentiable exact equilibrium
   value, hand values agree with the corresponding derivatives of the
   unnormalised scalar game value. Aggregate zero-sum projection does not
   enforce this. The median per-PBS derivative/head mismatch was about
   0.214/0.244 for A and 0.209/0.246 for B. Exact CALL passes the same harness
   to floating-point precision. Random 10% range perturbations produce much
   smaller scalar discrepancies, around 0.001 utility, so the derivative
   figures must not be read as policy losses. Sparse-range outliers also
   make the means misleading; use the medians reported here.

The derivative check used float64 because input derivatives can overflow
float32 on nearly absent types. It only weights positive-posterior support.
At nondifferentiable game values the correct statement uses supporting
sub/supergradients rather than a unique derivative. These are diagnostic
consistency conditions, **not exploitability estimates**.

We tested 25% and 50% seat-swapped training augmentation while retaining fixed
global P1/P2 outputs, original validation weights, and the original validation
exclusion in both orientations. A's 25% variant selected 3,400 updates and
lowered validation RMSE from 0.118997 to 0.118043; its fresh-target errors were
mixed and worsened in the middle. A's 50% variant and both B variants selected
the unchanged model. The screens took **45.8 seconds on A and 15.5 on B**.
Therefore symmetry is a structural opportunity, **not a demonstrated easy
warm-start win**. Approximate teachers and B's history-dependent depth guide
also need not themselves obey exact seat symmetry.

### Hardware interruption during the final lightweight checks

After the solver, validation and fitting screens finished, GPU A stopped
initialising CUDA. SSH/files remained available; `nvidia-smi` reported device
fields as `ERR!`/`N/A` with no running GPU process. The remaining replay-only
audit was moved to that VM's CPUs. GPU B remained usable. No driver reset,
instance replacement, artifact deletion, or learner restart was attempted.
Completed diagnostic results were saved before the fault.

### A concrete data-pipeline issue: the row cap binds before the time budget

Re-reading the completed-round logs changes how to interpret the nominal
"50% query budget":

- **A16–A21:** every query phase stopped at **8,192 labels**, using only
  **34–63% of its allowed query time**. The phases lasted 15.7–29.2 minutes,
  against collection phases lasting 85–94 minutes.
- **B8–B12:** all reached 8,192 labels too, using 73–100% of the time allowance.
  B7 hit the time limit first, at 5,771 labels.
- The collector retains a 16,000-row random reservoir from roughly 327,000
  captured A queries or 140,000 B queries per recent round. The unique shared
  opening contributes at most **2,048 captured queries**, irrespective of the
  number of game trajectories sampled from it. Before groupwise labelling,
  a uniform reservoir therefore retains only about **100 A / 234 B opening
  queries in expectation** at those capture counts. This is a projection from
  the capture mechanism, not measured provenance: that origin is currently
  discarded, and later blocks also contribute early-claim positions.
- Labelling randomly orders entire `(last,actor)` groups, consumes one group's
  rows, then moves on until the global cap/time limit. This can turn group
  order and abundant inexpensive positions into a large part of the effective
  curriculum. A21 had 469 early query labels; A19 had only 100. B12 had 167.

This does **not** prove early labels should dominate, but it gives us a more
specific intervention than "increase replay" or "fit longer": reserve query
capacity for opening-derived/frontier and early/middle strata, retain their
origin and capture iteration, and allocate labelling in bounded batches across
strata. Keep uniform-legal coverage as well as reach-weighted samples. Filling
otherwise unused query time with more late rows would not address the observed
imbalance. No production sampling change has been made in this diagnostic.

### Output clipping and an actor-only CALL constraint

We scored the entire saved replay using the existing network and, separately,
an inference-only constraint candidate. It raises **only the acting head** to
at least exact CALL, then shifts the other head toward -1 enough to restore
the zero-sum mean. It preserves `[-1,1]` and is disabled at the opening, where
CALL is unavailable. These invariants were checked on every audited row.

| Held-out measure | A21 | B12 |
|---|---:|---:|
| P1 squared error occurring at clipped raw heads | 8.43% | 3.25% |
| P2 squared error occurring at clipped raw heads | 4.01% | 5.55% |
| Acting-hand mass where prediction is >0.01 below CALL | 18.74% | 16.99% |
| Mean acting-head shortfall below CALL | 0.00682 | 0.00707 |
| Original P1 / P2 RMSE | 0.08606 / 0.14462 | 0.08459 / 0.15549 |
| After the constraint, P1 / P2 RMSE | 0.08435 / 0.14422 | 0.08143 / 0.15545 |

The candidate modestly improves agreement with held-out labels without fitting.
It does not establish a stronger policy: applying it at every leaf changes the
search game and must be tested there. Nor is this a root safety gadget. The
small fraction of error on clipped heads makes clipping a less compelling
explanation of the current plateau than data/target coverage. A's CPU audit
took 70.3 seconds; B's GPU audit took 1.34 seconds, excluding startup.

### Same-PBS depth comparison: where breadth might earn its cost

On **six held-out B12 PBSs** (two each at indices35,48,54), compare complete
two-ply, B's selective 2+2 tree, and complete four-ply. All use the **same
frozen network, same beliefs, refresh1, stable correction and highest matmul
precision**. Even depths keep the leaf actor unchanged, avoiding B's unsupported
opposite-actor input distribution. This first comparison took **5.12 minutes**;
a production-path timing follow-up took **22.2 seconds**.

| Latest index | Selective 512: seconds for two roots | Full four-ply 512: seconds | Full four-ply 2,048: seconds | Full512 versus Full2048 target RMSE | Full512 versus Full2048 root TV |
|---|---:|---:|---:|---:|---:|
| 35 | 6.27 | 34.60 | 136.35 | 0.00507 | 1.51% |
| 48 | 4.15 | 6.70 | 25.33 | 0.00568 | 0.58% |
| 54 | 3.30 | 3.74 | 13.86 | 0.00334 | 0.26% |

At index35, actual production B uses **2,048**, costing22.92 seconds on these
roots; the512 row is an additional comparison. At indices48/54,512 is the
production update count. Timings include solver setup and are for tiny batches;
they are not full-round throughput forecasts.

Full512 was close to Full2048 on this small set. At index48, selective512's
target discrepancy from Full2048 was0.0479 versus0.00568 for Full512. At
index54 the discrepancy was0.00817 versus0.00334. Complete four-ply is only
1.1–1.6 times the cost of selective512 at these later positions, but is much
more expensive earlier. This makes **broader later trees at a moderate update
count** a better-target candidate; it does not establish that the deeper
targets are true values or that whole-game strength improves.

The network's error against Full2048 remains large: mean PBS RMSE0.114,
0.132 and0.211 at the three respective keys. More depth does not make the
distillation problem disappear. The generic two-ply implementation used in the
initial comparison is also slower than our specialized path; the follow-up
measured specialized2,048 at2.98/2.27/2.04 seconds for these groups. Do not use
the generic two-ply timing to justify a speed claim for deeper search.

### The difficult head mostly tracks who is waiting, not a fixed seat

A's actor-stratified validation errors are informative:

| Player to act | P1 RMSE | P2 RMSE |
|---|---:|---:|
| P1 | 0.0802 | 0.1500 |
| P2 | 0.1188 | 0.1002 |

B contains only P1-to-act blocks, so its large P2 error conflates seat and
nonacting role. A suggests that predicting the value of **the player who must
respond to the actor's choices** is harder than predicting the actor's value.
The groups differ in position and belief distribution, so this is not a
controlled causal result. Still, representation/baseline work should examine
this role-specific error rather than assume the fixed P2 head is inherently
broken. Exact CALL is a direct available action for the actor; the other
player's value must also describe how the actor uses its private hand.

### Final correctness check: tiny regrets can cause large policy differences

The generic tree and specialized two-ply array solver should describe the same
two-ply calculation. A short **float64, refresh1, stable-correction** check on
one sparse B12 position at index54 found agreement at one update, but a maximum
conditional-value difference of 0.00992 after32 updates when P1 acted first.
Reversing the actor/ranges gave agreement to about 4.3e-11. These are maxima
over hand coordinates, not posterior-weighted RMSEs or win-rate changes.

A step-by-step trace found the first large policy difference immediately:
one implementation had a single positive cumulative regret of **3.31e-24**;
the other had all-zero regrets. Regret matching therefore selected a pure
action versus the uniform distribution over six actions. This is how an
apparently negligible rounding discrepancy can alter subsequent beliefs and
neural queries. It is separate from the large-product cancellation diagnosed
above; float64 alone did not remove it.

As an isolated diagnostic, ignoring cumulative regrets below
`1e-14 * update * root_counterfactual_mass` restored the problematic32-update
comparison to **4.8e-13 maximum value error / 1.9e-14 policy error**. Increasing
that threshold to1e-12 left a value difference of0.00252. This supports numerical
tie sensitivity, but is **not** a validated production threshold. Rare histories
can have legitimately tiny regrets, and thresholding introduces a new boundary.
The unmodified equivalence test remains recorded as failing; we have not hidden
it by changing its tolerance or declared all solver cases equivalent.

The final trace and threshold checks took **9.55 GPU-seconds**, excluding
startup. No production regret-matching implementation was changed. Before a
new training recipe, use scale-aware treatment of subtraction roundoff and
test the two solver paths on a larger set of sparse and ordinary beliefs,
including both actors. Preserve genuine low-reach decisions. The existing
whole-game scores still measure the policies actually played; this result
does not retroactively invalidate those scores or prove the source of the
whole learning plateau.

## 13. What this diagnostic session changes

![Frozen A21 and B12 data allocation, fitting and numerical diagnostics](../../figures/pbs55_plateau_diagnostics_20261114.png)

The figure reports saved-target errors and local numerical comparisons.
None of its panels measures exploitability or a whole-game strength gain.

### Priorities for the next recipe, in order

1. **Make the local solver numerically dependable before raising its budget.**
   Adopt the algebraically equivalent finite difference after testing both
   implementations; resolve the tiny-regret issue with a meaningful numerical
   rule. More updates are not automatically better when rounding can change
   which beliefs the network sees. Use higher-precision reference checks to
   assess production arithmetic, rather than simply calling a longer solve an
   oracle. This is a correctness priority, not a promised strength improvement.
2. **Change which queries receive labels.** Keep opening provenance and capture
   iteration, reserve capacity for opening-derived and early/middle queries,
   and interleave bounded labelling batches across strata. Preserve uniform
   legal-action coverage and reach-weighted coverage. The current row cap and
   reservoir can give expensive early search very little subsequent supervision.
   For example, a future diagnostic allocation could split the extra labels
   equally across opening-derived, other early, middle and late origins; that
   would be a test allocation, not an established optimum. Use a separate,
   fixed validation panel and record the resulting actual fitting mass.
3. **Spend deeper-search compute where complete trees become affordable.**
   Full four-ply at512 updates was close to full four-ply at2048 on this tiny
   later-position panel. At indices48/54 it cost only about1.1-1.6 times selective
   four-ply at512. This supports a bounded larger-panel comparison of broader
   late labels, while retaining stronger iteration budgets earlier. It does
   not support uniform four-ply everywhere or guarantee accurate neural leaves.
4. **Revisit the difficult value head with better data.** The nonacting head
   is especially difficult, and an actor-only CALL constraint improves stored
   target agreement modestly. Investigate its conditional values and target
   consistency before replacing the entire representation. Symmetry checks and
   the game-value derivative relation are useful diagnostics, but our present
   approximate teachers are not exact equilibrium oracles.

### What did not earn a new long run

- More of the same fitting: the best short warm refits reduced overall held-out
  RMSE by about0.5% on A and1.0% on B. Fresh-target errors were mixed.
- Seat-swapped augmentation: one A variant gained about0.8%; neither B variant
  selected a changed model. Off-distribution symmetry failures alone did not
  identify a successful training fix.
- Clipping as the main explanation: only3-8% of the held-out squared error
  occurred at clipped raw heads. A different output map might still help,
  but this audit does not make it the first intervention.
- Opening-frequency instability as proof of poor play: local policy changes
  were much larger than their value differences under a common frozen backup.
  We still need a useful attacker; head-to-head wins against hybrid do not
  establish distance from equilibrium.

**My current interpretation:** the evidence is more consistent with uneven
supervision, imperfect bootstrapped targets and numerically sensitive search
than with a simple shortage of gradient steps. These are testable hypotheses;
we have not measured how much any proposed fix reduces exploitability. A
continuation of the unchanged long runs would provide less information than
fixing the numerical issues and testing a better query allocation first.

### Retained evidence and machine state

- Saved learners: A21 and B12, both paused. No automatic resume or long job is
  scheduled by these diagnostics. GPU B remains rented and available.
- GPU A instance55757575 is **stopped**, with its disk/checkpoints retained,
  following explicit approval. Vast reports `actual_status=exited`,
  `intended_status=stopped`. It was not destroyed. The only CPU fallback was
  a70-second replay audit on the VM; all subsequent solving used GPU B CUDA.
- Compact local results: `artifacts/pbs_plateau_20261114/A` and `/B`.
  Full replay/model/panel artifacts remain on the VM disks. No large checkpoint
  was loaded or downloaded onto the laptop for this session.
- A evidence archive:161,923 bytes,38 files,
  SHA256 `fc0c7ae7a74a4b9b88e33a8de15c65adb91a4d91a23cda829310b753a357100e`.
  Its downloaded archive and every manifest member were verified locally.
- B evidence archive:158,504 bytes,39 files,
  SHA256 `e92f958d3abcfb97114e33a09a550709ecc63f619d2d57f39dd95aa2d500ec79`.
  The downloaded archive and every manifest member were verified locally. It
  contains the final equivalence trace and exact diagnostic/solver sources.
  The JSON files retain per-position results and explicit caveats.

Main new tools are `pbs_plateau_diagnostics.py`, `pbs_plateau_depth.py`,
`pbs_plateau_equivalence.py`, `pbs_plateau_coherence.py`, `pbs_plateau_output.py`
and `package_pbs_plateau.py`, all under `scripts/`. They are bounded diagnostics,
not replacements for the learner. `tests/test_pbs_cfr_avg_numerics.py` checks
the equivalent finite difference's telescoping identity, first-update behavior
and cancellation improvement. Production solver files remain unchanged by
this diagnostic session. All three numerical unit tests passed locally.
