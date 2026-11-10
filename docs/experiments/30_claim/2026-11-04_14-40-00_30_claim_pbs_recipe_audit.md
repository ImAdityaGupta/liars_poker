# PBS30: code, learning recipe and evaluation audit

**4 November 2026. Saved-artifact audit; existing evaluations left running.**

## Assessment

There are credible ways to improve this recipe before committing another long
run. The strongest evidence points to **the value-learning contract, coverage
and allocation of compute**, rather than a need for a much larger network.

The implementation has the essential repeated-search structure. I did not find
an arithmetic error in the reviewed deal weighting, counterfactual backups or
hidden-policy mixture accounting that explains the result. That is narrower
than certifying the whole system. I did find two concrete weaknesses:

1. **The critic predicts utilities outside the game's possible payoff range,
   and some of those impossible values propagate into training targets.**
2. **Exactly zero action support frequently causes a complete reset of one
   belief factor to uniform.** This discards prior information at precisely the
   deviations for which continuation behavior matters.

Neither establishes causation for the measured policy gap. Both deserve direct
tests before assuming that depth two, insufficient model capacity, or ReBeL
itself is the limiting factor.

My preferred next recipe is: keep the sampled-block construction, improve and
bound the critic, spend more of our existing budget fitting it, explicitly train
on search-query beliefs, and use terminal-payoff subgame teachers where the
remaining tree is small. Test deeper blocks selectively after those changes.
Do not replace every interior action with a new solve or average away the
matching continuation beliefs.

![Saved-data audit](../../figures/pbs30_recipe_audit_20261104.png)

The figure's error curves compare each saved model with its own round's saved
bootstrap targets. They are **not a fixed oracle benchmark or exploitability
curves**. Zero counts at the first claim and final claim are expected: a
two-raise boundary cannot end at the first claim, and the final claim is handled
as an exact forced CALL.

## 1. What the results establish

The [current experiment](2026-11-04_04-41-47_30_claim_pbs_overnight_learning.md)
completed 61 learning rounds, about six measured training hours, and 1,088,740
saved target rows from 999,424 starting trajectories. Training started with a
zero output layer, without blueprint or oracle supervision.

The completed larger match against the historical 1,110-minute O4 policy was:

| New resolver | Games | Win rate | 95% sampling CI |
|---|---:|---:|---:|
| P1 |8,192|48.9502%|[47.8684%,50.0330%]|
| P2 |8,192|48.7793%|[47.6977%,49.8621%]|

This is a modest head-to-head deficit, not evidence that the new method cannot
work. The historical reference has documented **1.7200% exact exploitability**;
its 1,110-minute training history and recipe selection are not a controlled
equal-compute comparison with this six-hour first run. See
[best policies](../../explainers/best_policies_by_spec.md#30-claim-spec-one-exact-result-other-scores-are-lower-bounds).

### The fixed opponent already gives us a useful attack bound

An important refinement to our earlier discussion: the two head-to-head scores
can be combined as

\[
g_{\mathrm{historical}}=100\%-W_1(\pi_1,H_2)-W_2(H_1,\pi_2)
=2.2705\text{ percentage points}.
\]

Here the historical policy supplies an executable attacker in each seat. At
the population level this is a **lower bound on the new policy's full gap**,
because a best response can do at least as well as those fixed attackers.
It is not necessary for either fixed attacker to be trained against the new
policy. No assumption of a 50% equilibrium value in each individual seat is
needed.

The estimated bound has an approximately **[0.7397,3.8014] percentage-point
95% interval**, using an independent-seat normal approximation. This is a
different interval construction from the conservative combined Wilson intervals
on the dashboard. Sampling noise means the point estimate alone is not a
certified lower bound. This interval still overlaps the reference's 1.72% exact
gap; we cannot yet conclude a statistically clear exploitability ordering.

The earlier D1 results remain much less useful: one check completed only
160 P1 games, another only 64. Their broad or negative measured gaps are not
evidence of equilibrium. The larger D1 job was still constructing queries during
this audit; its result is not used to select the recommendations below.

**Recommendation:** report the historical-opponent discovered gap alongside D1.
It is already a useful, comparatively cheap measurement. Preserve the individual
seat scores and distinguish both attack bounds from exact exploitability.

## 2. What the code actually does

The main implementation paths reviewed were:

| Component | Location | Finding |
|---|---|---|
| Correlated deals and local tree factory | [pbs30_runtime.py](../../../scripts/pbs30_runtime.py) | 35 rank-count hands, full 35-by-35 deal kernel, depth two |
| Regrets, leaf backups and sampled iterates | Same file, `Engine`; [pbs18_core.py](../../../scripts/pbs18_core.py) | Alternating CFR+, exact terminal CALL values, current-iterate neural leaf beliefs |
| Collection and fitting | [pbs30_training.py](../../../scripts/pbs30_training.py) | Frozen teacher per round; sampled trajectories; four-round replay |
| Exploratory belief updates | [pbs30_sampling.py](../../../scripts/pbs30_sampling.py) | One exploring player per block; zero-factor fallback; impossible-joint rejection |
| Value representation | [pbs18_value_v2.py](../../../scripts/pbs18_value_v2.py) | Two hand-value heads, zero-sum centering, no general output bound |
| Hidden defender population and D1 | [pbs30_evaluation.py](../../../scripts/pbs30_evaluation.py) | Own-reach particle weighting; D1 replans during actual games |
| Live game scoring | [pbs30_batched_eval.py](../../../scripts/pbs30_batched_eval.py) | Fresh defender randomness; retains the block until its boundary |

### The mathematical representation is appropriate

The two vectors are hand-likelihood factors, not independent posterior hand
probabilities. With the deal kernel \(D\), the joint distribution is proportional
to \(D_{xy}r_1(x)r_2(y)\). This accounts for card removal, including impossible
hand pairs. Normalizing each factor separately loses only a common scale.

Terminal truth and the kernel are symmetric in hands for this symmetric game.
The value network's actor canonicalization is consequently appropriate here;
this is not automatically a reusable implementation for asymmetric games.

The full public history need not be an additional network input once the last
claim, actor and correct belief factors are known: those determine this game's
remaining legal actions, payoffs and conditional deal distribution. The current
compression is not equivalent to discarding earlier actions without updating
beliefs. Nor are rank-count marginal summaries a lossless substitute for the
full hand distribution.

### Search, targets and play are different objects

- Each local solve starts from uniform legal policies and zero regrets.
- Each of 512 **full** updates updates both seats, using fresh leaf beliefs
  before each seat's regret update.
- Targets average post-update root hand values with linear iteration weights.
  The optimization reuses the previous post-update backup; the final backup
  includes the final iterate. Existing equivalence tests cover this accounting.
- Deployment samples one full iterate with linear weights, retains that block,
  and propagates its beliefs before resolving at the boundary.
- There is no policy network and no Brown-style opt-out gadget in this path.
- The finite 128-particle approximation belongs to the **attacker's model**.
  The actual defender uses independent fresh randomness. Increasing that
  population strengthens/changes the measurement, not the deployed policy.

Unlike the earlier M/R continuation-table work, these labels are not averages
of sampled win/loss rollouts for a fixed pair of policies. Conditional on a PBS
and frozen network, the local backup enumerates hands and actions; its main
errors are approximation and finite search, not binomial rollout noise.
Additional starting trajectories primarily improve coverage. There is also no
fixed B suffix or frozen opening table in this recipe: the learned continuation
service influences play throughout the game. It can still favor premature
termination if it misvalues future play, but that would not be anchoring to B.

All collection roots currently have actor P1, because two public actions
preserve the acting seat. This is expected, not missing P2 training: P2's
decision is inside each block and both players receive hand-value targets.

### Comparison with ReBeL

The paper uses bootstrap root hand-value targets, exploration, recursive
search and optional policy warm starts. Its Liar's Dice setup uses 1,024
alternating seat updates; our 512 full updates likewise perform 1,024 seat
updates. Their nominal counts do **not** imply that we use half the search.
Its small-game network has two 256-wide layers, with GeLU/LayerNorm; ours has
three 512-wide SiLU layers and substantially richer features. More width is
not the obvious missing ingredient. The paper also reports that data generation
dominates computation. [Paper, sections 5–7 and Appendix E](https://arxiv.org/pdf/2007.13544).

The released CFR implementation discounts signed regrets in its linear mode;
ours clips cumulative regrets at zero. It accumulates traverser values before
that seat's update; ours labels full post-update profiles. These are real
convention differences, not proof of a bug. [Reference solver](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.cc).

Its released training runner samples a search iteration uniformly, whereas its
sampled evaluator uses weighted even half-iteration counts. We use linear
sampling for both collection and deployment. Its sampled recursive evaluator
also retains the interior block and recurses at leaves. We should preserve that
structure while testing any sampling change. [Reference recursive code](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc).

## 3. Confirmed weaknesses and their implications

### A. Impossible values enter both inference and bootstrap supervision

`FeatureValueNet.from_features()` centers the two heads so their marginally
weighted sum is zero. That constraint does **not** restrict individual values
to the game's signed utility range, [-1,1].

A deterministic CPU sample of 4,096 rows plus the opening row from round61 found:

| Quantity | Measurement |
|---|---:|
| Predictions outside [-1.001,1.001], all hand entries |6.2084%|
| Same, restricted to possible hands with positive own reach |5.3668%|
| Largest absolute prediction on a possible hand |1.69791|
| Largest absolute saved target on a possible hand |1.16660|
| Targets outside [-1.001,1.001] |0.1137%|

These are not just undefined values for impossible hands. A conditional
utility of 1.69791 would correspond to a 134.9% win probability. The larger
target values show that neural overestimates can feed back into supervision.

This is a concrete failure of a known value constraint, though its contribution
to exploitability remains unmeasured. The data sample contains stored collection
roots; it does not quantify violations at every leaf queried during search.

**Recommended test:** compare the frozen model with a bounded, zero-sum-consistent
output transform, then train a critic with that constraint built in. Do not
blindly apply a tanh followed by the existing centering: centering can move
values outside the bounds again. A small box-and-weighted-zero-sum projection,
or another transform enforcing both constraints, is appropriate. Mask only
genuinely undefined hand entries in the supervised objective.

A projection can change policies and targets, so use an explicitly named
candidate; do not silently change the checkpoint currently being evaluated.
Refreshing targets under the new critic is ultimately necessary, since merely
fitting the old impossible labels more accurately is not the goal.

### B. Zero-support belief resets are frequent

The code computes a new factor as old factor times the selected action
probabilities. If its total is exactly zero, `valid_range()` returns a uniform
factor. Over the completed run, the logs contain:

- **258,302 fallback events / 999,424 starting trajectories**: 0.258 events per
  start, not a claim that 25.8% of distinct games reset.
- **1,036 recorded impossible-joint branches** discarded after the repair.
  Round1 predates that counter; its missing field is not evidence of zero events.

The frequent resets and the rarer incompatible-joint events are different
phenomena. The latter caused the original crash; fixing it did not remove the
former.

Suppose a prior factor is `[0.9,0.1,0,...]` and an explored action has zero
probability for every hand. The present fallback becomes uniform over all
hands. Under a small hand-independent action tremble, the limiting posterior
instead retains `[0.9,0.1,0,...]`. Thus the fallback can erase information from
earlier actions, not merely avoid a divide by zero.

The reference adds very small positive reach and regret terms in double
precision. Its `1e-80` constants cannot simply be copied into our FP32 solver:
they would underflow. [Reference constants](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.h),
[normalization helper](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/util.h).

**Recommended test:** define one consistent off-path convention, such as a small
full-support action mixture, and use it in local backups, sampled policies,
collection, actual play and attacker reconstruction. Test sensitivity to its
size. An alternative prior-preserving fallback needs the same consistency
review; it is not a general safety theorem. Record reset frequency in actual
attacked games, which the current collector counter does not tell us.

### C. We barely budget for fitting, and usually stop while its score is improving

| Completed training work | Time | Share |
|---|---:|---:|
| Search/collection |350.16 minutes|97.16%|
| Fitting |10.25 minutes|2.84%|

**53/61 rounds selected step2,000**, the final allowed fitting checkpoint.
Six chose step1,500, one step1,000, one step500, and none chose the unchanged
model. This supports testing more fitting; it does not prove that additional
steps will improve true values or gameplay.

Doubling fitting work across the existing run would add roughly **10 minutes**
if fitting cost scales similarly. That is much cheaper than doubling collection
or search. Conversely, each round already makes about two million sampled
training-row presentations, so this is not simply a lack of SGD exposure.
Optimization, weighting, stale labels and model bias must be distinguished.

**Recommended first screen:** use the same saved replay and persistent Adam
state for an extended fit, with unchanged architecture. Check held-out errors
by region and counterfactual support, then actual policy scores. A second,
bounded-output candidate tests the concrete issue above. No new collection is
needed to discover whether these changes can fit the existing supervision better.

### D. Coverage and the validation objective favor easier early states

The final fit sampler assigns:

| Region, zero-based last-claim index | Fit mass | Logged held-out RMSE |
|---|---:|---:|
| Initial opening |5.00%|Excluded from grouped validation|
| Other early roots,0–9 |66.27%|Early combined:0.03803|
| Middle roots,10–19 |9.87%|0.08386|
| Late roots,20–28 |18.86%|0.06883|

The grouped validation split is useful, but the reported all-row RMSE gives
more influence to common regions. It is not a validation set drawn from all
the PBSs encountered inside search. A single opening target also gets 5% of
fit mass even though the critic is never queried as a leaf at the initial root.
Some root supervision may help shared learning; it is not intrinsically worth
that fixed allocation.

The final replay has **75,865 rows**, with only the last four rounds retained.
Round61 has18,293 rows but10,661 distinct PBSs after rounding factors to six
decimals. Round1 had16,326 rows but only1,214 such distinct PBSs. These are
useful repeated observations, not that many independent states.

**Recommended data change:** retain part of the existing trajectory stream,
but reserve a material fraction of new targets for actual internal search
queries, including deviations and both alternating half-update states. Sample
those queries, solve them independently, and train on the resulting root
values. Simply storing the network's own output at a queried leaf is not new
supervision. Keep a longer, stratified replay of difficult older PBSs, with
target refresh to avoid making stale labels permanent.

For validation, maintain fixed held-out PBS panels from multiple checkpoints,
plus a small refreshed panel from current solver-selected actions and a fixed
attacker. Report errors for each panel separately. Use last claim as a diagnostic
and cost predictor, not as the sole definition of strategic importance.

### E. Counterfactual hands need more attention, not removal

On the round61 audit sample:

| Hand entries | Fraction | RMSE against that round's targets |
|---|---:|---:|
| Positive own reach, compatible with opponent support |74.56%|0.03227|
| Zero own reach, but compatible with opponent support |25.36%|0.06386|
| Incompatible with every opponent hand in support |0.078%|0.18188|

The zero-own-reach hands have approximately twice the error. They are precisely
the hands whose potential deviations can matter to earlier regrets. **Do not
mask them out just because current self play assigns them zero probability.**
Only the third category has an undefined conditional value and zero compatible
opponent mass. Removing its arbitrary target from the fitting loss is principled
but unlikely to be a large improvement by itself, given its tiny frequency.

All-hand loss is already a good feature of our implementation. Add diagnostics
and balanced emphasis for supported counterfactual hands rather than replacing
it with an exclusively on-policy, reach-weighted loss.

## 4. Search and handoff: what to keep, what to change

### The earlier oracle comparison does not indict the current network alone

The [paired18-claim comparison](../showdown_rank6/2026-11-04_03-10-00_pbs18_oracle_network_comparison.md)
found:

| Construction | Exact gap |
|---|---:|
| Round16 neural block agent,32 hidden seeds |2.323379%|
| Same32 opening strategies, accurate terminal tails |2.241872%|
| All256 network-driven opening iterates, terminal tails |1.569628%|
| All256 oracle-driven opening iterates, terminal tails |1.560928%|

Much of that diagnostic discrepancy was finite opening-mixture integration.
It was not proof that the later neural policy had a0.75-point defect. Conversely,
those results do not establish that the30-claim critic is accurate. Its target
distribution, initialization and game differ.

### Depth four everywhere is an expensive change

For the initial root, the number of nonterminal neural leaves is:

| Game | Depth2 | Depth3 | Depth4 |
|---|---:|---:|---:|
|30 claims|406|3,654|23,751|
|69 claims|2,278|—|814,385|

These count leaves with a final claim short of the maximum; maximum-claim
forced calls are exact. Full depth four increases initial-root neural rows
about58.5x at30 claims and357.5x at69. These are branching counts, not measured
runtime multipliers. Batching does not eliminate that work.

**Better first depth experiment:** retain depth two in expensive early trees;
use deeper solves where the remaining public tree is small. An especially
attractive teacher is a full terminal-payoff solve with at most six legal raises
remaining: at most64 public histories, no neural leaf queries. Its equilibrium
is still approximate at finite CFR iterations; call payoffs are exact.

Initially use these as improved value teachers. This tests learning without
also changing the online block boundaries. If deployed later, retain the whole
solved block; do not silently replace its interior policy on the next move.

Depth is **not currently a safe one-argument switch** in PBS30. `Search.tree`
hardcodes depth2, `Population.blockroot` assumes even-ply boundaries, and the
batched evaluator resolves when `ply % 2 == 1`. All must adopt the same boundary
contract before testing a depth4 policy.

### CFR-AVG remains promising, but the existing prototype is not ready to swap in

Appendix I distinguishes theoretical CFR-AVG from an empirical value-extrapolation
variant, whose general depth-limited guarantee is left open. The attraction is
smoother average-belief queries and possible reuse of leaf evaluations; it is
not permission to query an average belief while otherwise keeping every
current-iterate operation unchanged. [Paper, Appendix I](https://arxiv.org/pdf/2007.13544).

Our [CFR-AVG prototype](../../../scripts/pbs18_cfr_avg.py) explicitly supports
average-policy deployment only, performs simultaneous regret updates, and uses
counterfactual-value extrapolation. The current PBS30 evaluator has one policy
for both action selection and belief propagation. A proper candidate needs
separate interfaces where those differ, matching training targets, and independent
mixture checks. Also, differencing noisy network outputs can amplify error.

I rank this as a worthwhile algorithm experiment **after** the cheaper critic
and support tests, not as the first explanation of the current results.

### Warm starts could be a larger efficiency gain than another batching sweep

Every local solve currently forgets all regret information and starts uniform.
A small PBS policy head, trained from existing local average strategies, could
help initialize later searches and reduce the required updates. Early recurring
PBSs are also candidates for exact-state caches.

This must be a genuine warm-start design, including how initial regrets and
averaging weights are constructed. Merely putting a policy into `p` while
leaving incompatible zero regrets is not equivalent. Warm starting can change
which beliefs the critic sees, so measure policy quality per wall-clock second,
not just time per solve. A cache key needs model version, PBS factors, tree
shape, solver settings and sampling convention; latest claim alone is not enough.

## 5. Evaluation is currently limiting the learning experiment

### Why D1 is expensive

Against a neural lookup policy, a defender-response query is cheap. Here D1
requests responses to every candidate raise, and many responses require local
512-update solves for128 private defender particles. Live scoring independently
searches for the actual defender as well. This explains why the historical
million-game evaluator's speed cannot simply carry over.

The current fixed-opponent sweep reached28.74 games/second at batch4,096.
That speed is not a measured D1 rate. The P1 defender requires many new
post-response blocks; against P2, more early responses lie inside the already
constructed opening block. This is a structural source of seat asymmetry,
alongside implementation overhead.

### Fixes with a clear purpose

1. **Use fixed game counts for decisive comparisons.** Equal wall budgets left
   P1 with tiny samples. A wall cutoff can also censor slow game batches in an
   outcome-dependent way; ordinary Wilson intervals do not account for that.
   Treat truncated records as operational diagnostics.
2. **Persist attacker work for precision upgrades.** Rebuilding a deterministic
   frozen-checkpoint attacker from scratch discards expensive query/cache work.
   Version saved attacks by model, solver, particle seed/count and belief rules.
3. **Report effective particle support by hand/history.**128 nominal particles
   need not mean128 useful posterior particles after conditioning on actions.
   More games reduce outcome noise, not attacker approximation error.
4. **Keep actual defender randomness hidden and independent.** Do not speed up
   the evaluation by handing the attacker the realized defender iterate or
   replacing the actual defender with the attacker's finite population.
5. **Consider conditional terminal scoring.** Integrating compatible hidden
   hands instead of sampling a binary result can reduce variance, but it must
   condition on the actual public path and defender seed correctly. This is
   an evaluator extension to verify, not a free change to the present CIs.

The current dashboard does not expose effective particle support or the rate
of belief resets in actual attacked games. Those would be more informative
than another nominal particle-count label alone.

## 6. Ranked next experiments

These are proposals, not newly launched jobs. Existing saved round61 evaluations
continue unchanged.

| Priority | Candidate | Why it could help | Smallest useful test / main risk |
|---:|---|---|---|
|1|Bounded, zero-sum-consistent critic|Removes observed impossible utilities and their bootstrap feedback|Frozen-model transform plus saved-data refit; verify supported-hand bounds and gameplay|
|2|More effective fitting on saved replay|Only2.84% of compute is fitting;53/61 fits selected their last checkpoint|2k versus4k/8k fitting steps, same data; target fit can improve without policy improvement|
|3|Consistent off-path support and beliefs|258k resets show this is not a negligible edge case|Small support-floor/fallback sensitivity test with the same rule everywhere; changes policy and data distribution|
|4|Search-query supervision plus difficult-state replay|Current rollout roots miss many beliefs used to choose deviations|Reserve a target budget for actual query PBSs; refresh labels instead of copying predictions|
|5|Terminal-tail teachers and adaptive depth|Reduces bootstrap chains where exact-payoff trees are small|Start with six remaining raises; measure teacher cost and error, then deployment separately|
|6|PBS policy warm starts|Avoids repeatedly solving from uniform; may lower both training and evaluation cost|Warm-start a fixed PBS panel; retain coherent regret and averaging conventions|
|7|Linear-CFR / CFR-AVG candidate|Potentially less volatile search/query distributions|Matched update accounting and handoff tests first; not a drop-in solver replacement|
|8|New network representation or constrained value geometry|May matter greatly at larger hand spaces|Compare only after fixing target/coverage issues; raw rank marginals alone lose information|

### A concrete next recipe, without a large fork grid

**First, exploit the saved data.** Make a small fit-only comparison using the
existing replay: an extended fit, and a bounded-output extended fit. Retain
the current checkpoint as the already-measured reference; do not pay for new
baseline collection. Use the cheap historical attacker in both seats, then
spend D1 compute on a genuinely promising candidate.

**Second, run one improved collection loop if the evidence supports it.** Keep
512 full updates and the sampled depth-two deployment initially, so changes
are interpretable. Use the selected critic/fitting setup, a documented consistent
support convention, and a fixed target-budget mixture of ordinary trajectories,
search-query roots and small terminal-tail teachers. Keep rare but strategically
relevant compatible hands in the loss. A reasonable starting allocation is
50% ordinary trajectory roots,25% selected query roots and25% tail/hard-state
roots; these percentages are a proposed starting point, not tuned results.

Keep a separate fixed validation panel, monitor value bounds and counterfactual
errors, and compare whole policies at equal cumulative wall time. If better
fitting changes targets but not gameplay, move compute toward teacher quality
and coverage rather than indefinitely increasing SGD steps.

**Third, change search depth or solver conventions separately.** Compare cost
and policy quality, preserving the appropriate block/belief contract. A frozen
critic with more test-time search is a diagnostic, not a guarantee of monotonic
improvement: it can expose different approximation errors.

## 7. Implications beyond30 claims

The scalable part is the continuous PBS critic plus bounded local tables, not
materializing a continuation table for every public history. The main scaling
hazards are action branching, larger hand vectors, repeated leaf inference,
and expensive opponent queries against a search-based policy.

Our current feature vector has2,341 entries and the model has1,760,326 parameters.
It already includes both full factors, their square roots/logs and conditional
truth probabilities for every hand/claim pair. The immediate problem is not
that the network sees only an uninformative raw history. For larger games,
shared per-hand processing and structured claim features may reduce the cost
of the hand-by-claim feature expansion; retain enough information to distinguish
joint hand patterns.

A more ambitious critic could learn a scalar equilibrium-value potential and
derive consistent hand-value directions, rather than predicting70 loosely
constrained numbers. This would require accounting for the correlated-deal
normalization and the appropriate concavity/convexity properties. Zero-sum
centering alone does not supply those properties. It is an interesting separate
research direction, not a justified quick replacement today.

I would not begin with blanket full-depth4 trees, larger dense networks, arbitrary
nearby-raise restrictions, or generic root gadgets around the present imperfect
critic. None addresses the clearest measured weaknesses cheaply. A root gadget
also needs valid reference values; it cannot turn inaccurate neural leaf
predictions into certified safe improvements by itself.

## 8. Evidence, limits and reproduction

The audit script read existing targets and checkpoints on **one CPU thread**,
without starting GPU search or changing training/evaluation code. Its final
pass took2.23 seconds of script runtime. It examined rounds1,13,24,42 and61,
using a deterministic sample of up to4,096 rows plus the opening row per round.
The complete replay metadata and logged training times were also inspected.

- [Raw audit evidence and source hashes](../../data/pbs30_recipe_audit_20261104.json).
- [Derived timing, attack interval and tree counts](../../data/pbs30_recipe_audit_derived_20261104.json).
- [Read-only audit script](../../../scripts/audit_pbs30_recipe.py).
- [Figure and derived-statistics script](../../../scripts/report_pbs30_recipe_audit.py).

All six audited core source hashes match the local files. Existing tests cover
correlated deals, exact terminal backups, sampled-policy accounting, the
hidden own-reach mixture, independent D1 arithmetic, optimizer restoration and
batched live scoring. These are useful correctness checks; they do not certify
neural value accuracy, theoretical ReBeL equivalence, or a new low-gap policy.

The numerical findings here are observations. Their causal role in policy
quality and the gains from the proposed recipe remain hypotheses until the
corresponding candidate policies are evaluated. No current policy or reference
score was silently replaced during this review.
