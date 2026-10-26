# Beyond the 69-claim plateau: a research roadmap for 69 and 117 claims

**26 October 2026. Research synthesis and proposals only.** This review reads the
historical progress report, experiment results, relevant implementations and
primary papers. No new games, benchmarks or training were launched; the active
fully trainable hybrid experiment was left alone. Combinatorial sizes below
are calculations, not performance measurements. New ideas are labelled as
proposals, and historical scores retain their original evaluation context.

## 1. My assessment

We have made real progress. The most convincing advances came from changing
what the solver can represent or optimize: larger, better sampled neural
updates; exact early tables; additional opponent continuations; and learning
P2's second decision. Many late changes to fitting effort, learning rate or
rollout multiplicity gave much smaller returns.

My main concern is now a mismatch between three objects:

1. **The policy class we optimize.** M and R can change early play extensively,
   but must inherit B's later decisions.
2. **The adversary represented in that optimization.** It can select among an
   expanding set of continuations, separately at different infosets.
3. **The adversary used to judge progress.** Direct D1 can miss important early
   choices, especially when attacking P2.

This makes it plausible that some gains are defensive adaptations to a weak
suffix, and some apparent plateaus are limits of the attacker or representation.
Neither explanation establishes that the policies are close to equilibrium.

**My preferred direction is to improve the complete policy, strengthen the
attacker used to assess it, and progressively replace exhaustive leaf tables
with learned, search-corrected continuation evaluation.** Keep exact tabular
work where it buys the most reliability. Continuous nested solving remains a
serious candidate: we have not given a mature version a convincing test.

### Ranked avenues

The order balances plausible impact with the evidence and assets we already
have. “High ceiling” means an important hypothesis, not an expected win-rate gain.

| Rank | Avenue | Potential at 69 | Importance at 117 | Main uncertainty |
|---|---|---|---|---|
| 1 | Jointly train early tables and later policy; improve regret representation where necessary | High; directly addresses the fixed-B restriction | Essential, with a smaller tabular footprint | Can suffix learning improve quickly enough to support different early play? |
| 2 | Optimized-early evaluation plus an improving full-game attacker | Very high scientific value; also supplies better training opponents | Essential | Attacker optimization/approximation error remains |
| 3 | Improve our suffix options, then re-solve early play; eventually give both sides continuation choices | High; a direct alternative to continually strengthening only the opponent menu | High if values are sampled/learned | Better suffixes must work at the ranges that early solving induces |
| 4 | Continuous nested solving trained through public-belief value learning | Highest longer-term ceiling | Very high | Correct range/value handoff and useful learned values |
| 5 | Structured continuation models, exact rule features and selective Monte Carlo correction | High enabling value | Essential for avoiding huge tables | Solver-selected errors, rather than average RMSE |
| 6 | Adaptive exact tables/residuals plus neural generalization | Medium–high | High | Correct regret history and averaging across representation changes |
| 7 | A fresh V meta series with partial Brown adjustment | Interesting but currently weaker evidence | Optional | Does it repair approximation bias or merely hide real weaknesses? |
| 8 | More of the same M/R rounds, wider D1 search, or additional hardware alone | Useful controls and accelerators | Limited as the main strategy | Scaling the existing limitation rather than removing it |

The highest-ceiling architecture is item 4. The most grounded next evidence
comes from items 1–3. Item 5 is the bridge between them.

## 2. What our results actually establish

### 2.1 B was a substantial advance, followed by a reproducible-looking band

B is the selected D8M O4 policy at update 42,752, inheriting earlier training.
It is not a fresh run of a universally validated final recipe. Increasing
update size from 200k through 1M, 2M, 4M and 8M sampled claim edges was the
strongest late lever. The discovered D1 score fell from roughly 0.13 to the
0.085 region. The selected B snapshot was near 0.084, with later runs generally
around 0.085–0.088.

More fit steps, wider full/16/16 expansion, and additional sampled suffixes did
not clearly break that band at matched work. Larger late regret minibatches
helped slightly; lowering the late learning rate did not. This reduces my
enthusiasm for another broad sweep of the same knobs without a new diagnosis.
It does not prove that variance or network approximation is irrelevant.

See the [recipe retrospective](../../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md)
and [main-line figure](../../figures/cfr69_plateau_main_line.png).

### 2.2 M demonstrated useful early-policy improvement, then flattened

The original final evaluations put M02 at **46.927%** P1 wins against its own
fresh D1, M03 at **48.319%**, and M08–M10 around **48.82–48.87%**. Those are
different own responders. The matched V comparison separately found B at
45.830%, M03 at 48.223%, and M10 at 49.173% on its evaluation stream. Do not
splice these evaluations into one paired trajectory.

The late M results do not establish that M10 is strictly better than M08/M09.
Some later progress came from longer CFR solves, not just adding another
responder. M10 also lost about 0.71 percentage points against fixed J relative
to B in its original comparison, while gaining about 0.22 points against B.

Our conclusion should be: **early tables learned robustness to useful attacks;
their late plateau and fixed-opponent tradeoffs remain to be explained.**
See [M results](2026-10-23_06-16-00_69_claim_nested_m09_continuation.md).

### 2.3 Q showed why direct D1 is insufficient; R showed that another decision matters

Q01 won **48.278%** against direct own D1 but only **41.788%** against optimized
early play followed by its frozen own D1 continuation. Q08 reached **45.211%**
on the latter measure. This is strong evidence that an apparently reassuring
direct-D1 score can conceal a large weakness.

R optimized P2's first two decisions. Its own optimized-early score rose from
**39.631% at R01** to approximately **48% at R05/R06**. More convincingly, on
the same frozen Q08 attack, R06 scored **48.752%**, versus Q08's **44.793%**.
Replacing R06's second decision with B reduced that score to **45.036%**.
That is concrete evidence that learning an additional decision helped.

Sources: [Q trajectory](2026-10-23_11-56-00_69_claim_p2_three_claim_meta_loop.md),
[R trajectory](2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md),
[matched comparisons and ablations](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md).

### 2.4 Later play has headroom, but isolated local work has not delivered a large gain

Under their respective fresh D1 responders, the measured probability of
reaching P1's third decision fell from **24.63% for B** to **15.63% for M03+B**
and **9.35% for M08+B**. These opponents differ, so this is descriptive evidence,
not a causal attribution to P1 alone.

The 872-root third-decision overlay did not show a meaningful fresh-D1 gain.
It still kept B after that decision, used noisy values and finite menus, and
covered only part of the reached tree. Its 800-root work spent about 85% of
time in continuation rollouts, versus 2.9% in CFR+. This was not a strong test
of repeated resolving throughout the game.

The later neural hybrid did improve the suffix against its own current
training P2: published O4 gained **0.0673 whole-game percentage points**, or
**0.791 points conditional on reaching P1's third decision**. That is genuine
local learning, but no corresponding substantial fresh-D1 improvement was
established. Longer O4 fitting and alternative average sampling did not reveal
a hidden large robustness gain in the frozen averaging screen.

Sources: [third-decision results and reach](2026-10-22_21-36-00_69_claim_third_decision_global_meta_expansion.md),
[hybrid cross-play](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md),
[averaging screen](2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md).

### 2.5 Important negative results have narrower scope than their names suggest

- The failed guarded-LP policies do not disprove safe resolving. Some old
  training/evaluation columns had an overlay-query bug; corrected later scores
  still exposed weakness, but finite menus and noisy leaves were not exact
  safety certificates. See the [corrected rescore](2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md).
- Fast, exact CALL-horizon payoffs are exact for that truncated game. They are
  not exact values of the real continuation.
- The bounded recursive pilot used weak hand-crafted opponent options and a
  uniform backup, and did not produce a validated whole-game improved policy.
- Failing to learn B/J values with the old Q network does not establish that
  continuation learning is intrinsically hard: Q had a different training
  target and role.
- None of these experiments establishes that B is approximately optimal in
  the full 69-claim game.

## 3. Earlier raises: plausible mechanisms and a decisive test

There are at least four explanations worth separating:

1. **Real strategic improvement:** higher openings may actually be part of a
   stronger equilibrium-style policy for these rules.
2. **Avoiding B's weak continuation:** a long line is unattractive because we
   have committed to playing it badly later.
3. **Attacker-family bias:** the policies learn which early lines D1 handles
   poorly, or become robust to its particular continuation assumptions.
4. **Value/optimization bias:** correlated leaf errors or incomplete solving
   favor particular claims.

V gives a useful intervention. In its matched screen, high-card opening mass
rose from **1.948% at lambda 0** to **8.343% at 0.5** and **46.285% at 1**.
Fresh-D1 P1 wins fell from **48.825%** to **48.134%** and **47.364%**. Thus we
can move behaviour by changing the continuation objective; we have not shown
that the resulting behaviour is more robust. See [V results](2026-10-26_04-39-34_69_claim_v_brown_fixed_menu_screen.md).

### The most informative next causal comparison

Use the same early-solver budget and attacker construction for:

| Early policy | Actual later policy | What the comparison answers |
|---|---|---|
| Saved M prefix | B | Reference |
| Same M prefix | Improved suffix S | Is S better on M's existing ranges? |
| Early prefix re-solved using S's values | Same frozen S | Does knowing about S change early choices beneficially? |
| Jointly trained prefix and suffix | Their own matched continuation | Can both parts adapt beyond that alternating step? |

For the re-solve, include alternatives that the existing M policy rarely uses.
Otherwise the test cannot discover a good low opening that leads to a poorly
covered suffix. A suffix trained only on M-reached situations may fail exactly
where we hope to recover longer play.

Report three different things:

- Whole-game scores against common frozen attacks **and** newly adapted attacks.
- Opening claim-family probabilities and jump sizes, weighted by the true hand law.
- End-of-game decision distributions against the same opponents, plus conditional
  values of the lower-opening alternatives under B versus S.

Do not reward long games or low bids directly. If lower bids become useful,
the improved continuation should make them earn their place in the strategy.
Good human-facing behaviour and low exploitability can be separate objectives;
we should not infer one from the other.

## 4. Avenue 1: learn the complete policy, with exact early decisions

The [fully trainable hybrid](2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md)
is the right first test of this idea. Both seats' early tables and neural
suffixes change on sampled complete-game traversals. It removes the fixed-B
continuation restriction without requiring a new continuation column each time
the suffix changes.

### What I would watch beyond its headline score

**Representation bottleneck.** Exact early regrets may improve much faster
than approximate later regrets. If that happens, early tables can still learn
to escape a weak suffix even though the suffix is technically trainable. Look
at held-out regret-induced decisions at reached and counterfactually relevant
suffix infosets, and compare locally tabulated updates with their neural
projection. A small MSE on self-generated targets is not enough.

**Exploration versus learning coverage.** Full/8/8 already gives broad
traverser-action coverage. It does not guarantee adequate training of a rare
sequence of both players' actions. Before adding epsilon everywhere, measure
which alternative early lines lack useful suffix updates. A future sampling
scheme could oversample selected public prefixes with explicit importance
weights while leaving the strategic opponent policy unchanged. Uncorrected
opponent exploration changes the game being trained.

**Initialization.** M10/R06 priors are a good practical start, but may put the
learning dynamics in the same region. If the hybrid plateaus, a matched fresh
table or B-seeded control is more informative than immediately adding another
order of magnitude of training. It should share compute, suffix architecture,
evaluation and averaging conventions with the main arm.

**Averaging.** Keep exact reach-weighted early averages. Continue auditing the
neural average against what was actually generated; an online/current-policy
win against the training opponent is not grounds to discard the historical
average. The completed O4 screen already argues against fitting duration alone
being the missing large gain.

**Cumulative-target drift.** A network that repeatedly fits its previous
prediction plus a new sampled regret update can inherit its own earlier errors.
More accurate fitting of that target need not remove the error. Exact cumulative
regret records at a selected set of suffix infosets could anchor the network,
while a structured action-conditioned model generalizes elsewhere. This is a
more substantive intervention than fitting the same self-referential targets
for four times as many optimizer steps. We have not established that drift is
the dominant failure; the anchor comparison would test that hypothesis.

**Promotion criterion:** improvement against newly optimized early attacks and
at least one independently improved suffix attacker, with separately reported
both-seat results. Direct D1 is useful for frequent feedback, not final selection.

## 5. Avenue 2: make the attacker a progressively better optimization process

### 5.1 Promote optimized early play to the main expensive diagnostic

For a fixed defender, solving the attacker's early decisions is a one-player
problem. Average over the defender's hidden hand before maximizing each
attacker infoset. Existing fixed-defender early calculations need not run a
two-player CFR equilibrium solve when backward maximization is sufficient.

The M09 audit is a useful calibration: optimizing P2's first reply and then
following frozen D1(M09) reduced P1 wins by **0.253 percentage points**, with a
paired 95% interval of **[0.181, 0.326]**. The optimization took about 20 seconds
after the column existed; the large paired replay took 187 seconds. On Q01 the
same broad idea exposed a much larger weakness. [M09 audit](2026-10-24_02-52-30_69_claim_m09_optimized_early_r9_attack.md).

**The one-time cost is conditional.** A column can be reused across many early
re-solves while its two frozen continuation policies and state definition stay
the same. It cannot be reused unchanged when the defender's suffix changes.
Nor is frozen D1(old target) the fresh D1(new target): its range calculations
were built against a particular complete policy. This distinction becomes
important for the new hybrid.

Practical schedule: use direct D1 frequently; build optimized-early attacks for
selected frozen finalists; reuse them for common-opponent comparisons; generate
fresh attacks before promoting a new best policy.

### 5.2 An attacker that improves beyond its initial horizon

My preferred new attacker is policy improvement against a **frozen complete
defender**, starting from the best existing playable attack:

1. At sampled attacker infosets, estimate action values by taking an action
   and then following the frozen current attacker. The defender stays fixed.
2. Evaluate CALL exactly. For raises, use batched continuation rollouts, or a
   fitted value model with independently checked corrections.
3. Compare actions after averaging over compatible defender hands. Retain the
   old action as a candidate. Expand beyond D1's top choices using a coverage
   sample, so D1's ranking does not permanently hide the useful moves.
4. Freeze an improved attack; evaluate it on fresh deals; repeat with more
   budget and the old attacker retained as a fallback/control.

With exact action values and improvement at every relevant information state,
this is the ordinary policy-improvement principle for the fixed-opponent
decision problem. Sampling, partial coverage and network fitting remove the
automatic monotonic guarantee; independent replay tells us what was achieved.
This is an opportunity for a neural critic: exploiting one fixed opponent is
an easier target than learning equilibrium values for arbitrary opponents.

For attacker hand y and public history h, its belief over defender hand x is
proportional to `chance(x,y) * defender_reach(x,h)`. The attacker's own previous
action probabilities cancel when conditioning on its known hand/history.
There is no need to repeatedly reconstruct that belief from a sampled hidden
hand or to pretend both hands are observed by the attacker.

This proposal gives extra compute a meaningful job: improve the attacker's
continuation, not merely repeat more games with the same shallow choices.
The top-20 CALL-horizon test selected exactly the same first replies as top ten
against M08 on the tested panel; that suggests improving continuation evaluation
may matter more than another width increase. [Top-20 result](2026-10-23_04-54-00_69_claim_m08_top20_call_attacker.md).

### 5.3 Keep evaluation comparable

Maintain a fixed regression panel, but never confuse beating that panel with
low exploitability. Use equal attacker-training budgets for headline comparisons,
retain realized attack policies, and plot attack strength against compute for
finalists. Separate attacker construction/selection deals from final scoring.
The best observed attack is a discovered weakness, not an upper bound on all
possible exploitation; selecting among many attacks also creates statistical
selection effects.

Report P1 and P2 separately. If `q1` and `q2` are their respective win rates
against the chosen opposing attacks, the historical probability-unit combined
score is `1 - q1 - q2`. Under signed +/-1 payoffs, the corresponding two-player
NashConv quantity is twice that. With approximate attackers these are discovered
lower bounds in expectation, not exact exploitability; ensure the attacker set
includes the opposing profile strategy so a trivial baseline is available.
The game's seat value need not be 50%, so a one-seat win rate is not on its own
an exploitability gap from equilibrium.

## 6. Avenue 3: give our early solver genuinely better suffix choices

The published depth-limited-solving paper explicitly suggests **giving P1
multiple continuation strategies** as another response to an imperfect blueprint,
alongside weakening P2's generated continuations. Its menu decisions must respect
information sets. This is directly relevant to our one-sided continuation
expansion. [Brown, Sandholm and Amos, Section 4](https://papers.nips.cc/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf).

### A useful first form: alternate complete, frozen policy versions

Train a better suffix S, freeze it, estimate its continuation values against
the menu, and re-solve the early tables. Then freeze the new early policy and
improve S on the new ranges. Evaluate after both phases. Unlike the old sparse
third-decision overlay, S should cover later play generally, through a network
or a complete bounded resolver, rather than only a small list of public roots.

The present hybrid may supply S cheaply. Even if its complete policy does not
win immediately, its suffix could be useful when paired with a reoptimized
prefix. This requires testing; a suffix snapshot is not interchangeable with
its training ranges.

### A more ambitious form: menus on both sides

Keep B as one own-suffix option and add two or three distinct, validated suffixes.
At a cut, solve a small continuation-choice game whose payoff entries are
`V(h,x,y, own_option, opponent_option)`.

- Our option can depend on our hand and public history, not the other hand.
- The opponent's virtual option can depend on its hand, not ours.
- Neither player observes the other's hidden option selection unless the
  actual game provides such information.
- The deployed policy must remember its sampled own option and execute it.
  A new independent sample at every later action is a different strategy.

For a fixed opponent menu and exact values, enlarging our realizable strategy
class cannot lower the optimal restricted-game value: retaining B leaves the
old solution feasible. This does not guarantee improved real exploitability
when values are noisy or a new attacker is introduced.

Costs grow with both menu dimensions. Start with very few own options and
sampled values; an indiscriminate Cartesian product of all historical policies
would recreate the storage problem. A weak old policy can still be a useful
option on some ranges, but popularity or stylistic difference alone is not a
reason to add it.

### Avoid paying the whole value cost again when possible

For a frozen new suffix, estimate the **difference** from the cached B value
using paired rollouts. Common random draws may reduce variance; they do not
guarantee it when policies diverge. If the change activates only after a known
event, evaluate the common prefix once and allocate conditional suffix samples
after that event. Keep the event probability and importance weights exact or
correctly sampled. Old-table uncertainty remains part of the final estimate.

This is a concrete way to exploit the small probability of later decisions
without simply ignoring them. It can make “improve suffix, then re-solve early”
more affordable than independently rebuilding every full column from zero.

## 7. Avenue 4: continuous nested solving with learned public-belief values

There are two different value-learning problems, and choosing between them
clarifies much of our earlier discussion:

| Value service | Inputs/meaning | What can change during the local solve? |
|---|---|---|
| Frozen-policy continuation evaluator | Both hands, history, exact frozen policy IDs; expected payoff from those policies | Earlier action probabilities/ranges; fixed per-deal continuation payoffs remain reusable |
| Belief-conditioned solved continuation | Public state, both players' reach/belief information; values for possible private hands under improved continuation | Leaf values change as the local strategies change the beliefs at the leaves |

Our B/J networks and M/R tables belong to the first row. Training them to
predict B accurately does not teach them how a rational suffix should adapt
when we change the ranges.

ReBeL supplies a relevant research template: solve depth-limited games, train
hand-indexed value predictions on the resulting public-belief states, and
generate further training states through search. Its leaf queries depend on
the beliefs induced during the solve, rather than being one fixed scalar
evaluation per history. Its reported convergence results rely on idealized
conditions; a practical neural implementation is approximate. Its experiments
include Liar's Dice, making it a particularly useful source for this project.
[ReBeL paper, Sections 4–5](https://papers.nips.cc/paper/2020/file/c61f571dbd2fb949d3fe5ae1608dd48b-Paper.pdf).

### Why our game has a promising compact public state

Here all private cards are dealt at the start, claims strictly increase, and
there are no later public cards or changing pot sizes. The physical future
rules depend on the last claim and actor. Earlier claims matter because they
convey information and because existing policies may condition on them.

For a fixed policy profile, write its two hand-indexed action-reach vectors as
`r1(x,h)` and `r2(y,h)`, and the exact initial joint hand law as `C(x,y)`. Then

`P(x,y | h) = C(x,y) r1(x,h) r2(y,h) / Z(h)`.

This factorization retains card-removal dependence. Multiplying two independently
normalized hand marginals would generally be wrong. The two reach vectors plus
the fixed chance matrix provide a compact way to reconstruct the joint state.

For a *new* solver designed around this state, the last claim, actor, reach
vectors and any required continuation constraints are a promising interface.
At 117 claims the vectors have only 784 entries each. For the existing B/D1
policies, dropping the actual history is not valid: they may behave differently
at histories with the same last claim and similar beliefs. A history cache and
a belief-conditioned model solve different problems.

### A bounded research path, avoiding recursive explosion

1. Freeze a reference policy and value-model version for one training generation.
2. Batch many public roots. Solve a shallow game over all private hands using
   GPU CFR+; calls are exact and leaves use the frozen service.
3. Save root hand-value vectors and average policies as targets; sample new
   roots from search, including counterfactual/exploratory cases.
4. Train the next value model, then repeat. Keep a separate exact-terminal or
   high-rollout panel to measure error propagation and solver exploitation.
5. At runtime, solve at each actual decision, updating the reach state after
   the played action. Evaluation queries must reproduce that same policy.

The learned service ends the computational recursion. A leaf query must not
launch an unrestricted new solve that recursively launches more leaf queries.
An alternative early prototype uses a frozen finite generation of bounded
resolvers, but depth/generation and rollout budgets must be explicit.

The immediate measurable question is whether repeated shallow solves improve
complete-policy attack scores at an acceptable query cost. We need not first
build a perfect general equilibrium value model. But a B-rollout target and a
solved public-belief target should never silently be mixed under one name.

### What “safe” should mean here

In the ideal resolving construction, the opponent receives an opt-out value
at each root infoset tied to its counterfactual best-response value against the
reference. Solving the correctly weighted augmented game preserves the relevant
boundary constraints; nested updates must carry those constraints forward.
Approximate alternative payoffs change the guarantee. [Brown and Sandholm,
safe and nested solving](https://noambrown.com/papers/17-NIPS-Safe.pdf).

For our implementation, explicitly distinguish:

- The full posterior above, useful for a range-weighted objective.
- P2-root counterfactual weights when improving P1:
  `C(x,y) * r1(x,h)`, excluding P2's own historical action reach.
- A root's promised opponent values and the actual complete policy used to
  calculate them. They cannot be inherited from B after changing the reference
  suffix without checking the meaning.

If P1 takes action a, update `r1(x)` using the action probability for **every
possible P1 hand x**, not just the dealt hand. Repeated resolves need the actual
previous solved policy in that update. Solving a separate policy using each
sampled actual deal as though both hands were known is invalid.

The root gadget is a boundary-protection mechanism, not an objective that
necessarily maximizes the quality of the entered branch. Our CALL-horizon
benchmark found tiny local duality gap together with almost zero virtual entry
and worse entered value than the guarded LP. That is an objective/tie-breaking
issue, not proof CFR needs infinitely more iterations. A useful future version
would preserve the guard as its primary condition and improve entered value
within that feasible set, with independently checked tolerances. Merely lowering
opt-out values may destroy reference feasibility and the safety argument.
[Local benchmark](2026-10-23_69_claim_call_horizon_cfr_speed_correctness.md).

For finite menus, approximate networks and rollouts, call the result
**empirically guarded** unless we actually have the required bounds. A held-out
attack score is essential, but it is not a mathematical certificate.

## 8. Avenue 5: make value approximation useful to a solver

The old 1M-leaf B/J model had RMSE about **0.292/0.248**. Adding the exact truth
of the latest claim reduced that to **0.200/0.158**, whereas independent-label
noise was much smaller on that test. The raw Q reuse was worse because its
targets were not frozen B/J returns. These results point to a meaningful
representation/target problem, not evidence that we merely needed more label
replicates. [Value-model handoff](2026-10-22_01-14-58_69_claim_continuation_value_model_handoff.md).

### Features and targets I would prioritize

- Exact immediate CALL payoff and, when cheaply available, the acting frozen
  policy's CALL probability. Predict the remaining raise contribution.
- Claim family, required rank multiplicities, hand contributions/shortfalls,
  legal-action order and distance, and the truth of relevant claims for a
  privileged per-deal evaluator.
- Separate own/opponent action evidence in history, rather than expecting a
  flat history vector to discover all strategic relationships unaided.
- Frozen policy identity/version. For changing suffixes, a stable model cannot
  infer which continuation it is valuing from history alone.
- For public-belief models, explicit reach vectors/card removal and hand-indexed
  outputs. These are a different target from a both-hands B/J model.

Rule-derived features in an internal payoff model may use both hands. The
played policy or attacker must integrate over hidden hands before selecting an
action. Rank order is strategically meaningful, so arbitrary rank permutation
is not an exact data augmentation; suit symmetry is valid for these claim kinds.

### Three accuracy/cost levels worth comparing

1. Direct network prediction with exact terminal handling.
2. One exact frozen-policy action backup, using the network only below it:
   `V = p(call)u(call) + sum_raise p(a)V_next(a)`.
3. Network baselines plus sampled residual corrections on the actions/branches
   that matter to the solve.

The second is exact only if its bottom values are exact. It can smooth some
errors but cannot guarantee lower error than a direct model. The third needs a
proper control-variate construction: for sampled branch A with law p, a fixed
baseline b and an unbiased rollout Y(A),

`sum_a p(a)b(a) + [Y(A) - b(A)]`

is unbiased for the branch expectation. Different sampling law q needs the
appropriate `p(A)/q(A)` correction. Simply averaging a network estimate with
a rollout introduces bias unless the network is exact. Adaptive allocation
also needs care with selection and stopping bias.

### Test decisions, not only labels

Use the existing [frozen v2 benchmark](2026-10-22_02-32-52_69_claim_frozen_continuation_benchmark.md):
663,360 leaves, independent 128-rollout streams, complete hidden-hand groups,
and separate reached versus uniform strata. It is a strong starting diagnostic,
but currently covers B/J continuations on an M03-oriented distribution, not
modern hybrid/resolver suffixes or the new game.

Promotion should depend on held-out value lost by the **legal infoset policy
selected by the solver**, its optimism on selected actions, and guard failures.
A near-tie misranking is often harmless; a confident large mistake is not.
Use fresh whole-game replay after selection. Ensemble disagreement is useful
for prioritizing rollouts, but is not a certified error bar.

## 9. Avenue 6: adaptive exact memory rather than all-or-nothing tables

There is a middle ground between a dense table for every history and trusting
a network everywhere: a complete neural policy with exact table overrides or
regret residuals for important public contexts.

The key is what “important” means. Use a combination of observed reach,
attacker-reachable mass, current action-value uncertainty and possible payoff
improvement per unit compute. Include a coverage component so an attacker
cannot permanently avoid every trained context. A reach-only cache can reinforce
the early-ending bias we are trying to diagnose.

An exact override must store all relevant own-hand rows at its public context.
On insertion, initialize from the current policy/estimated cumulative regret
and give its average a documented starting weight. On eviction, preserve its
contribution through distillation or retained statistics. Reinitializing rows
each time or naively averaging table and network probabilities can change the
CFR algorithm and its historical average.

This differs from caching online solve results. A solve cache needs the
reference/version, range/constraint state and solver definition as well as
history. Two visits to the same history under different references need not
share a solution. Approximate belief matching is a learned generalization
heuristic, not an exact transposition identity.

Committed continuation options add private memory: the option identity, or the
appropriate posterior over it, is part of the policy state. A range interface
over card hands alone must not silently forget that commitment.

The existing action-conditioned network module is an implementation asset,
not proof of superiority. A small diagnostic that finds where neural regret
projection changes action choices would justify structured heads or residual
tables much better than another blind width increase.

## 10. Where I would place V, exact tails and hardware

**V remains worth a focused later experiment.** A fresh lambda-0.5 series with
its own responder generation tests dynamics that the fixed historical menu
screen did not. Its first B/J/CALL-only round has no generated responder to
weaken, so lambda cannot affect that round. Compare matched lambda-zero work,
keep CALL exact, and score real unadjusted play. I rank it below improving our
actual suffix because the completed screen shifted style while losing D1
robustness.

**Exact tails are useful components and validation anchors.** Their low reach
made them a weak standalone 69-claim intervention. They could still improve
value targets and end a nested search exactly when few claims remain. Choose
the cutoff by measured work/uncertainty, not a universal claim ID inherited
from the 69-claim experiment.

**Hardware helps only after the algorithmic scope is chosen.** Frozen-column
rollouts and independent root solves partition well across GPUs. A monolithic
training update, a memory-bound lookup or a serial Python traversal does not
automatically speed up with another GPU. Past large wins came from avoiding
unnecessary computation, allocation and inference, not just increasing worker
counts. For the larger game, full-table growth is large enough that buying
another 5090 cannot be the main answer.

**A cheap additional control is a mixture of complete saved policies.** B, M
and recent hybrids have different weaknesses. A small empirical game against
a fixed attack panel can select mixture weights, followed by a new attack on
the mixture. The repository's older posterior-aware mixture work is relevant:
sample a complete policy once per game, or compute its correct realization-
weighted behavioural equivalent. An unweighted average of action probabilities
at every history is generally a different policy. Such a mixture may hedge
existing weaknesses cheaply, but cannot by itself demonstrate that we learned
better continuation play, and its panel value is not exact exploitability.

## 11. The proposed new game: 117 claims

Assumption: **megastraight is one claim meaning at least one card of each of
the eight ranks among the ten dealt cards**, with suits irrelevant. There are
no additional conventional five-card straights, flushes or suit-specific
straights. If a different straight family is intended, the count changes.

Following the repository's named-rank claim definitions:

| Family, in order | Count | Zero-based claim IDs |
|---|---:|---|
| Rank high | 8 | 0–7 |
| Pair | 8 | 8–15 |
| Two pair | choose(8,2) = 28 | 16–43 |
| Trips | 8 | 44–51 |
| Megastraight | 1 | 52 |
| Full house: named trip rank and different pair rank | 8 × 7 = 56 | 53–108 |
| Quads | 8 | 109–116 |
| **Total claims** | **117** | |

There are 118 action columns including CALL, although CALL is illegal at the
opening. The current six-rank formula is `4R + choose(R,2) + R(R-1) = 69`;
the proposed eight-rank version adds one straight: `32 + 28 + 56 + 1 = 117`.
See the current claim enumeration in [env.py](../../../liars_poker/env.py).

### The straight changes strategic structure

A ten-card megastraight has eight distinct ranks. Its multiplicity pattern
must therefore be either `3,1,1,1,1,1,1,1` or `2,2,1,1,1,1,1,1`.
It **cannot coexist with a full house or quads**: eight distinct ranks plus
the extra cards needed for either would require at least eleven cards.

Also, a player holding fewer than three distinct ranks can rule out the
megastraight: five opposing cards cannot supply more than five missing ranks.
These are exact rule features. Bidding a straight does not prove its truth,
but any inference about its truth changes the plausibility of the entire
higher claim block. The value model should represent that relationship.

Under an unconditional uniform ten-card deal from 32 cards, its probability is

`[8 * choose(4,3) * 4^7 + choose(8,2) * choose(4,2)^2 * 4^6] / choose(32,10)`

`= 4,653,056 / 64,512,240 = 7.2127%.`

This is not a reached-history belief or a claim that it will be bid 7.2% of
games. Its relative frequency may help form a prior, but claim order is the
rule you specify, not an ordering we should replace with estimated rarity.

### Exact size comparison

With suit symmetry, each hand is a rank-count vector with entries at most four.
For five cards and eight ranks there are
`choose(12,5) - 8 = 784` hands: subtract the eight impossible five-of-one-rank
multisets. Card-removal compatibility further restricts hand pairs.

| Quantity | Current 69 claims | Proposed 117 claims |
|---|---:|---:|
| Deck / cards per player | 24 / 4 | 32 / 5 |
| Rank-count hand types | 126 | 784 |
| Compatible ordered hand-type pairs | 14,160 | 534,408 |
| Two-claim public histories | 2,346 | 6,786 |
| Three-claim public histories | 52,394 | 260,130 |
| Four-claim public histories | 864,501 | 7,413,705 |
| Three-claim leaves × compatible pairs | 741,899,040 | 139,015,553,040 |
| Four-claim leaves × compatible pairs | 12,241,334,160 | 3,961,943,261,640 |
| Dense float16 three-claim column | 1.382 GiB | 258.937 GiB |
| Dense float16 four-claim column | 22.801 GiB | 7,379.694 GiB ≈ 7.21 TiB |

The pair counts are coefficients of
`(sum_{i,j >= 0, i+j <= 4} x^i y^j)^R`, at `x^h y^h`.
They count compatible types, **not equally probable deals**. Chance weights
remain proportional to `product_r choose(4,x_r) choose(4-x_r,y_r)` with the
appropriate deck-deal denominator. Enumerating physical card hands instead
would introduce 201,376 own hands and over 16 billion ordered physical deals.

The uncompressed continuation counts grow about **187× at three claims** and
**324× at four claims**, before rollout multiplicity or menu size. Actual R
storage was smaller because immediate deterministic calls were evaluated
exactly and only continuation entries were retained. The new game's compression
rate must be measured; its extra cards and different action frequencies need
not preserve the old rate. These ratios are not wall-clock predictions.

### Even the policy tables need a different allocation

The leaf table and the policy table have different sizes. For one packed
float32 action array, including CALL where legal:

- P1's opening at 117 claims: 784 × 117 entries, about **0.35 MiB**.
- P2's first decision: `784 * [117 + choose(117,2)]`, about **20.6 MiB**.
- P1's second decision: `784 * [choose(117,2) + choose(117,3)]`, about **0.780 GiB**.
- P2's second decision: `784 * [choose(117,3) + choose(117,4)]`, about **22.41 GiB**.

These are one-array sizes. Cumulative regrets, pending updates, strategy sums,
priors and temporary arrays multiply the training footprint. A dense P2 second
decision is therefore not a straightforward extension of today's four-table
hybrid on a 32 GiB GPU.

**My proposed starting representation:** exact opening and first-reply tables;
consider a packed exact P1 second decision if the full memory budget permits;
use neural P2 second/later decisions with selective exact public-context
overrides. Do not force symmetric table depths when the combinatorics are so
asymmetric. Couple this with full-game sampled training, then add nested search
where it demonstrates value.

### Useful computational structure survives

- CALL remains exact and cheap. Combined rank-count vectors have only **13,140**
  possibilities for ten cards over eight ranks, so truth evaluation can be
  factored through combined counts. Continuation strategies cannot: how the
  cards are split between hands changes information and behaviour.
- The fixed chance matrix over 784 hands is modest. We can still batch exact
  hand-range operations at one public state without enumerating every history.
- A public-belief model can output one value per own hand for each seat—1,568
  numbers—rather than a payoff for every hand pair and every public history.
  Obtaining correct labels remains the hard part.
- A hand/multiplicity-aware action representation can generalize across claim
  families and ranks. Its straight features must express rank coverage, not
  just the one/two named-rank template used by current claims.
- The mathematical game remains finite, acyclic and two-player zero-sum.
  The same exact terminal logic, chance weighting and CFR/BR foundations apply.

Implementation will eventually need an explicit audit of hard-coded 69/126
dimensions, claim-kind dispatch, hand-index dtypes and compact masks. For
example, the R storage currently uses two uint64 words for 126 hand flags;
784 hands need thirteen. A wider public-history encoding alone does not fix
that. This report makes no such changes.

## 12. A practical sequence of work

### First: extract the answer from the current hybrid

Let the authorized run produce enough trained snapshots. Compare complete
policies and their prefix/suffix components. Track opening distributions,
conditional suffix gains and both-seat attack scores. Do not call a temporary
early collapse or recovery a final verdict. Select finalists on development
measurements and rescore them independently.

### Then: make the strongest affordable measurement reusable

For a few fixed finalists, use optimized early attacks with frozen full
continuations, plus a fixed cross-attack panel. Develop the improving attacker
against one frozen target before using it as a universal headline metric.
This separates “our policy stopped improving” from “our measuring stick stopped
finding its weaknesses.”

### Next: choose the bridge based on the observed failure

| Observation | Most informative next move |
|---|---|
| Suffix improves conditionally, early play remains stale | Re-solve the early policy using the frozen improved suffix |
| Early tables improve, suffix regret decisions fit poorly | Structured regret model / exact residual panel, not only more CFR updates |
| Direct D1 improves but optimized attacks do not | Improve attacker continuation and train against it |
| Continuation model has good random error but bad selected-action values | Solver-induced training examples and independent residual rollouts |
| Local solves improve their own games but whole-game policy regresses | Audit ranges, boundary constraints and deployed handoff consistency |
| Continuous solving is too expensive | Amortize policy/value computation; spend search on uncertainty and meaningful action gaps |

### Larger-game path

Start with the 117-claim rules and a scalable sampled hybrid blueprint, not a
complete 7.21-TiB-per-option value table. Establish a correct attacker and exact
CALL/chance tests on that actual game. Build a held-out decision-value dataset
for its reached and counterfactual situations. Use the 69-claim game as an
affordable comparison between table labels and learned services, but validate
the transferred representation on 117 rather than assuming the old floor or
hyperparameters transfer.

The strongest longer-term program is:

**joint policy learning → stronger attacks → better suffix/value targets →
bounded local search → amortized policies and values → joint policy learning.**

Each arrow should improve a measured part of the system. That gives us a route
past the fixed-B ceiling and toward scalable continuous solving, while retaining
the exact early computation that has already paid off.

## 13. What would change my ranking?

### Concrete first investigations after the active run

These are proposed experiments, not jobs queued by this document.

| Investigation | Concrete comparison | Reuse and cost | Advance only if… |
|---|---|---|---|
| Stronger scoring of finalists | B, M10/R06 and selected hybrid snapshots under direct D1, optimized early attacks and common frozen attacks | Existing columns help only for matching frozen suffixes; new hybrid continuations require new estimates | Improvements survive an independently constructed stronger attack |
| Test the fixed-B explanation | Saved M prefix+B; same prefix+S; reoptimized prefix+S | Existing suffix snapshots are cheap to play; the reoptimization needs S values | S improves continuation value and the reoptimized policy improves real attack scores |
| Decision-value model benchmark | Raw features; exact-rule/raise-residual model; one-step backed-up model | Reuse frozen v2 for evaluation, separate training labels; no full new column needed initially | Better legal infoset decisions at a measured lower query cost |
| Useful repeated resolving | Same reference/menu/budget: one resolve versus resolving at subsequent actual decisions too | Batch encountered public roots; cap each query; measure cold and warm costs separately | The repeated version beats the reference and one-resolve control against an adapted attacker |
| Scalable exact-memory allocation | Neural suffix alone versus exact anchors/overrides on a fixed budget of contexts | Reuse full-game traversal machinery; track memory and visits | Better attack scores per unit time without relying solely on frequent on-policy contexts |

For noisy comparisons, choose a practically meaningful minimum improvement and
compute budget in advance. A small positive point estimate with a confidence
interval crossing zero is a reason for targeted confirmation, not automatic
promotion. Conversely, a failed tiny coverage pilot should not be presented as
a rejection of an architecture it barely exercised.

### Evidence that would change the recommendation

- A sustained hybrid gain against optimized attacks would move joint training
  well ahead of separate suffix/meta machinery.
- A strong attack finding large new late weaknesses would raise the priority
  of suffix learning and continuous resolving, even if D1 reach looks small.
- A good value model preserving solver decisions on held-out roots would make
  repeated nested solving much more attractive immediately.
- If better suffixes leave optimal early bidding essentially unchanged, I would
  reduce confidence in the “B causes high openings” explanation.
- If expanded-menu V improves independent attack scores while retaining its
  behavioural shift, it earns a larger role. The completed screen does not yet
  provide that evidence.

The ambitious claim here is a research direction: **our best chance of another
large improvement is to let later play and its representation improve with early
play, while using attackers strong enough to expose whether that improvement is
real.** The current results support attempting this; they do not promise its
size or establish a near-equilibrium policy.
