# PBS search: next experiments and how computation should improve play

## Status and objective

**Planning document, 7 November 2026.** This records the agreed priorities after
the compact-value and caching screen. Writing this plan launches no experiments
and changes no training queues. Research training was last recorded paused at
round 59; this document is not a new live VM check.

The objective is a scalable policy-improvement loop in which additional GPU
time produces better decisions. The next work should identify what limits
search quality, improve that mechanism, and teach the improvement back into
the models. Extending the current training schedule alone does not answer
those questions.

Primary setting: six ranks, four suits, five cards each, 69 claims, with 246
rank-count hands per player. The immediate deployment reference is the frozen
74k hybrid policy used in the existing 5v5 research matches.

## Evidence motivating the priorities

- The [value/search speed screen](2026-11-07_01-30-00_5v5_pbs_value_search_speed.md)
  found roughly 8-10x higher local-solve throughput for the compact 616-input
  model at the best measured full batches. This is not a measured whole-training
  speedup. Aggregate held-out target RMSE improved, but early and middle buckets
  worsened modestly; stronger play has not yet been established.
- The same report records no established improvement from research round 36
  to round 56 against the frozen 74k opponent. Round 56 scored 50.167% as P1
  and 45.162% as P2. These are fixed-opponent scores, not exploitability.
- The [opening-depth comparison](2026-11-06_10-55-03_5v5_pbs_opening_depth_comparison.md)
  already provides evidence about deeper opening search. Build on its results
  and saved artifacts instead of commissioning a duplicate large comparison.
- In the [18-claim oracle/network diagnostic](2026-11-04_03-10-00_pbs18_oracle_network_comparison.md),
  integrating all 256 opening iterates and using matched terminal-solved tails
  gave approximately 1.570% gap with network-driven opening search and 1.561%
  with oracle-driven opening search. That specific comparison does not support
  blaming most of the gap on the network. It does not establish the same result
  for 5v5 or for repeated neural continuations.

The working hypotheses are insufficient local convergence, insufficient search
depth, inaccurate continuation values, and inadequate retention of improvements.
They require different remedies and should be distinguished experimentally.

## Priority order

| Order | Work | Main question |
|---|---|---|
| Enabling step | Validate compact play and remove obvious duplicate calculations | Can we use the faster path as the experimental platform? |
| 1 | Frozen-network search comparison | Does more convergence or more depth improve decisions per unit time? |
| 2 | Learned search initialisation and retained solves | Can search improve its own starting point across training? |
| 3 | Stronger targets with mixed search budgets | Can learning preserve and generalise improvements found by search? |
| Supporting work | Specialised two-action backups and less-frequent neural refreshes | Which speed changes improve strength per second? |
| Bounded side investigation | Sparse card-removal transform | Does exact structured arithmetic help now or at larger rank counts? |

A dedicated project starting at the last few claims and sweeping backwards is
lower priority. Those states are rarely reached, particularly as games grow.
Exact late solves can supply reliable labels, but useful stronger teachers may
instead be early or middle-game positions where changing continuation values
changes decisions. Propagating improvements backwards remains an opportunity,
not an established scalable recipe.

## 1. Identify what limits local search

### Comparison

Freeze one compact value network and compare:

| Configuration | Purpose |
|---|---|
| Current depth two, 512 updates | Existing search reference |
| Depth two with substantially more updates, initially 2,048 | Test insufficient convergence |
| Deeper search on selected branches or positions | Test consequences beyond the current boundary |

The larger update budget is a diagnostic, not a decision to multiply the cost
of every future training solve. Report quality against elapsed GPU time as well
as against update count.

Start from saved PBSs covering early and middle play, both actor orientations,
and concentrated as well as diffuse ranges. Add relevant states from matches
against the strong reference. Reuse existing measurements where applicable.

Decision-level results should include values, action changes and solve cost.
These measurements explain behaviour but cannot by themselves establish stronger
play: a solver can become better at exploiting erroneous neural predictions.
Promising configurations therefore need paired whole-game matches against the
same frozen reference, reporting each seat separately and paired differences
with confidence intervals. A balanced score can supplement the seat results.

The compact model requires a brief playing-strength comparison with the saved
wide-model reference. The subsequent search-budget comparison must hold network
weights fixed so that representation and search changes are not confounded.

### Deeper search design

A fully expanded depth-four opening has around a million public nodes. Scope
the deeper comparison using the existing opening result and measured budgets.
Selective expansion should use policy/regret evidence and checks for omitted
deviations. Numerical proximity between claim indices is not a sound strategic
criterion in bluff poker.

Keep CALL exact. Retain broad root-action coverage, and record which deeper
actions are omitted and how alternative actions are reconsidered. A currently
unlikely action is not automatically safe to remove. Changing block depth also
changes the next handoff point; record that as part of the policy definition.

### Interpretation

- More updates help: invest in cheaper updates and useful initialisation.
- Deeper search helps more: prioritise affordable depth and stronger teachers.
- Search optimises its predictions but play worsens: investigate continuation
  errors and coverage before increasing search budgets globally.
- Differences remain uncertain: record the uncertainty; do not select a winner
  from a small fluctuation in a fixed-opponent score.

## 2. Make search improve its own starting point

The current loop retains value targets and network updates, while new local
solves largely start afresh. Test a policy proposal that supplies a useful
initialisation for search at a new PBS.

```text
Value model + policy proposal
             |
         Local search
             |
Better value targets + better policy targets
             |
       Improve both models
```

The first concrete question is whether learned initialisation plus 128-256
updates can match or beat a fresh 512-update solve, including the cost of the
proposal. If successful, the same compute budget could subsequently support
stronger search.

Search initialisation must specify how the proposal becomes initial regrets or
other solver state. Merely changing the first action probabilities can have
little effect once regret matching overwrites them. Test proposal strength so
that a poor initial policy remains easy to correct. Preserve the specified
averaging and hidden-iterate deployment conventions.

Policy targets should use the appropriate reach-weighted local average. Avoid
confusing this training target with the sampled iterate used to play a block.
Initially store compact root-policy targets rather than complete iteration
traces or every internal policy of every solve.

### Use the existing hybrid policy as the first proposal

Discussion added 7 November while the complete-round speed benchmark runs.
This is a proposed next experiment; selective expansion is not enabled in that
benchmark.

The frozen 74k hybrid already supplies an inexpensive action distribution for
each private hand and public history. It can provide the initial proposal
without first training another policy network. It does not condition on an
arbitrary PBS, so search must still adapt that proposal to the current ranges.
A later PBS-conditioned policy model could learn from the resulting solves.

There are two separate uses:

- **Initialise CFR:** turn the proposed strategy into useful regret/averaging
  state and then solve with the existing action set and depth.
- **Allocate depth:** evaluate all legal actions shallowly, then extend selected
  branches using proposal probabilities together with promising deviations
  found by the solve. The value network evaluates the remaining frontier.

The [ReBeL paper](https://arxiv.org/pdf/2007.13544), Appendix J, describes the
first use: compute a best response to the proposed profile, scale its resulting
instantaneous regrets by 15, seed the average as if the proposal had been played
for 15 iterations, and continue CFR. Its policy model is trained from local
average strategies. Policy-guided uneven depth here is an additional experiment,
not a claim about that warm-start implementation.

For a concrete depth experiment, retain the full depth-two tree and extend a
budgeted subset of its nonterminal public leaves by another two actions. This
preserves every shallow deviation; CALL remains exact. Select branches using
the full range and hand-conditioned action distributions for both players.
Using only the actual private hand would construct a different information
problem. Also test whether combining different hands' preferred actions expands
nearly everything, which would limit savings.

Do not allocate all extra depth solely by the frozen policy's probability:
reserve some for large regret, uncertainty or an alternative-action check.
Keep the selected tree fixed within the measured solve initially. Specify its
variable block boundaries and matching range updates explicitly. Training's
25% exploration can remain unchanged; directing search effort does not itself
require reducing exploration or deleting legal actions.

Compare stronger play per elapsed time, including proposal inference and the
initial shallow solve. Additional depth can reduce dependence on short-horizon
neural values, but approximate frontier values still prevent an automatic
equilibrium or safety guarantee.

### Retained solver state is a complementary experiment

Maintain a limited bank of deliberately revisited PBSs, including the opening.
Within a phase using frozen value weights, continue selected solves and replace
their earlier targets with refined targets. This does not depend on a random
game revisiting exactly the same state.

- Identical public histories with different ranges are different problems.
- A cache must include the complete relevant PBS and model version.
- Across a network change, old regrets are not automatically valid accumulated
  regrets for the new problem. Treat reuse as an explicit warm start or reset.
- Freezing an approximate network does not make its predictions exact game
  values or confer an unconditional CFR convergence guarantee.

Retained state helps selected recurring problems; learned initialisation is
what can generalise to the many PBSs encountered only once.

## 3. Improve training targets using mixed search budgets

After identifying search changes that improve decisions, use them to improve
the learning recipe:

1. Ordinary searches provide broad coverage.
2. Selected important or difficult PBSs receive stronger searches.
3. Retain these refined targets in replay and give them adequate fitting.
4. Evaluate whether the resulting model improves subsequent search and play.

Useful candidates include positions where deeper search changes the strategy,
positions with unstable predictions, and positions reached by strong opponents.
Selection must preserve coverage of deviations and relevant private hands,
rather than concentrating only on the policy's preferred paths.

Use a stable held-out set to track target fit, but do not equate lower error on
the current bootstrapped labels with better strategic values. Additional search
can itself generate poor targets when the continuation model is wrong.

This is the intended compounding process: stronger searches produce better
targets and initialisations, which make future searches stronger at the same
cost. The experiment succeeds when that feedback improves measured play.

## Supporting speed work

### Shared calculations and specialised two-action backups

The current compact path computes compatible hand masses for posterior features;
the tree then computes related masses again to turn conditional predictions into
counterfactual values. Reuse them with the correct raw-range scale factors,
including zero-support cases.

A specialised two-action solver can exploit the triangular claim/reply layout
and avoid generic tree allocations, repeated gathers/scatters and unnecessary
intermediate arrays. Time complete solves, including setup and padding, rather
than only isolated kernels. Validate values and regret updates before interpreting
policy differences caused by changed floating-point reduction order.

These improvements benefit several proposed experiments. Scope implementation
around the search configurations that show value in the quality comparison.

### Less-frequent neural leaf refreshes

Test refresh intervals of 2, 4 and 8 CFR updates while still updating reaches
and exact CALL values each iteration. A refresh is neural inference at changed
beliefs, not gradient training inside the solve.

This is an approximate search change: beliefs move between refreshes, so cached
conditional values become stale. Compare strength per unit time, including a
fully refreshed final check. Do not classify this as an algebraically exact
cache optimisation.

## Bounded side investigation: sparse card-removal transforms

### Calculation being accelerated

For rank-count hands h and g, four suits per rank, the number of opponent hand
realisations compatible with a particular own hand is

`K(h,g) = product_r choose(4 - h_r, g_r)`.

The joint deal matrix used by the solver adds fixed own-hand multiplicities
and a normalising constant. Those factors can be handled separately. We want
to apply this kernel to arbitrary range vectors without enumerating every pair
of complete hands.

Inclusion-exclusion expresses compatible mass as total range mass minus mass
containing each held card, plus mass containing each held pair, and so forth.
These are exclusions of physical cards, not exclusions of every card of a rank.
Holding an ace does not make all opposing aces impossible.

For a partial hand j, define

`T(j) = sum_{g >= j} y(g) * product_r choose(4 - j_r, g_r - j_r)`.

This is weighted opponent mass containing a specified set of cards with rank
counts j. Then

`sum_g K(h,g) y(g) = sum_{j <= h} (-1)^|j| * product_r choose(h_r, j_r) * T(j)`.

The first stage builds shared partial-hand summaries; the second combines the
summaries relevant to each own hand. All subset orders through the hand size
are retained, preserving full range correlations. This is not a replacement
of full beliefs with individual-rank marginals.

A five-card hand has at most 32 distinct rank-count subpatterns, including the
empty pattern. Repeated ranks reduce that count: AABCD has 24 and AAAAB has 10.
Precompute the sparse indices and coefficients once per game; update summary
values whenever the input range changes.

### Opportunity and limits

| Rank-only five-card game | Complete hands | Dense contributions | Two-transform contributions |
|---|---:|---:|---:|
| Six ranks | 246 | 60,516 | 8,664 |
| Thirteen ranks | 6,175 | 38,130,625 | 284,856 |

The identity and a six-rank dense-versus-factorised calculation were checked
locally during discussion. No GPU speedup has been established. The counts are
arithmetic contributions, not latency predictions. Dense GPU multiplication
may remain faster at six ranks; signed sums introduce cancellation concerns.

The direct targets are posterior mass and counterfactual conversion operations.
Claim-dependent CALL payoff matrices require additional treatment. This does
not replace neural inference or compute all continuation values at once.

Run a contained benchmark at six, eight and thirteen ranks using diffuse and
concentrated ranges. Check impossible combinations, tiny masses, normalisation
and numerical effects on CFR. Integrate only where measured complete-solve
performance improves. A negative six-rank result is useful and should not delay
the main learning experiments.

## Shared evaluation and deployment conventions

- Preserve full hand correlations and blocker-corrected weighting.
- Keep the existing private linear sampling of search iterates explicit:
  `P(t) = t / sum_{k=1}^T k`. Retain the selected block's strategy and its
  matching belief-update convention until the next specified solve boundary.
- Do not reveal sampled search randomness to an evaluator or replace the block
  with an independently averaged root action followed by mismatched beliefs.
- Use paired deals and appropriate paired uncertainty estimates for comparisons.
  When integrating private hands, public trajectories remain the sampling units.
- Report fixed-opponent scores, D1 attack scores and exact exploitability as
  different measurements. Exact small-game evaluation is available for focused
  correctness checks; it is not a prerequisite to rerun every research idea.
- Record GPU seconds, setup, occupancy, padding and memory alongside update
  counts. The desired result is stronger policies per unit time.

## Proposed execution sequence

1. Briefly validate compact play and remove obvious duplicated calculations.
2. Run the frozen-network comparison of longer and deeper search.
3. Test learned initialisation and bounded reuse of solver state.
4. Run one learning branch incorporating changes supported by those results,
   with stronger targets retained in replay.
5. Fit the sparse-transform benchmark around this work as a bounded scaling
   investigation.

All items above remain proposals. Add configurations, timings, results and
interpretations here as experiments are actually completed.

## 9 November update: uniform opening depth and modified CFR-AVG

**15:04 follow-up:** the [detailed validation and learning plan](2026-11-09_15-04-17_5v5_adaptive_depth_cfr_avg_plan.md)
supersedes the fixed-depth-two later-block suggestion below. Later blocks should
deepen as their measured cost permits, through terminal expansion when affordable.
Refresh 1 is the initial correctness reference, not a permanent production choice.

**Discussion and implementation plan only.** The cold-feature continuation keeps
its existing recipe and six-hour budget. This update launches no GPU work.
The [interactive walkthrough](../../explainers/four_ply_beliefs_and_cfr_avg.html)
illustrates beliefs, streaming, the leaf calculation, and query training.

### Priority: measure a stronger uniform opening before uneven trees

The initial PBS is unique for a frozen model/specification. The current collector
already shares one opening solve across its trajectories. Each evaluation pool
also shares a solve across both seats, but separate pools recompute it. The next
implementation should share the expensive opening across all preassigned pools
for one frozen model/search configuration.

Start with all legal actions in a four-ply opening, jointly optimizing both
players' first two decisions. Time setup, neural inference and CFR work, record
peak memory, and measure 512 updates before extending to 1,024/2,048 when the
cost permits. These are proposed measurement points, not a promised training
budget. The earlier 17-minute measurement used an older network/solver and is
not a current timing. Retain two-ply blocks after the opening initially.

Streaming consumes selected iterations for preassigned trajectories and retains
their boundary states. It avoids storing hundreds of roughly 0.94GiB full
opening profiles. It does not eliminate solver workspace or leaf inference.
Each model update changes the opening problem; a persistent solver warm start
across models would be an additional explicit recipe choice.

### Modified CFR-AVG: calculation and handoff must change together

The active 5v5 implementation is current-belief CFR-D style with alternating
CFR+, linear iterate sampling and raw-neural refresh4. The older
`scripts/pbs18_cfr_avg.py` prototype is not called by this pipeline.

For the new branch, accumulate the own-reach-weighted average strategy and
derive leaf beliefs from it. Let q_bar_t be the predicted leaf counterfactual
value, including compatible-hand mass, at that average strategy. With linear
weights w_t=t and W_t=t(t+1)/2, the proposed extrapolation is:

`q_effective_t = (W_t * q_bar_t - W_(t-1) * q_bar_(t-1)) / w_t`.

This adapts the paper's practical value-difference method to our weighting;
it is not merely querying average inputs. The paper's sampled actions and
belief propagation also use different strategies in CFR-AVG: sample the path
using the selected iterate, construct the next PBS using its corresponding
average strategy. [ReBeL Appendix I](https://arxiv.org/html/2007.13544v2#A9).

Before a long run, check:

- Fixed-continuation identities with blockers, zero reach and tiny masses.
- Correct own-reach averaging and the timing of both alternating half-steps.
- Streaming versus retained selected action/belief profiles on the same draws.
- Target accumulation and fresh child labels under the new belief convention.
- Finite-difference numerical stability at larger iteration counts; no silent
  clipping of extrapolated CFVs as if they were conditional win probabilities.
- Refresh values each update for the initial correctness path. Holding raw
  predictions for four updates and then differencing them may produce jumps;
  investigate reuse separately once a fresh-value implementation is validated.

The existing prototype uses simultaneous updates and average-policy deployment;
copying it unchanged would introduce additional algorithm changes. The practical
depth-limited extrapolation is empirical, not a new safety guarantee.

### Query learning alongside depth four

Sample actual neural frontier PBSs across opening iterations and branches,
including both alternating phases. Batch separate two-ply teacher solves at
those states, add targets to replay, fit the network, then rebuild the opening.
Keep broad self-play/query coverage so a single repeated opening label cannot
dominate training. An initial extra-label budget around the current 35% of
collection time is a starting allocation; measure the deeper opening's costs
before fixing it. This is offline target generation, not a child solve inside
every parent CFR update.

A two-ply teacher at a four-ply frontier examines actions five and six. The
parent still jointly optimizes actions one through four. A query at an internal
two-ply state can also be freshly labeled, but extracting its existing backed-up
parent value is not automatically an equilibrium target for a new solve.
The 9 November pipeline audit already found large early-state discrepancies
for that shortcut.

With accurate continuation values, shallow search can approximate a deeper
solution. Finite query training does not make the methods algorithmically
equivalent: network error, training coverage, changing beliefs, and deployment
boundaries remain different.

### Candidate next learning run

After reviewing the current cold continuation, select the initial network and
run a separate branch with modified CFR-AVG, a shared uniform four-ply opening,
two-ply later blocks, and continuing fresh/query learning. Both seats improve
inside the opening solve. Preserve the current run and its results.

Use the fixed 74k hybrid only for evaluation, retain per-seat confidence intervals,
and aim for roughly 10–20% of runtime on evaluation after measuring cost. Reuse
existing results as references; a second long control run is not required for
an initial combined-method test. Small frozen-network checks can isolate depth
and leaf-method changes. Claims of reduced exploitability require a separate
attacker evaluation; head-to-head scores alone cannot establish that.
