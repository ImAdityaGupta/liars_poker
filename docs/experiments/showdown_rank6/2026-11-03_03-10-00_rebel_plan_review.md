# ReBeL proposal: implementation review

Review of [the proposed plan](2026-11-03_02-53-04_rebel_plan_for_showdown.md).
No new ReBeL training was launched. The separate claim-restriction screen is a
policy diagnostic, not an implementation of this plan.

## Assessment

The direction is promising: replace a fixed B/S continuation with a value model
for a game conditioned on public reach, and let search change the strategies
that induce that reach. Separate search correctness, value learning, and policy
handoff before trying to beat an established large-game policy. However, several
details below are material algorithm choices, not cosmetic implementation details.

Low late-game reach under self-play or our current D1 attackers is not a safety
certificate. A better attacker can change the distribution of visited histories.
It also cannot force every history: the defender's earlier actions and calls
restrict what an attacker can reach. We need unilateral-deviation coverage,
not just self-play coverage or arbitrary uniform histories.

## Corrections before implementation

### 1. Define ranges without double-counting the deal prior

For the joint deal kernel K and per-player action likelihoods r0, r1, the public
joint distribution is proportional to K[h0,h1] r0[h0] r1[h1]. Our pilot uses
normalized reach factors r, not independent posterior marginals.

The proposal instead defines beta_i as normalized marginal deal-prior times
reach, then also uses K. Those conventions can coexist only with an explicit
conversion: r_i is proportional to beta_i / prior_i on supported hands.
Using K * beta0 * beta1 directly counts the marginal priors twice. Prefer the
existing normalized-reach-factor convention and document the joint formula.

### 2. Zero own reach does not make a counterfactual hand value undefined

For own hand h, its opponent distribution is proportional to K[h,o] r_opp[o].
This may be well defined even if r_self[h] is zero. Such hands need values so
earlier regret updates can discover a profitable deviation into that branch.
Only zero compatible opponent mass makes this conditional value undefined.

Do not silently remove zero-own-reach hands from the training loss. Train all
counterfactually feasible hands, with explicit coverage/floors and diagnostics
by both own reach and compatible opponent mass. Belief-weighted mean error can
hide precisely the errors that a regret update will exploit.

### 3. Average iteration values, not just a final average-policy backup

The proposal says to use root values from the averaged strategy as targets.
For its specified CFR-D route, the paper instead accumulates the root value
vector from each iteration and averages those vectors with the chosen weights.
Evaluating the final averaged policy with newly queried leaf beliefs is generally
different. This distinction matters because the leaf oracle depends on beliefs.
[ReBeL sections 5.1 and Appendix B](https://arxiv.org/html/2007.13544).

In `scripts/showdown_belief_search.py`, `search` currently calls `backup(p,q)`
on each iteration, so **leaf beliefs already are recomputed each iteration**.
It then averages p and q and calls `backup` once more for its returned values.
That final return is the part to change for a faithful CFR-D training target.
The shallow two-action structure makes local strategy averaging simpler than
in a deeper tree; extending depth still requires proper realization weighting.

### 4. Decide when a sampled solve hands off

Follow a sampled iteration's policy within the solved subgame, carrying the
beliefs induced by that same profile to its boundary. Resolving again after
every single public action is a different schedule from following a two-action
solve to its boundary. Implement one precisely before combining variants.

Sampling must be independent of the acting player's actual hand. Keep internal
search randomness private to the policy; an evaluator must not give the opponent
the sampled iteration or random seed as additional observations.

### 5. Separate mixture exploitability from seed-by-seed exploitability

Best-responding separately to every frozen seed and averaging the scores gives
the attacker knowledge of the seed. It is an upper bound on exploitability of
the hidden-seed mixture, not its actual exploitability. Likewise, arithmetic
averaging of action probabilities independently at each history can lose the
correlations induced by earlier random choices; use realization-weighted mixing.

The ReBeL paper reports Liar's Dice evaluation using policies averaged over
1,024 playthroughs and explicitly labels the reported numbers upper bounds.
Reproduce the reference evaluation's semantics before calling a score exact.
[ReBeL Table 2](https://arxiv.org/html/2007.13544).

### 6. A fresh equilibrium oracle is not a blueprint continuation lookup

`resolve_dense.py` supplies fixed-blueprint continuation calculations and local
solves with those supplied payoffs. It is not already an equilibrium oracle for
arbitrary new leaf beliefs. `CFRPlusDense` supplies useful full-game arithmetic,
but likewise needs adaptation for a last-claim root and arbitrary reach factors.

A single 18-claim full solve being feasible does not make thousands of full
continuation solves per outer search cheap. Start oracle checks on bounded late
subgames with few remaining claims, verify with an independent best response,
then measure cost before attempting all 18-claim histories. A finite CFR solve
is numerically approximate even when every update enumerates the tree exactly;
report its residual gap as the oracle tolerance.

### 7. Self-play targets alone cannot certify value accuracy

Held-out agreement with bootstrapped search targets can stabilize while the
targets remain wrong. Keep independent oracle-labelled positions, including
positions/hand rows queried during search that have little realized play mass.
Measure decision regret as well as value error. Constant-sum projection is a
consistency constraint, not a replacement for accurate counterfactual values.

The state compression to last claim, actor, and reach factors is appropriate
for this game's equilibrium continuation (plus spec/card-removal kernel).
It is not automatically appropriate for values of a frozen history-dependent
B/S suffix. Keep those two target definitions separate.

## Suggested first implementation milestone

1. Specify reach factors, value normalization, zero-mass treatment, iterate-value
   averaging, and sampled-subgame handoff in one small solver interface.
2. Use existing late subgames with an independently checked equilibrium oracle;
   include asymmetric and zero-own-reach cases. Establish the iteration/error curve.
3. Replace only the oracle with a learned model and measure its *incremental*
   error on the same positions, including deviations.
4. Then train across the small full game and evaluate the complete randomized
   policy with a correctly defined attacker. Progress to six-rank games once the
   learning and handoff errors are understood, not after an arbitrary time budget.

This is a correctness ladder, not a demand to beat every existing small-game
policy before investigating scale. Use batched GPU work for substantial oracle
generation; do not launch concurrent memory-heavy dense evaluations on the laptop.
