# 18-claim PBS values and repeated search

## Question

Can a small network learn strategically useful values as both players' hand
ranges change, and can those values support repeated shallow CFR+ search?
Start with the ordinary four-rank, two-card, 18-claim game, without EXACT.
There are ten private rank-multiset hands per seat.

**In plain language:** first manufacture reliable answers for a collection of
positions and hand ranges; train the network to predict those answers; then let
CFR query that network while choosing moves and measure the resulting policy's
exploitability. This is supervised value learning followed by repeated-search
evaluation. It is not yet the self-play loop that repeatedly creates new training
positions and improves the value network.

## Initial progress

- Full reference reached **0.046869% exact whole-game gap at256 updates**.
- Dataset completed: **3628 training /908 validation PBSs**. Targets are within
  [-1,1] to floating-point tolerance; maximum accepted conditional reference gap
  is0.09955pp in training and0.08833pp in validation.
- The direct-head model has substantial errors on early/off-distribution ranges.
  A CPU audit in`value_audit.json` breaks these down by latest claim.
- Its32-update **fixed/revealed-seed** search policy has62.2738% whole-game gap.
  This is not a measurement of the hidden-randomness policy. Revealing an
  iteration seed can expose pure choices even when an unrevealed mixture would
  be strong; do not attribute this entire number to value approximation.
- Late-subgame scores alone are insufficient: some late positions have essentially
  forced good decisions. The first conditional search grid covers2/4/6/8 remaining
  raises; whole-game attacks additionally expose earlier decisions.
- Initial fitting, fixed-seed comparisons and the eight-seed hidden-mixture
  evaluation described below have completed.

Authorized research VM: **58333403**, the retained meta GPU. Existing 2v5
experiments remain paused; 5v5 on55757575 is untouched. Output root:
`/root/liars_poker/artifacts/pbs18_20261103/main/`.

## First run

1. **Full-game reference:** packed, alternating tabular CFR+ from the opening,
   checked every256 updates, at most2048. Compute unrestricted exact best
   responses to its average policy. Early stopping tolerance0.1 percentage
   points of gap. Finite-iteration CFR is not an exact Nash oracle.
2. **PBS reference data:** extract reached PBSs from that policy, accepting only
   positions whose conditional full-BR gap is at most0.1 percentage points.
   Supplement with full-support random likelihood factors at every latest claim
   and for both actors. These random ranges are deliberately off-policy; do not
   describe them as self-play. Solve each entire remaining tree to the same
   measured tolerance, up to2048 updates. Unconverged labels are logged and
   excluded from training. Keep independent held-out range examples.
3. **Two architectures on the same data:** a128-wide, two-hidden-layer shared
   MLP with one ten-value head per seat; then a centred-residual variant with a
   shared scalar PBS value and posterior-centred per-hand residuals. Each gets
   4000 fitting minibatches of256. Select checkpoints by held-out value error.
4. **Search tests:** two-public-action local CFR+ at32 and128 updates, repeated
   at subsequent decisions. Evaluate held-out PBSs through their full remaining
   trees, then tabulate and exactly attack a complete18-claim search policy.

Random-range data use128 training and32 held-out PBSs per actor/latest-claim
group for up to8 remaining raises. Counts halve with each earlier claim, with a
minimum of2 train and2 held out, to bound the cost of full reference solves.
The opening itself is supplied by the full-game reference. This first dataset
therefore has less independent range coverage early; report that limitation.

## Representation and targets

State: latest claim, actor, both complete reach-likelihood vectors. A fixed
joint deal kernel handles card removal; vectors are not treated as independent
posterior marginals. Add deterministic features for exact rank multiplicities,
any pair, multiple pairs and trips, plus current-claim truth probability for
each possible hand. Rank summaries supplement the full vectors.

Outputs are signed conditional values for every private hand of both players.
CALL is exact everywhere, and the highest claim's forced-call value bypasses
the network. Both architectures preserve posterior-weighted zero-sum consistency
and bounded utilities. Loss has90% posterior weighting plus a10% uniform-hand
floor, so rare hands are not ignored. Targets from terminal reference games
contain finite-solver error but no Monte Carlo outcome noise.

Search recomputes leaf ranges and values on every iteration. Training targets
from a neural-boundary solve, where used, average iteration root values rather
than substituting a single evaluation of the averaged strategy.

## What the exploitability numbers mean

All exact-BR scores integrate every compatible private deal and all public
continuations. They do **not** use our depth-one responder. With signed utilities,
`gap_percent = 50 * (BR1_value + BR2_value)`; equivalently100 times
`1 - (P1 defender win probability + P2 defender win probability)`.
No game-sampling CI is appropriate for these deterministic exact calculations.

- **Reference whole-game gap:** actual full-game exploitability metric of the
  saved deterministic tabular reference policy pair.
- **Conditional PBS gap:** full-BR exploitability for that specified subgame and
  joint range, not an estimate of whole-game exploitability.
- **Search whole-game gap:** exact full BR against the complete search policy
  with its iteration-sampling seed fixed and available to the attacker. The
  iteration is sampled with linear weights and the chosen strategy's likelihoods
  are passed onward. A compute batch shares the iteration draw. This is a
  deterministic, reproducible diagnostic policy. It is **not** the exact
  exploitability of a policy with hidden fresh search randomness. Averaging such
  seed-conditioned attack values would give a conservative bound on that mixture,
  not its exact BR. A single seed alone is not that bound.

Search includes a documented0.01% uniform legal-action mixture to define
off-path beliefs. The exact attacker sees and attacks that same policy. No
ReBeL safety guarantee is claimed for this implementation or learned values.
Do not silently substitute the older averaged-handoff pilot.

## Correctness and performance

Four independent tests cover full BR versus scalar hidden-hand enumeration,
zero-sum backups, batch/serial CFR agreement and terminal convergence, exact-leaf
oracle scaling, and both value-head constructions. Tests pass locally and on
the VM. The enumeration test caught an implementation mistake applying the
opponent's CALL probability after marginalization; corrected before data creation.

CUDA graph/eager comparisons are checked before the main run. Non-deterministic
GPU reductions caused tie-dependent off-path differences in the full-tree check;
deterministic reductions make those paths agree. Neural graph capture also avoids
CPU-to-GPU scalar copies. Full and neural solves must pass the comparison gates.

Measured deterministic probe:64 full-game CFR+ updates including setup/evaluation
took **1.80 seconds**, reaching **0.6051% exact gap**. These are probe results,
not a claim about the final learned policy. Six-remaining-raise,32-update label
batch sweep:16/64/256 roots took0.269/0.288/0.270seconds including graph setup.
Only legal edges are stored; all private hands and all legal claims are retained.

## Artifacts and next decision

- `events.jsonl`, `status.json`: live stages, timings, reference gaps, fit metrics.
- `full_reference.pt`: tabular reference.
- `labels_*.pt`, `dataset.pt`: reproducible labels, splits and reference gaps.
- `direct_heads.pt`, `centred_residual.pt`: selected value models.
- `*_search_*.pt`, `*_whole_*.pt`: exactly evaluated deterministic policies.
- `results.json`: model and exploitability comparisons.

Code: `scripts/pbs18_core.py`, `scripts/run_pbs18.py`, `scripts/start_pbs18.sh`;
tests: `tests/test_pbs18.py`.

This first run tests reference accuracy, supervised value learning and search
quality. A self-play replay/retraining loop with fresh search-induced PBSs is the
next stage, after these diagnostics identify whether the boundary is usable.
It is not already a full ReBeL training implementation. Do not require this
first model to beat our mature18-claim recipe after a small supervised dataset.

## Correction: evaluate hidden search randomness

The user's objection is correct: revealing the internal search seed is an
extra advantage for the attacker. Hidden search randomness is implementable
and must be included when judging the randomized policy. A fixed-seed score
alone does not establish that the deployed randomized search is weak.

The next evaluation reuses both trained models and the existing 32-update
seed731 policies. It builds seven further complete seeded search policies,
reporting the mixtures after each addition. Each player independently selects
a private seed uniformly from the available set at the beginning of the game.
The seed remains hidden, although observed actions can reveal information about
it. This is not a shared hidden correlation device between the players.

For player i, private hand x and public history h, the equivalent behavioral
policy is

`pi_mix(a | h,x) = sum_s w_s * own_reach_s(h,x) * pi_s(a | h,x)`
`                 / sum_s w_s * own_reach_s(h,x)`.

Here own reach is the product of that player's earlier action probabilities.
Opponent reach must not enter this posterior over the player's seed. Uniform
averaging of action rows ignores information revealed by earlier actions;
averaging seed-conditioned best-response scores gives the attacker the seed.
Neither is the desired evaluation. The reach-weighted behavioral policy can
instead be evaluated by our ordinary exact full-game best response.

This gives **exact exploitability for the specified finite hidden-seed mixture**.
Eight seeds are an approximation to the unrestricted distribution of search
randomness, not an exact integration over all possible RNG streams. Increasing
the seed count need not monotonically improve the score. There is no deal-sampling
noise in these scores; variation due to which seed population we use is separate.
The underlying search still uses its existing seed-conditioned belief handoff;
this evaluation correction does not establish ReBeL guarantees for that handoff.

Tests check realization equivalence against fixed opponents for both seats,
explicit averaging over independent pairs of seeds, the bound from revealing
seeds to the attacker, and the failure of naive row averaging. They pass locally;
the remote launch runs them again before evaluation. Code:
`scripts/pbs18_hidden.py`, `scripts/run_pbs18_hidden.py`,
`tests/test_pbs18_hidden.py`. Outputs:
`artifacts/pbs18_20261103/hidden32/{events.jsonl,status.json,results.json}`.
Saved mixed policy tables are directly playable; individual seed tables also
allow replaying the explicit private-seed construction.

### Completed eight-seed result

Both models use32 local CFR+ updates. Each hidden score is an exact full-game
BR against the specified eight-seed mixture.

| Model | Hidden-seed gap | Mean revealed-seed gap, same seeds | P1 defender win | P2 defender win |
|---|---:|---:|---:|---:|
| Direct heads |53.5569%|66.3460%|24.7411%|21.7020%|
| Centred residual |46.7945%|56.6618%|26.8878%|26.3177%|

Hiding randomness helps substantially, but these initial policies remain highly
exploitable. This comparison does not isolate value error, search/handoff error
or finite seed population effects. Results are in`hidden32/results.json`.

## Depth and training-scale clarification

Depth2 means **two individual public actions**, for example P1 raises then P2
raises, followed by a network boundary with P1 to act. Every legal action is
expanded; CALL terminates with an exact payoff at either ply. The next actual
decision triggers a fresh depth2 solve. It does not mean two decisions per
player, and the model is not retrained during evaluation.

Training has only3628 distinct PBS examples, each with ten hand values per
player. The4000 minibatches of256 reuse these examples (about282 dataset passes
in expectation), rather than generating a million distinct positions. Coverage
is deliberately much thinner early: random-range training examples per actor
fall from128 per latest-claim group with8 remaining raises to2 with14 or more.
Reference-policy examples supplement this, but cannot cover the ranges induced
by the learned search. This was a bounded pipeline pilot, not a sufficient-scale
test of PBS learning. The current results do not establish that this approach
fails. A next training experiment should expand early/search-induced PBS coverage
and repeatedly collect, label and fit fresh positions, while retaining a held-out
set and whole-game hidden-randomness evaluation.
