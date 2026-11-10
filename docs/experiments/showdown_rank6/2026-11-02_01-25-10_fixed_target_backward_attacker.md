# 2v5: backward-solved attacker versus direct D1 and sampled CFR

## Question

For P1 meta candidates, the existing optimized-early + own-D1 diagnostic gave
P1 a higher win rate than direct D1. Direct D1's early actions are feasible in
the restricted optimization, so this reversal is not inevitable. Possible causes
were insufficient optimization, inaccurate continuation estimates, or a mismatch
between the solve and actual playback.

The user requested a direct backward solve and **fresh-game evaluation**.
We tested P1 candidate3, whose own-D1 continuation column was already complete.
The continuation GPU was paused safely; the other GPUs were unchanged.

## Frozen inputs

- Root: `artifacts/showdown_2v5_meta_20261031` on VM58333403.
- Target: `solves/p1_03/policy_02000`.
- Existing attacker: `solves/attack_p1_03/policy_01000` (1,000 sampled CFR+ updates).
- Leaf values: `columns/d1_p1_03`, eight rollout replicates per compatible hand
  pair, stored FP16. P1 follows the frozen baseline suffix beyond four claims;
  P2 follows D1 computed against the complete frozen P1 candidate.
- Diagnostic output: `fixed_target_backward_20261102/p1_03`.
- No new continuation table, target retraining, or responder-menu change.

## Method

At each P2 second decision `(c,r,a, P2 hand)`, integrate over compatible P1 hands
using exact chance weights and P1's fixed action likelihoods. Compare exact CALL
with each raise's estimated continuation utility, and take the maximizing
action **after** integrating hidden P1 hands. Store the chosen P2 action.

Sum these values through P1's preceding fixed second action, including its CALL
branch; then maximize at P2's first decision after claim `c`. Finally sum over
P1's fixed opening and chance. Counterfactual values include P1 action reach
already, so target probabilities must not be multiplied a second time during
backup. P2's own reach is excluded when choosing its actions.

This is exact optimization of the restricted game **with the saved estimated
leaf values**, not an exact best response in the original full game. It produces
a valid deterministic early attacker and then hands off to the same frozen D1.

We also evaluate direct D1's early choices and the existing CFR average strategy
under that identical leaf table. The optimum must dominate both there.

## Validation

- Independent exhaustive recursion on a small asymmetric game matches all
  three table expectations; hidden opponent hands are summed before maximizing.
- Different parent/leaf batch sizes produce the same values and chosen actions.
- Published compressed attacker reproduces the chosen actions exactly.
- New whole-game replay matches the existing optimized-replay evaluator on
  identical draws, for both a stochastic early policy and the deterministic
  backward policy.
- Live D1 queries agree with stored direct-D1 decisions at sampled reachable
  information sets of the actual 2v5 game.

An initial diagnostic validation check used an int16 gather index; it was fixed
to int64 before any fresh evaluation ran. The completed backward solution was
reused. This did not change either the leaf values or the solved policy.

## Fresh evaluation

**1,048,576 games per attacker**, new seed **2026110203**. The same sampled P2
hands and action uniforms are used across the three methods, enabling paired
difference intervals. P1 hidden hands are integrated using the actual target
policy and card-removal weights. Scores come from full game playback, not leaf
table lookups. The seed differs from both table construction and previous scores.

All percentages below are **P1 target win rates**: lower means a stronger P2 attack.

| Attacker | Estimated-table expectation | Fresh P1 wins, 95% CI |
|---|---:|---:|
| Direct D1 | 33.6194% | **33.5613% [33.4980, 33.6247]** |
| Existing CFR early + D1 | 33.7843% | **33.7848% [33.7171, 33.8525]** |
| Backward early + D1 | **32.6845%** | **32.7011% [32.6385, 32.7637]** |

Paired attacker gains, expressed as reductions in P1 win rate:

- Backward versus direct D1: **0.8602 percentage points [0.8176, 0.9029]**.
- Backward versus existing CFR attacker: **1.0837 pp [1.0267, 1.1406]**.
- Existing CFR attacker is **0.2234 pp weaker than direct D1
  [0.1617, 0.2852]** on the fresh paired games.

![Saved-table and fresh-game attacker comparison](../../figures/showdown_fixed_target_backward_20261102.png)

[Raw result JSON](../../data/showdown_fixed_target_backward_20261102.json).

## Interpretation

The suspected under-optimization is real in this diagnostic. The CFR attacker
was worse than direct D1 even on its estimated training objective. Backward
optimization finds an attack that is materially stronger on fresh games too.
The new attack's table prediction is close to observed performance; these
results do not suggest that leaf-noise exploitation explains away its gain.

This establishes a failure of the finite sampled-CFR diagnostic to find the
best available early attack; it does not prove that every implementation detail
of CFR is correct or that all candidates have the same size of missed attack.
It also does not turn this restricted attacker into a full-game exact BR.

The backward last-decision pass took **4.82 seconds**. Solving and exporting
took **11.46 seconds** after loading the single column. The resumed fresh
evaluation phase, including policy loading/validation and all three million-game
replays, took **24.42 seconds**. These timings exclude software implementation,
deployment and the original continuation-column construction.

## Next step and run state

Use backward optimization instead of sampled CFR for fixed-target diagnostics
where the continuation table is already available. The implementation currently
covers P2 attacking a fixed P1; the opposite seat needs its corresponding backup
order. Candidate policy training remains a two-player restricted solve and is
not replaced by this diagnostic algorithm.

The original continuation queue and its existing follow-ups were restored after
this test. Production attacker construction and menus were not changed yet.
