# 69 claims: a B-continuation policy-improvement attacker

**Plan, 21 October 2026 (London time).** This experiment builds a stronger
*P2 attacker* against fixed P1 policies. It does not change the guarded LP
solver or require a new P1 policy. The immediate motivation is the
[guarded-versus-unguarded result](2026-10-20_20-19-00_69_claim_guarded_vs_unguarded_menu_expansion.md):
the unguarded P1 policy wins only 46.3153% against fixed B in the P2 seat.
Its old depth-one score appeared to miss this weakness. **Correction (21
October):** a bug in batched
lookahead caused the responder to use B instead of saved P1 response rows at
two-claim histories. The old depth-one figures for composite response-table
policies are withdrawn. Corrected values appear in the table below; fixed B/J
scores are unchanged.

## The policy-improvement operation

Fix a complete P1 target policy `pi`. For the main target, `pi` opens with
P22, uses the 200 saved first-response tables at their public roots, and uses
B everywhere else. Let `beta` be **B in the P2 seat**. At any P2 information
set `I = (P2 hand, complete public history)`, define

```text
Q_beta(I, a) = expected P2 terminal payoff after action a,
               with P1 following pi and P2 following B thereafter.
V_beta(I)    = sum_a B(a | I) Q_beta(I, a).
```

The hand expectation in `Q_beta` uses P2's *actual belief* over P1 hands:
deal probabilities, card blockers, and the likelihood of **P1's past
actions under the whole composite `pi`**. Average over possible P1 hands
*before* choosing P2's action; the attacker must not observe P1's actual
hand. P2's own past action likelihood cancels when conditioning on its full
information set. `CALL` has an exact belief-weighted payoff. For a raise,
simulate or enumerate P1's reaction under `pi`, then P2 follows B at its
future decisions until terminal. In particular, a first P2 raise must call
the appropriate saved P1 response table, including B fallback outside the
200-root panel.

The improved attacker `A1` chooses the legal action with largest `Q_beta`
at **each** P2 decision it reaches. Its `Q_beta` calculation assumes B after
the current action; when another P2 decision actually arrives, `A1` chooses
again. With exact values at all reachable information sets, this is ordinary
single-agent policy improvement against the fixed `pi`: `A1` is at least as
good as B. The game is finite and P2 remembers its hand and actions. In the
experiment, values are sampled and only some information sets are covered,
so that guarantee does **not** apply to the measured attacker. At uncovered
information sets `A1` plays B.

This is different from the existing depth-one responder, which looks ahead
one of its own decisions and uses a call-next leaf rule, then replans on
subsequent turns. A B continuation can value a raise that needs several
later B actions to pay off. It can still miss an early raise that becomes
profitable only if P2 deviates from B again later; the `A2` pass below
addresses that limitation. `A1` need not beat depth-one on every P1 target.
Neither score is an exact best response.

## Fixed targets and existing controls

Build a separate `A1` against each target below using the **same training
budget and algorithm**. Freeze each attacker before whole-game scoring.
The first two rows are the important controls; they make it easy to tell
whether this construction finds a weakness the current responder misses.
The percentages are existing P1 win rates, not predictions for `A1`.

| Fixed P1 target | P1 win vs fixed P2 B | P1 win vs its own corrected P2 depth-one | Why include it |
| --- | ---: | ---: | --- |
| Unguarded eight-option LP over the original 100 roots | 46.3153% | **30.9918%** [30.9086, 31.0750] | Known weakness; corrected responder strength check |
| P22 + 200-root guarded LP, then B | 49.2557% | **41.9388%** [41.8665, 42.0111] | Main policy under study |
| P22 + 200-root 50/50 B/J-objective LP, then B | 49.7628% | **43.8331%** [43.7496, 43.9167] | Recent range-objective policy; it also scores 53.1156% vs J |
| P22 opening, then B | 49.3207% | 45.9225% | Opening control; no response-table overlay, so unaffected |
| Pure B in P1 | 49.7749% | 45.7154% | Optional source-policy control; no response-table overlay, so unaffected |

Corrected depth-one rows use 64 × 16,384 games. Brackets are approximate
95% game-sampling intervals for each policy's own responder. They do not
measure uncertainty in constructing the responder. The 50/50 policy's old
49.2825% depth-one score is superseded; its fixed B and J results remain
49.7628% and 53.1156%. Differences between targets can use paired deal seeds,
but each target faces its own responder, so each row is a different
target-attacker pair.

The first row is saved in the [guard comparison](2026-10-20_20-19-00_69_claim_guarded_vs_unguarded_menu_expansion.md),
the next two in the [200-root report](2026-10-21_00-56-00_69_claim_panel200_first_only_lp.md)
and [50/50 objective report](2026-10-21_04-00-00_69_claim_b_j_range_objective.md),
and the last two in the [guard-objective report](2026-10-20_19-15-00_69_claim_guard_objective_test.md).
These are **first-seat P1** comparisons. A later experiment can reverse the
seats to attack a fixed P2 target; that needs its own P1 baseline and
belief/value pass. These P2 results alone do not give the two-seat
exploitability number. The local policy inputs are B under
`artifacts/cfr69_opening_rollout_bench_20261020/base_policy/`, P22 under
`artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy`, the
unguarded response tables under
`artifacts/cfr69_guard_compare_solve_20261020/roots/*/policy_unguarded.npy`,
and the two guarded response-table directories listed in the
[playable 200-root policy explainer](../../explainers/69_claim_p22_200_root_guarded_lp_snapshot.md).

## Build a playable attacker without a full history table

1. **Measure the unit cost first.** On 512 P2 information sets spanning the
   first P2 decision and later public histories, value every legal action
   with 16 complete B-continuation draws. Record unique histories, network
   rows, cache hit rate, GPU inference time, rollout time, memory, and
   seconds per `(I, action, draw)`. Compare a 64-draw subset with a
   512-draw reference to see whether the leading action is stable. This
   measurement determines the feasible coverage and draw budget; no
   hours-per-candidate estimate should be asserted before it.
2. **Collect information sets by reach.** Generate complete games against
   each fixed P1 target with a prespecified mixture of P2 B, J, and that
   target's frozen depth-one responder. Begin with 20,000 games per target,
   equal numbers from those three P2 policies. Retain `(history, P2 hand)` and
   empirical reach, including every P2 decision in the game. Include the
   first P2 decision broadly across P1 opening claims and P2 hands, so a
   policy that steers to a different first raise is not confined to B's
   favorite line. Select up to 2,048 information sets for the first screen,
   then expand toward 8,192 if the measured cost permits. Include later
   histories reached by the emerging `A1` in a second collection pass.
   Record game-weighted table coverage under each roll-in policy; an
   unvisited history uses B at play time. If the table covers little
   decision mass, increase the coverage budget before interpreting a weak
   score as evidence about B-continuation search.
3. **Estimate `Q_beta` in batches.** For each selected information set,
   evaluate `CALL` analytically. For raises, reuse a draw of possible P1
   hands from the correct posterior across all legal P2 actions, then branch
   those actions and play each branch with P1 `pi` and P2 B. Start with 16
   continuation draws per raise; spend more draws on actions close to the
   leader, up to a budget chosen from step 1. Group `(I, action, P1 hand)`
   work into GPU policy-inference batches and cache repeated public-history
   queries. There is **no inner CFR or LP** in this value pass. Save the
   action means, uncertainty estimates, seeds, and number of draws, rather
   than only the chosen action.
4. **Freeze the P2 decision rule.** Set a covered row to its best-valued
   action only when its independently estimated advantage over `V_beta(I)`
   exceeds the Monte Carlo uncertainty threshold; otherwise keep B's row.
   Tune this threshold on a validation set, then freeze it. The deployed
   policy is a lookup by public history and P2 hand with B fallback, so
   whole-game scoring does not run rollouts inside each decision. Report
   the fraction of P2 decisions and games that use a learned row, the
   fallback mass, and the mass on which the sampled action differs from B.

A useful cheap variant changes **only P2's first decision**, then follows B.
Run it as an ablation. The main `A1` changes every covered P2 information
set and therefore tests whether better long-range P2 play matters beyond
the first raise. If the first pass works, `A2` can repeat the operation
using `A1` as the continuation policy and gather histories reached by `A1`.
Re-estimating `Q` for the new continuation is necessary; simply reusing
`Q_beta` would not be a second policy-improvement pass.

## Evaluation and decision rules

Score each frozen `A1` against its fixed P1 target on independent, paired
deals and random streams. Start with 16 x 8,192 games, then use 64 x 16,384
for the policies that change a decision or have a close comparison. Report
P1 win rate and the paired interval for `A1` versus fixed B; lower P1 win
means a stronger P2 attacker. Score the existing fresh depth-one responder
on the same game cohort. Training rollouts, threshold selection, and final
games must use disjoint seeds. These intervals cover game sampling, not
error in the learned `Q` values.

The first success gate is the unguarded target: `A1` should at least recover
fixed B's known attack within evaluation uncertainty, and ideally beat it.
If `A1` loses substantially to B there, inspect belief construction,
continuation payoff signs, row coverage, and winner's-curse error in the
sampled action maximum before using it as a policy selector. On the 200-root
target, a reproducible lower P1 win rate than both B and depth-one would
expose an additional vulnerability. A tie with B is still informative about
the evaluator: it would not establish low exploitability.

For comparisons across P1 candidates, also cross-play **every frozen P2
attacker against every P1 target** and keep that attack bank versioned.
Report each opponent separately. A shared-bank worst score is useful only
when all P1 candidates face the *same* bank; select its strongest entry on
validation games and report it on fresh test games to avoid a noisy maximum.
As new attackers are added, rescore all old P1 candidates against the
enlarged bank. This gives a comparable discovered-vulnerability measure,
while still remaining a lower bound from actual playable opponents rather
than a claim of exact exploitability.

## Correctness checks and stopping point

Before comparing policies, verify that fixed-B whole-game scoring reproduces
the saved B controls on matched seeds, that belief-weighted exact `CALL`
values agree with direct hand enumeration on sampled histories, and that
every Q branch invokes the correct P1 overlay and legal action row. On a
small set of `(I, action)` pairs, compare batched continuation means with a
separate high-draw scalar rollout. Check that no chooser receives P1's true
hand or a future random outcome. Save the fixed target and attacker hashes,
coverage, cost profile, action-value samples, trained rows, game scores,
and per-replicate differences.

The first report should answer three questions: does B continuation find
the known unguarded weakness, does it improve on B or depth-one against the
200-root policy, and what does one extra unit of value-sampling compute buy?
If it works, the next change is a second attacker-improvement pass or a
learned value model for the B-continuation returns. Neither is required for
the first experiment.
