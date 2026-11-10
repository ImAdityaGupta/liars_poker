# 2v5: full-menu backward responses as an inner solver

## Question

Can we improve an early policy substantially using the continuation columns we
already have, before paying for another outer iteration's responder column?
The preceding [fixed-target diagnostic](2026-11-02_01-25-10_fixed_target_backward_attacker.md)
found a stronger early attacker in seconds. This experiment tests **both sides
of the restricted game**, including the opponent's private continuation choice.

## Frozen game

- VM 58333403; production root `artifacts/showdown_2v5_meta_20261031`.
- P1 round 4: `solves/p1_04/policy_02000`, originally 2,000 sampled CFR+ updates.
- Exactly its six continuation columns: self-play, CALL, and frozen
  `d1_p1_00` through `d1_p1_03`. No new rollouts or columns.
- P1's suffix remains the original frozen neural baseline after four claims.
- P2 controls both its early decisions and its private menu choice after four
  claims. It does not observe P1's hand.
- Output: `inner_backward_20261102/full`.

The original production queue is safely paused during the test. Its checkpoint,
policies, continuation data, and algorithm are not modified by the diagnostic.

## Solver

1. Compute exact best responses to a given early behavioral policy and menu
   policy, separately for each seat. Integrate the hidden hand before taking a
   maximum, at early decisions **and** at the continuation choice.
2. Seed P1 with its current round-4 policy, and P2 with the exact response to it.
3. Use simultaneous fictitious play: each player responds to the opponent's
   average, then add those responses to the averages. Thirty rounds initially.
4. Average in realization space: weight every local distribution by that
   strategy's own probability of reaching the information set. This is what
   makes the behavioral average equivalent to mixing complete strategies.
5. Recompute both best responses to obtain a lower and upper bound on the
   restricted game's P1 win value. Their difference is an optimization gap.

The bounds are exact up to numerical precision **for the saved estimated leaf
matrices**. They are not a confidence interval or full-game exploitability.
No neural approximation or new Monte Carlo enters the inner loop.

The existing CFR target is evaluated against an exact menu-aware early response
on the same tables. Its original opponent/menu average was not published, so we
do not claim an exact two-sided gap for the old CFR checkpoint from that export.

## Efficiency and correctness

- Each parent probability distribution is computed once per backward pass;
  opponent reaches are propagated forward and values backward.
- Six compressed columns load once into host RAM. GPU batches stream contiguous
  leaf blocks; the full six-column set need not fit in GPU memory.
- Sweep public batch sizes 256, 512 and 2,048, checking identical objective values.
- Independent recursive calculations on an asymmetric small game verify both
  seats, both menu owners, and arbitrary private menu mixtures.
- Changing batch size leaves values and best-response actions unchanged in the
  small-game tests.
- Explicitly check that averaging pure strategies reproduces their mean
  realization probabilities, including continuation choices; test mixed seeding.
- Whole-game evaluation uses 1,048,576 fresh games against each policy's **own**
  receding D1, independently of the training table.

An initial attempt completed the candidate's full-menu response in 7.04 seconds,
then hit a PyTorch inference-mode mutation error before the averaging loop.
The wrapper was fixed and the isolated run restarted. No production result was
affected. The completed first response gave P1 a 32.6387% table expectation.

## First result: fictitious play is not a good immediate replacement

The 30-round warm-started fictitious-play experiment took 292.9 seconds for its
response/check loop. Its final restricted-game bounds were **11.1748% to
54.1559% P1 wins**, a **42.9810 percentage-point gap**. The lower bound is much
worse than the old CFR candidate's **32.6387%**. This is a negative result for
this short fictitious-play recipe; fast best responses do not by themselves
provide a fast equilibrium solver. We do not publish this policy as an upgrade.

After propagating parent reaches once per pass, the full-menu response batch
sweep gave 6.51s at256, 4.96s at512, and **4.25s at2,048**, with identical values.
Paired both-seat passes take about9.1s.

## Follow-up: full-tree CFR+

Use the same batched forward-reach/backward-value machinery for deterministic
CFR+ updates. At a traverser's decision, back up its current mixed policy rather
than a maximum, then update regrets for every action. Opponent action reach and
chance weights are included exactly. Clip after each complete per-seat pass;
information sets are unique across these batches, so no repeated-row clipping
issue arises. Alternate seats, and maintain a linearly weighted realization
average. Start from uniform zero regrets, using the same six existing columns.

Run50 full updates with backward-response gap checks at1,5,10,20,50. This is a
bounded diagnostic, not a production change. Additional tests verify that each
update's backed-up root value equals an independent evaluation of its pre-update
mixed strategy, and that exact CFR converges on the small asymmetric test game.

Then evaluate both the old candidate and new policy against their own
menu-aware backward responses on1,048,576 independent whole games. At the leaf,
the attacker privately commits to the selected frozen continuation; actual
playout replaces the estimated table. Also evaluate each policy against its own
fresh receding D1. These are different tests, both useful. Exported target tables
must reproduce the measured restricted-game bound before fresh replay begins.

Output: `inner_backward_20261102/exact_cfr`. Full updates take roughly9.4s.
The cold-start restricted gap falls from97.01pp at1 update to37.78pp at10,
13.70pp at20 and **3.4412pp at50**. At50 the P1 value bounds are
**31.2457% to34.6869%**. Solve plus gap checks takes526.9s (8.78min), excluding
initial column loading and fresh evaluations. This lower bound is still worse
than the existing candidate's32.6387%; it is not a demonstrated upgrade.

On1,048,576 fresh games against its own D1, the cold-start policy scores
**33.2383% [33.1740%,33.3026%]**, versus the existing candidate's
**33.6098% [33.5464%,33.6731%]**. The30-round fictitious-play average scores
**13.2783% [13.2233%,13.3332%]**. These results rule out claiming that either
bounded replacement recipe has already improved the production policy.

The independent full-menu replay is also negative for the cold-start candidate:

| P1 policy | Table prediction against its optimized early/menu attacker | Fresh full-game wins, 95% CI |
|---|---:|---:|
| Existing sampled-CFR round4 | 32.6387% | **32.8177% [32.7548%,32.8805%]** |
| 50 full-tree CFR+ updates, cold | 31.2457% | **31.7205% [31.6559%,31.7850%]** |

Paired change: **-1.0972pp [-1.1735,-1.0209]** over1,048,576 games. Playback
took27.44s for both policies combined, after loading and solving their attacks.
The table predicts stronger attacks than actual play achieves, particularly for
the cold-start policy (about0.475pp difference). Selection using noisy estimated
leaves is a plausible contributor; optimization-gap checks alone do not remove
the need for independent whole-game validation.

For a more direct production comparison, also continue the saved round-4
**regrets and current menu strategy** for20 full-tree updates, with no rescaling
and no new continuations. Reset the reported strategy average to a fresh linear
average over those20 updates; do not overwrite or extend the production
checkpoint. This distinguishes the cost of learning from scratch from whether
exact updates can improve an existing sampled solution. Output:
`inner_backward_20261102/warm_cfr`. The same fresh evaluation checks follow.

The first warm-load attempt stopped before updates because the legacy menu is
stored as`[history*hand,option]`, while this implementation uses
`[history,hand,option]`. Reshaping without changing entries fixed the loader.
An integration test checks every early policy row and menu probability against
the original `FourCFR` implementation after loading its regret layout.

![Fixed-table convergence](../../figures/showdown_inner_backward_20261102.png)

[Compact evidence](../../data/showdown_inner_backward_20261102.json).

## Scope

A frozen D1 continuation column can be reused indefinitely while early play
changes. A newly generated D1 against the changed full target is different:
its later choices may change because inferred hand ranges change. Thus this
experiment can reduce wasted work inside an outer iteration; it does not remove
the reason for expanding the continuation menu eventually.

Code: `scripts/showdown_inner_backward.py`,
`scripts/run_showdown_inner_backward.py`,
`tests/test_showdown_inner_backward.py`.
