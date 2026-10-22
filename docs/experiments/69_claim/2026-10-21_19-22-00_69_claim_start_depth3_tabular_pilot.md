# 69 claims: start-of-game tabular CFR+ pilot

## In one paragraph

We are testing whether a small online-style game solve can improve P1's first
two decisions. A table learns what P1 should open and how it should answer
P2's first raise. When both players have raised and the third claim has been
made, the solve stops; batched play-outs estimate the rest of the game's value
with P1 following B and P2 choosing B, J, or Call. The first tiny run made
P1 worse, likely because its table rows were updated after very few sampled
hands. A larger run also failed, including when rarely visited rows were
replaced by P22/B. This is a feasibility pilot, not a guarded resolver or an
improved policy.

**Started 21 October 2026.** The current 5090 pilot tests whether we can solve
the opening and first response together without a value network. The prior
guarded LP experiment was paused in place at P25, 69/100 roots; its VM remains
running. This pilot is separate and does not modify its artifacts.

## Game being solved

The local tree starts before P1's first claim. P1 chooses an opening claim;
P2 can call or raise; P1 can call or raise. Calls use the exact hand-pair
payoff. After three claims `(c,r,a)`, P2 selects one of three continuations
at its information set: B, J, or immediate call. For B/J, P1 uses B from
that point on and the payoff is estimated by batched suffix rollouts. P2's
choice is indexed by its own hand and public history, not P1's hand.

Chance samples the two private hands from the game's deal distribution. A
sparse external-sampling CFR+ style traversal updates the tabular regrets for
P1's two decisions and P2's first reply and continuation menu. Unvisited P1
opening hand rows use P22; unvisited P1 response rows use B. The output is a
playable sparse snapshot, with P1 following B after its first response.

This is an **unguarded pilot**. It tests cost, sampling, and policy quality
before adding root safety or a wider responder menu. The local solve does not
yet guarantee improvement over P22+B against any P2 hand or strategy.

## Implementation and checks

Code: [`scripts/run_cfr69_start_depth3_pilot.py`](../../../scripts/run_cfr69_start_depth3_pilot.py).
The variable three-claim GPU rollout was checked against the existing fixed
prefix rollout. A small sparse traversal test passes. Rollout leaf estimates
are cached by both private hands, all three claims, and continuation option.

The first 20-iteration run used 8 traversals per player per iteration and 4
rollout replicates. It took 21.9 s for 160 traversals per player, sampled
150,430 distinct leaves, and evaluated 401,028 rollout rows. This is fast
enough to test a larger traversal budget. It performed poorly in paired
whole-game tests:

| P2 fixed policy | P22+B P1 win | Pilot P1 win | Paired change |
| --- | ---: | ---: | ---: |
| B | 49.4827% | 45.0232% | −4.4595 pp [−4.8079, −4.1111] |
| J | 52.9505% | 46.6861% | −6.2644 pp [−6.5965, −5.9323] |

The pilot altered 41 of 126 opening hand rows after very few visits. That
makes sampling error a strong candidate explanation, but it is not yet proof.
The next run uses 100 iterations and 50 traversals per player per iteration,
with 4 rollout replicates. It evaluates the saved policy with minimum average
strategy visit thresholds 1, 5, and 20 on paired 65,536-game samples against
B and J. This isolates unstable sparse rows. A fresh depth-one responder is
needed if fixed-policy scores improve.

### Larger run: completed

Training took 461 s for 5,000 traversals per player. It sampled 5.14 million
distinct leaf keys, evaluated 13.61 million rollout rows, and touched 51,790
ordinary regret rows plus 45,495 P2-menu regret rows. The fixed-policy test
used 65,536 paired deals per opponent. **Every version was substantially worse
than P22+B.**

| Minimum visits before using a learned row | P1 win vs B | P1 win vs J |
| --- | ---: | ---: |
| P22+B baseline | 49.538% | 52.981% |
| 1 (all visited rows) | 37.757% | 36.551% |
| 5 | 40.944% | 40.255% |
| 20 | 43.648% | 43.710% |

The paired gain for the most conservative 20-visit policy is −5.890 pp vs B
(95% CI [−6.193, −5.587]) and −9.271 pp vs J
([−9.564, −8.978]). A separate 32,768-game component test shows that neither
decision table is sound on its own:

| P1 policy | P1 win vs B | P1 win vs J |
| --- | ---: | ---: |
| P22+B | 49.13% | 52.82% |
| Learned opening, B first response | 41.96% | 41.92% |
| P22 opening, learned first response | 44.05% | 45.63% |
| Both learned tables | 37.52% | 36.66% |

This experiment has **not** demonstrated a useful improved policy. The
opening row median had only 7 average-strategy visits after 1,000 traversals
per player. Even the full run's 5,000 traversals per player are spread across
many hand/history rows. For scale, an earlier 69-claim neural CFR+ screen
reported about 95 million roots across both seats and 8.286 billion sampled
own-claim edges after 120 minutes. The algorithms and edge counts are not
directly comparable, but this pilot had orders of magnitude less independent
root coverage and no neural sharing across similar rows.

The likely next test is a **small selected-root local solve**, with much more
sampling per information set and held-out payoff checks. The current failure
does not isolate sparse training from noisy frozen leaf values or an undertrained
P2 continuation menu. It also cannot establish that a properly resourced
tabular or online nested solve would fail.

Remote artifacts: `/root/liars_poker/artifacts/cfr69_start_depth3_pilot_20261021/`.
The larger run is in its `long/` subdirectory. It wrote per-iteration metrics,
policy snapshots every 20 iterations, and `fixed_evaluation.json`. The final
policy snapshot, metrics and fixed evaluation were copied to local
`artifacts/cfr69_start_depth3_pilot_20261021/`; the 82.8 MB response table's
SHA-256 matched the remote copy. The 5090 remains running and the prior guarded
LP processes remain paused.

## Interpretation limits

This local menu omits a fresh depth-one responder and allows P2 to switch its
continuation per leaf. Four fixed rollout replicates per distinct leaf may be
too noisy for regret minimization. The current snapshot is also sparse; many
first-response histories receive few visits. Fixed B/J evaluation checks
whether the policy improves at all, but it does not measure exploitability.
