# P1 depth-two opening attacker against Q01 and Q02

## Question

Does looking one P1 decision beyond the ordinary receding depth-one attack expose more weakness in the saved P2 Q policies?

The tested P1 attacker searches **two P1 decisions only when choosing its opening claim**. It enumerates each opening claim, P2's possible first reply under Q, and P1's best first response. The first-response search uses the usual depth-one call horizon: after another P2 raise, it assumes P1 calls. During actual whole games, P1 instead uses the receding depth-one responder at every later decision. P2 uses Q's saved first-reply table, then blueprint B. Thus this is an attack on the playable Q policy, not an exact best response or a full-game depth-two responder.

The opening computation enumerated all 2,346 two-claim public histories and inferred B's replies at all 52,394 three-claim histories. It selected one opening claim for each of the 126 P1 hand types. It used Q's hand-dependent first reply and blocker-aware opponent reach. The native all-hand action scorer was checked against an independent float64 matrix scorer at three separated public histories; all action values agreed within `1e-7`.

## Paired whole-game results

Each row uses 65,536 compatible deals, with the same deal and random draws for the depth-one and depth-two opener. Lower P2 win rate means the P1 attacker is stronger. Intervals are normal-approximation 95% sampling intervals; the improvement interval uses paired game differences.

| P2 policy | D1 opening + receding D1 | D2 opening + receding D1 | P1 attack improvement, paired 95% CI | Opening hands changed |
| --- | ---: | ---: | ---: | ---: |
| Q01 | 48.410% [48.082, 48.738] | **46.890% [46.561, 47.219]** | **1.520 pp [1.221, 1.819]** | 55 / 126 |
| Q02 | 47.262% [46.931, 47.592] | **46.191% [45.856, 46.526]** | **1.070 pp [0.773, 1.368]** | 49 / 126 |

The opening search took 14.0 seconds for Q01 and 14.5 seconds for Q02 on the 5090. Paired game evaluation took 40.4 and 38.6 seconds. These times include neither model loading nor Python startup. The comparison script is [evaluate_cfr69_p2_root_d2_then_d1.py](../../../scripts/evaluate_cfr69_p2_root_d2_then_d1.py). Local results and opening arrays are in `artifacts/cfr69_p2_root_d2_20261024/{q01,q02}/`.

## Interpretation

The extra opening lookahead finds a real, inexpensive improvement over an otherwise identical depth-one attacker. It does not settle the Q01-versus-Q02 comparison. The previously exported restricted-game attacker, which optimizes **both** P1's opening and first response before following frozen D1(Q01), scored **41.779% P2 wins against Q01** and **46.968% against Q02** on separate 65,536-game evaluations ([cross-attack report](2026-10-24_01-19-20_69_claim_q01_q02_high_precision_and_cross_attack.md)). Against Q01 that earlier attack is much stronger than changing the opening alone. Its advantage points toward joint early-decision optimization as the more important missing part; the root D2 search is a cheap supplement rather than a replacement.

The D2 opening model's call horizon differs from its later receding D1 play. Its whole-game gains are therefore empirical, not guaranteed by the root maximization. Nor is this a depth-two search at every P1 decision. The paused Q02 full D1 continuation-column job was left paused; Q03 training was not restarted. The VM remains running.
