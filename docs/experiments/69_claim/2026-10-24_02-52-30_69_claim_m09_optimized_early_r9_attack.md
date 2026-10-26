# M09 against optimized early P2 play and frozen R9

**24 October 2026, Europe/London.** This tests whether the ordinary receding depth-one evaluation understates M09's vulnerability because P2 chooses its first reply myopically.

## Policies and solve

The P1 target is final `solve_m09/snapshot_05000`: saved tabular opening and first-response probabilities, then B. R9 is the full receding P2 depth-one responder built against that exact snapshot for M10. Its complete 16-rollout continuation column covers all 52,394 three-claim public histories and 14,160 compatible hand pairs per history.

Hold M09 fixed. For every opening claim and P2 hand, evaluate P2's legal first replies. A P2 call and any immediate P1 call have exact payoffs. If P1 raises a third claim, use the saved R9 continuation value, weighted by M09's first-response probability and the compatible P1 hand range induced by M09's opening. Choose the best first reply for each P2 information set; play frozen receding R9 at every later P2 decision. Because the P1 target is fixed, this is a one-player backward maximization. CFR+ would converge to the same restricted-game choice but adds no strategic opponent updates to this audit.

The existing D1(M09) first reply is the control. The saved-column calculation predicted **51.098% P2 wins** for that control, close to the prior independent **51.126% [50.989, 51.263]** whole-game measurement. It predicted **51.375%** after optimizing the first reply. The optimized and original actions differ in 1,196 of 8,694 possible `(opening claim, P2 hand)` rows; this row count is unweighted and includes rare openings.

## Independent paired whole-game replay

Both P2 policies faced the same M09 on 524,288 compatible deals with matched random draws. P2 win rates and normal-approximation 95% game-sampling intervals are:

| P2 attacker | P2 win against M09 |
| --- | ---: |
| Ordinary receding D1(M09) | 51.044% [50.923, 51.165] |
| Optimized first reply, then frozen R9 | **51.298% [51.176, 51.419]** |

The **paired gain is 0.253 percentage points [0.181, 0.326]**. The saved-column prediction of +0.278 points agrees with the independent replay to within 0.025 points. The restricted-game calculation took about 20 seconds; the 524,288 paired-game replay took 187 seconds on the 5090. An initial 131,072-game replay gave +0.145 points with a wide interval, which motivated the larger replay.

This finds a real but **small** extra weakness in M09's first P2 reply relative to the ordinary depth-one attacker. The comparison is asymmetric with the recent B-side probe: at the three-claim cut P1 has **two** early decisions to reoptimize against B, whereas P2 has **one** early decision to reoptimize against M09. Furthermore, the B probe used frozen D1(Q01), not D1(B), so its 42.772% P2-win result cannot be described as B's score against optimized early play plus D1(B). M09 had already been trained against earlier depth-one P2 continuation options R1–R8, while R9 was built afterward; that may help explain its smaller early gap, but this audit alone does not establish the cause.

This remains a restricted attacker, not an exact whole-game best response. The R9 leaf values have 16 rollout replicates and the first-reply maximization can select positive noise. The fresh whole-game replay checks the selected policy's realized value, but its confidence interval covers game sampling only.

Code: [audit_cfr69_m09_early_p2_r9.py](../../../scripts/audit_cfr69_m09_early_p2_r9.py). Local policy arrays and metrics: `artifacts/cfr69_m09_r9_early_attack_20261024/highprecision/`. The Q03 column remains paused; no D1(B) column was started.
