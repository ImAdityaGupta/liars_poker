# 69 claims: guarded first-response iteration 2 and larger paired evaluation

**20 October 2026, Vast RTX 5090 instance 55757575.** The unbounded guarded
first-response worker remains active. At 16:08 UTC it was collecting R2's
continuation-value column, with 21 of 100 roots reported complete. This note
records a separate read-only rescore of the completed baseline, iteration 1,
and iteration 2 policies. The source run is
`artifacts/cfr69_guarded_first_response_v2_20261020/`; the rescore is
`artifacts/cfr69_guarded_rescore_20261020_1550/` on the VM.

## What the guard-entry statistic means

The local CFR+ game gives a *virtual* P2 an enter/opt-out choice before P1's
resolved response. Opting out pays P2 its finite-menu best value against B's
response at that root. A low virtual enter probability is consistent with the
saved P1 response making play less attractive to P2 than this reference. It is
not the fraction of real games using the response: real P2 has no opt-out
action, and every selected-root game uses the saved P1 policy. The mean also
averages roots and P2 hands without real-game reach weights.

Iteration 1's mean virtual entry was 0.000465; iteration 2's was 0.000419.
Auditing the saved policies against their respective finite menus gives a
counterfactual-weighted mean P2 enter-minus-opt-out payoff of **-0.0527** for
iteration 1 and **-0.0532** for iteration 2. For iteration 2, 207 of 12,600
root/P2-hand checks exceeded the opt-out payoff by more than `1e-5`; the
largest excess was 0.000526. These are estimated finite-menu checks, not a
formal guarantee against omitted P2 strategies or Monte Carlo value errors.

## How much iteration 2 changed P1

Adding the fresh R1 continuation option to B, J, always-call, and R0 changed
the saved P1 response by mean total-variation distance **0.0785** over the
12,600 root/P1-hand rows. Under actual root and hand reach against fixed B,
the mean TV conditional on entering the 100-root panel is **0.0855**; against
J it is **0.0825**. The aggregate P1 call probability increased by only
0.119 percentage points per game against B and 0.102 points against J.
Thus iteration 2 made real response changes, especially in some early roots,
but these were much smaller than the first iteration's mean TV of 0.3306
from B (an unweighted root/hand comparison). The two TV measures have
different weighting and should not be treated as a direct ratio.

## Higher-precision whole-game scores

Each policy was scored on **64 replicates of 16,384 games**, or 1,048,576
sampled games. P22 was the opening for all policies; P1 uses B after the
selected first response. Each policy faced its own freshly built full-game
depth-one P2 responder. The evaluator reused the same deal and random seeds
across policies, so comparisons use paired replicate means. Terminal calls
are averaged analytically in these rollouts. The intervals below describe
game-sampling error conditional on these approximate responders.

| P1 policy | P1 win rate against its own corrected responder | Individual approximate 95% CI | Paired P1 change vs P00, approximate 95% CI |
| --- | ---: | ---: | ---: |
| P00: P22 then B | **45.9225%** | [45.8632%, 45.9818%] | reference |
| P01: first guarded response | 44.6756% | [44.5992%, 44.7520%] | **−1.2469 pp** [−1.3096, −1.1843] |
| P02: second guarded response | 44.5588% | [44.4844%, 44.6331%] | **−1.3637 pp** [−1.4325, −1.2950] |

**Correction (21 October):** the batched responder's lookahead bypassed the
saved P1 response tables, so the originally published P01/P02 own-responder
scores and paired gains are withdrawn. The table above uses fresh corrected
responders, each evaluated on 64 × 16,384 games. The P00: P22-then-B score has
no response-table overlay and was unaffected. See the [complete corrected
comparison](2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md).

The separate scorer initially retained the previous responder object while
starting P02 and was killed by the VM container's memory limit. P00 and P01
scores had been saved. The script now releases that object after each policy;
it resumed using the saved scores and completed P02. The main worker was not
stopped and continued collecting R2 values throughout.

## Why these values cost more than blueprint traversals

A blueprint-training iteration samples thousands of traversals and limits
sampled traverser actions; it does not materialize every conditional
post-response hand-pair value. This experiment enumerates **75,772,850**
supported raised-leaf/hand-pair entries across the selected panel and runs
**eight** continuations per entry, about **606 million** row continuations
for each new P2 option. R1 or R2 replans with depth-one lookahead at later P2
decisions. A fresh `(history, P2 hand)` choice evaluates legal actions against
P1's range and may query B at many candidate follow-up histories. There is
no nested CFR solve inside these rollouts. The 100 guarded CFR+ solves take
about 75–80 seconds together; new responder value collection takes roughly
two hours. The million-game scores took about 4–5 minutes per policy while
sharing the 5090 with the main worker.

The scorer is [rescore_cfr69_guarded_policies.py](../../../scripts/rescore_cfr69_guarded_policies.py),
the policy-change check is [compare_cfr69_guarded_response_iterations.py](../../../scripts/compare_cfr69_guarded_response_iterations.py),
and the finite-menu check is [audit_cfr69_guarded_values.py](../../../scripts/audit_cfr69_guarded_values.py).
