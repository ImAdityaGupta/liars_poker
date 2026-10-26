# M08 with a guarded Call-horizon solve at later P1 decisions

**23 October 2026.** This experiment keeps M08's saved P1 opening and first-response tables. At P1's third and every later decision, it solves a local two-action-layer zero-sum game: P1 can Call or make any legal raise, P2 can Call or make any legal reply, and after a P2 raise the local payoff assumes P1 Calls. The played policy then continues to the next real decision and solves again. The Call assumption is only the local optimization horizon; whole-game evaluation plays the actual rules.

## Local optimization

The LP chooses one P1 action distribution per P1 hand at the current public history. For every P2 hand and every P1 raise, P2 may choose its most damaging legal reply. The payoff for either player Calling is computed exactly from the two hands and the final claim. The objective maximizes P1's value averaged over the **counterfactual** hand-pair reach at that history. Earlier P1 actions use M08 or previously resolved rows; P2 actions are excluded from this reach, so the solver retains support for P2 hands regardless of how an evaluation opponent reached the history.

The guard requires the LP's value against P2's best local reply to be at least the value of **B's response at that same history, under the same Call horizon**, separately for each P2 hand with positive counterfactual reach. This protects the truncated local objective relative to B, subject to numerical error. It does **not** guarantee a whole-game improvement over M08+B: the real continuation after a P2 raise, and all later changes to P1's play, can change the value. M08+B is also not the guard reference at the later node; B is.

The solver starts with P2 Call and P2's best reply to B, then adds any missing replies that defeat the current LP solution. It stops when all legal replies have been checked. This is the same finite LP as the full formulation but typically uses fewer constraints. A numerical solver failure falls back to the full LP for short late games, then to B's local row if neither LP yields an audited solution. The number of such fallbacks is recorded per root.

## Evaluation design

The P1 comparison is M08 opening + M08 first response + B thereafter versus those same first two tables + the receding Call-horizon LP thereafter. Deals, opening random draws, and all subsequent action random draws are paired. Opponents are B, J, and the **frozen depth-one responder to M08+B**. That responder is a fixed policy for comparison, not a freshly computed best response to the new policy; none of these three tests is a full-game exploitability bound.

| Opponent | M08+B P1 win, 128 games | Call-LP P1 win, 128 games | Paired gain in percentage points, 95% CI |
| --- | ---: | ---: | ---: |
| B | 46.6620% | 46.9430% | +0.2810 [-0.0269, +0.5889] |
| J | 50.9380% | 51.0968% | +0.1588 [-0.5261, +0.8437] |
| Frozen M08 depth one | 46.4165% | 46.6929% | +0.2765 [-0.1102, +0.6631] |

These pilot differences are small and their intervals include zero. The larger run below uses different sampled deals, so its unpaired win rates need not match the pilot's.

### Completed larger run

The run finished **1,024 paired deals per opponent**: 3,072 paired comparisons, or 6,144 individual whole-game plays across baseline and Call-LP. Percentages are P1's win rate, with a tie counted as half a win. The interval on the gain is the 95% interval for the **paired** per-deal difference.

| Opponent | M08+B P1 win | M08+Call-LP P1 win | Paired gain in percentage points, 95% CI |
| --- | ---: | ---: | ---: |
| B | 52.1530% | 52.3883% | +0.2354 [-0.0655, +0.5363] |
| J | 53.9678% | 54.1555% | +0.1877 [-0.0506, +0.4259] |
| Frozen M08 depth one | 49.8314% | 50.3216% | **+0.4902 [+0.1148, +0.8656]** |

All three point estimates favor Call-LP. Only the paired improvement against the **frozen** M08 depth-one responder excludes zero at this sample size. Because that opponent was built against M08+B, this result does not establish a lower depth-one exploitability for the Call-LP policy. A fresh responder to Call-LP is the crucial next evaluation.

The **49.8314% baseline** in this small run is a noisy absolute estimate. Earlier, M08+B scored **48.7003% against its own fresh depth-one responder on 65,536 games** in the [fixed-menu coverage evaluation](2026-10-22_17-20-00_69_claim_fixed_menu_third_decision_coverage.md), and **48.8042% on 131,072 games** in the [selective-attacker comparison](2026-10-23_04-41-00_69_claim_m08_top10_attacker_call_vs_b_leaf.md). Both are inside this run's wide individual baseline interval of **[47.0723%, 52.5904%]**. The new 1,024-deal sample also gave higher absolute M08+B results against B and J than their earlier large evaluations. The relevant evidence from this run is the *paired difference on the same deals*, not that M08+B suddenly became a 49.8% policy against its depth-one responder.

The evaluator solved **1,842 distinct later-decision public histories**. Its final resumed process reported **1,068 seconds** in LPs and **1,125 seconds** overall; these process counters exclude rows loaded from earlier runs. Summing the per-root timings saved for all 1,842 rows gives **2,140 seconds** of LP solving across the whole experiment. Of the 1,842 rows, 121 were forced Calls, two used the full LP after a cutting-plane solver failure, and four fell back to B's row after solver failure. No completed row breached the per-hand truncated-game guard by more than `1e-6` in its recorded audit. The solved rows are cached and reusable, but this table is only coverage for histories reached in this evaluation; unseen histories would still need an on-demand solve.

## Implementation and artifacts

- [Local LP and cutting-plane solver](../../../scripts/solve_cfr69_call_horizon_lp.py)
- [Whole-game evaluator and saved public-root rows](../../../scripts/evaluate_cfr69_m08_call_horizon.py)
- [Small-game LP equivalence test](../../../tests/test_cfr69_call_horizon_lp.py)
- [Larger-run metrics](../../../artifacts/cfr69_m08_call_lp_20261023/eval1024/metrics.json), [saved public-root rows](../../../artifacts/cfr69_m08_call_lp_20261023/eval1024/rows.npz), and [root audit](../../../artifacts/cfr69_m08_call_lp_20261023/eval1024/root_records.json) were copied from 5090 instance `55757575` to the laptop. The run uses seed `20261023` and batch size `128`.
