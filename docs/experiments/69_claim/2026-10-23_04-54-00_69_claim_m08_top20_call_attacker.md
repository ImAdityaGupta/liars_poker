# 69 claims: top-20 selective P2 search against M08

**23 October 2026.** We widened the [top-ten first-reply attacker](2026-10-23_04-41-00_69_claim_m08_top10_attacker_call_vs_b_leaf.md) to the 20 P2 raises ranked highest by depth-one value. Its depth-two horizon values P2 calling P1's last claim exactly. The played attacker searches only at its first reply; at later P2 decisions it uses the same receding depth-one responder as before. The P1 target is M08's saved opening and first-response tables followed by B.

The search covered M08 opening claims 8–11, which carry **90.847%** of opening probability, and all **501** eligible `(opening claim, P2 hand)` states seen in the 131,072-game sample. An [audit](../../../artifacts/cfr69_m08_top20_call_20261023/full131072/search_audit.json) recomputed every state: **all 20 raises were actually searched in every state**. None was skipped by the 6,000-history prefetch cap. Top 20 selected **zero different first replies** from the saved top-ten table.

| P2 attacker | P1 win rate on the same 131,072 deals | Paired P1 change vs depth one |
| --- | ---: | ---: |
| Receding depth one | 48.8042% [48.5598%, 49.0486%] | — |
| Top ten, Call leaf | 48.5837% [48.3379%, 48.8295%] | −0.2205 pp [−0.3066, −0.1344] |
| Top 20, Call leaf | **48.5837%** [48.3379%, 48.8295%] | **−0.2205 pp** [−0.3066, −0.1344] |

The top-20 and top-ten policies were identical in these states, so their paired score difference is **exactly zero** on this evaluation, not merely statistically indistinguishable. The top-ten score also exactly reproduced the previous run, confirming the same deal and draw stream. Searching 20 choices took **72 seconds**; the full search and paired game evaluation took **141 seconds** on the 5090. This gives no reason to widen the same D1-ranked, Call-leaf first-reply search further for this target. It does not rule out gains from different candidate ranking, a different horizon, or searches at later P2 decisions.

The [evaluator](../../../scripts/evaluate_cfr69_m08_top20_call.py), [metrics](../../../artifacts/cfr69_m08_top20_call_20261023/full131072/metrics.json), and [choice table](../../../artifacts/cfr69_m08_top20_call_20261023/full131072/top20_first_choices.npy) are saved locally. The active third-decision M03 training job was paused for the benchmark and resumed afterward; the 5090 VM remains on. This is a selective attacker comparison, not a full depth-two best response or an exploitability bound.
