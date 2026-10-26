# Q01 and Q02: high-precision fresh responders and cross-attacks

**24 October 2026, Europe/London.** Q03's responder-column build was paused at **2,340/52,394 checkpointed histories**. The VM and [Q dashboard](http://127.0.0.1:18790/) remain running; the dashboard reports the column as paused. No M run was changed.

![Q01 and Q02 high-precision depth-one scores and frozen cross-attacks](../../figures/cfr69_q01_q02_high_precision_20261024.png)

## Evaluation

Every saved Q01 and Q02 first-reply snapshot, at CFR+ updates 200 through 2,000 in steps of 200, faced its **own newly constructed receding P1 depth-one responder**. Intermediate snapshots used 65,536 games each; update 2,000 used 524,288. Both rounds used the same deal/random seed, `20261124`, batch size 2,048, and the batched whole-game evaluator. P2 uses its saved first reply and follows B thereafter. The scorer integrates P2 CALL probability exactly, while sampling continuing raises. Intervals below cover game sampling conditional on each constructed attacker; they do not cover attacker strength or the 16-rollout training leaf estimates. Identical seeds make the runs comparable, but no paired-difference interval was computed.

The old Q01 65,536-game final number came from an earlier whole-game evaluator, while Q02's came from the batched evaluator. This run used one evaluator for both. A separate **524,288-game same-policy check** through the new cross-attack path reproduced Q01's final `p1_win = 0.5172235966` exactly.

| CFR+ updates | Q01 P2 win vs own fresh D1 | Q02 P2 win vs own fresh D1 | Games per snapshot |
| ---: | ---: | ---: | ---: |
| 200 | 48.049% | 47.021% | 65,536 |
| 400 | 48.215% | 47.139% | 65,536 |
| 600 | 48.294% | 47.088% | 65,536 |
| 800 | 48.223% | 47.185% | 65,536 |
| 1,000 | 48.289% | 47.140% | 65,536 |
| 1,200 | 48.278% | 47.263% | 65,536 |
| 1,400 | 48.284% | 47.348% | 65,536 |
| 1,600 | 48.257% | 47.343% | 65,536 |
| 1,800 | 48.128% | 47.382% | 65,536 |
| 2,000 | **48.278% [48.161, 48.394]** | **47.317% [47.200, 47.434]** | 524,288 |

The final Q02 score is **0.961 percentage points lower**. Q02 improves somewhat over its own updates, yet the gap exists at update 200 and remains at the end. More CFR+ updates within this Q02 restricted game did not remove it.

## Frozen cross-attacks

We froze the full receding depth-one P1 responder built against each final Q policy, then played it against **both** final P2 policies on 524,288 games with the same seed. The row is the P2 policy actually played; the column is the frozen P1 attacker source. Higher is better for P2.

| P2 defender | Frozen D1(Q01) | Frozen D1(Q02) |
| --- | ---: | ---: |
| **Q01** | 48.278% [48.161, 48.394] | 48.899% [48.781, 49.017] |
| **Q02** | 47.872% [47.757, 47.987] | 47.317% [47.200, 47.434] |

Q02 loses **0.406 points against D1(Q01)** relative to Q01. It loses an additional **0.555 points** when D1(Q02) replaces D1(Q01). Thus the regression involves both reduced defense against the previous full-game attacker and a new weakness found by the updated attacker. These are complete-game scores; Q02's *training* menu includes D1(Q01) only as a continuation choice after the three-claim cut, not that attacker's entire opening and first-response policy. This cross-test does not establish that Q02 failed to improve its exact restricted-game objective.

## Policy and attacker changes

The final first-reply tables differ meaningfully. Across all 8,694 `(opening claim, P2 hand)` rows, mean total-variation distance is **0.150**. At claims 8–11 it is **0.225**; those claims carry **81.3%** of D1(Q01)'s opening mass and **75.3%** of D1(Q02)'s opening mass. Weighting by actual compatible deals and D1(Q01)'s opening choices gives **0.189** reply-table variation; using D1(Q02)'s openings gives **0.202**. The two attackers choose different opening claims for **16 of 126** P1 hand types. Under D1(Q01)'s openings, Q02 calls the first P1 claim **31.42%** of the time, versus **33.05%** for Q01, averaging over compatible hands. These policy differences are large in places the attackers visit; the overall 0.961-point score change is not merely rounding of a near-identical table.

## Pure-B reference correction

The dashboard had used a 16,384-game pure-B P2-side estimate. The pinned D8M 42,752-iteration snapshot already had a historical **285,000-games-per-seat** evaluation: P1's depth-one responder won about **54.203%** against P2=B. To match the Q evaluator and seed exactly, we exported B's network first-reply probabilities to the Q table format and ran **524,288** more games. Its P2 win rate against its own fresh P1 depth-one responder is **45.818% [45.716, 45.919]**, or P1 win **54.182% [54.081, 54.284]**. This agrees with the larger historical result. The dashboard now uses the matched high-sample value and displays its sample count.

## Reading and next diagnostic

Adding a P1 continuation option changes the restricted game and its best P2 reply; it does not guarantee monotonic whole-game improvement. The Q02 solver had a new 16-rollout D1(Q01) column, while P1's opening and first response were re-solved and P2's later play remained B. The audit below independently scores that restricted game and checks its predictions in complete games.

The remaining targeted check is to compare higher-replicate values for Q02-selected actions at high-reach claims 8–11 with the 16-rollout training values. Q03 remains paused while we assess whether to change the opponent-menu construction.

## Regression audit: restricted game versus complete games

An independent scorer optimized P1's opening, first response, and private-hand continuation choice against each frozen P2 first-reply table, using the saved continuation values. These are **restricted-game predictions**, not whole-game win rates. Higher P2 win is better.

| P1 continuation options at the three-claim cut | Q01 P2 win | Q02 P2 win |
| --- | ---: | ---: |
| Original B, J, always-Call menu | 48.424% | 47.222% |
| Frozen D1(Q01) only | 41.471% | 46.850% |
| B, J, always-Call, frozen D1(Q01) | 41.470% | 46.810% |

The new responder column poses a dramatically different threat from the original menu. Q02 gains **5.34 points** against the expanded restricted-game best response, while giving up **1.20 points** against the original menu. Almost all of the new threat comes from D1(Q01) itself; the other options add little to its best-response value. The change is therefore a genuine trade in what the solve protects against. There is no monotonic guarantee for its fresh whole-game D1 score.

To check whether the D1 column was artificially optimistic, we exported the P1 opening and first-response actions selected by the **D1-only** restricted-game best response. We then played those actions in complete games, followed by the actual frozen D1(Q01) continuation at every later P1 decision. Each replay used 65,536 games on matched deals.

| P2 defender | Saved-leaf prediction | Independent whole-game replay, P2 win |
| --- | ---: | ---: |
| Q01 | 41.471% | **41.779% [41.469, 42.089]** |
| Q02 | 46.850% | **46.968% [46.642, 47.295]** |

The predictions and fresh rollouts agree to roughly **0.3 points**. That does not prove every leaf is accurate, but it rules out a multi-point sign, hand-order, or value-scale failure in the new column as the explanation for this result. In particular, the ordinary full D1(Q01) attacker scores 48.278% against Q01; changing only its first two decisions to the restricted-game choices reduces Q01 to 41.779%. The new column exposed a serious early-move weakness in the old attacker. Q02 learned to defend against that revised attacker, but worsened against the original menu and its own fresh D1 attacker.

The optimized Q-column responder and the evaluation responder also chose identical actions for all 126 P1 hands at nine representative legal two- and four-claim histories; the saved Q01 first-reply substitution matched exactly. This checks the fast responder path on those histories, not every history. The same-policy cross-evaluation reproduced Q01's own score exactly. **We have not found an implementation error in these audited paths.** The remaining concern is whether the menu and early-move optimization target the desired whole-game metric; targeted held-out leaf checks could still find smaller local errors.

The audit scripts are [`audit_cfr69_q_responder_equivalence.py`](../../../scripts/audit_cfr69_q_responder_equivalence.py), [`audit_cfr69_q_restricted_value.py`](../../../scripts/audit_cfr69_q_restricted_value.py), and [`audit_cfr69_q_d1_leaf_policy.py`](../../../scripts/audit_cfr69_q_d1_leaf_policy.py). The five JSON outputs are copied to `artifacts/cfr69_q01_q02_compare_20261024/` on the laptop. Q03 remains paused.

## Q01 checkpoints against one fixed continuation attacker

For each saved Q01 first-reply table at updates 200–2,000, we optimized P1's opening and first response against that table using the saved D1(Q01-final) continuation values. In whole-game replay, P1 then used the same frozen D1(Q01-final) responder at later decisions. This measures each checkpoint against a **fixed continuation attacker whose early play is recomputed for that checkpoint**. It is not a fresh D1 responder or an exploitability estimate for each checkpoint.

![Q01 checkpoints against optimized early play plus fixed D1(Q01-final) continuation](../../figures/cfr69_q01_frozen_d1_early_curve_20261024.png)

| CFR+ updates | Whole-game P2 win [95% CI] | Saved-leaf prediction | Games |
| ---: | ---: | ---: | ---: |
| 200 | 42.500% [42.188, 42.811] | 42.025% | 65,536 |
| 400 | 42.036% [41.725, 42.346] | 41.802% | 65,536 |
| 600 | 41.896% [41.586, 42.205] | 41.712% | 65,536 |
| 800 | 41.995% [41.684, 42.305] | 41.681% | 65,536 |
| 1,000 | 42.011% [41.701, 42.322] | 41.634% | 65,536 |
| 1,200 | 41.945% [41.634, 42.255] | 41.564% | 65,536 |
| 1,400 | 41.956% [41.646, 42.266] | 41.535% | 65,536 |
| 1,600 | 41.887% [41.576, 42.198] | 41.509% | 65,536 |
| 1,800 | 41.925% [41.614, 42.236] | 41.491% | 65,536 |
| 2,000 | **41.788% [41.679, 41.898]** | 41.471% | 524,288 |

The replay is mostly flat from update 400 onward, within the game-sampling uncertainty. The saved-leaf prediction declines smoothly, but it is about 0.2–0.5 points below replay. The defender's last checkpoint used 524,288 games; its first 65,536 games reproduced the earlier **41.779%** result exactly. The frozen D1 continuation was constructed against update 2,000, so these results should not be read as a fair comparison of each checkpoint's resistance to its own best attacker. A separate fresh continuation column for every snapshot would be much more expensive and was not built.

The full replay metrics and exported early policies are in `artifacts/cfr69_q01_q02_compare_20261024/q01_frozen_d1_early_curve_20261024/` on the laptop. The VM source is `artifacts/cfr69_p2_nested_meta_20261023/q01_frozen_d1_early_curve_20261024/`. The reproducible launcher is [`run_cfr69_q01_frozen_d1_curve.sh`](../../../scripts/run_cfr69_q01_frozen_d1_curve.sh), and the figure generator is [`plot_cfr69_q01_frozen_d1_curve.py`](../../../scripts/plot_cfr69_q01_frozen_d1_curve.py).

## Files

- VM source results: `artifacts/cfr69_p2_nested_meta_20261023/evaluation_q{01,02}/checkpoint_curve/`, `cross_attack_q01_q02_20261024/`, and `evaluation_pure_b_highprecision/`.
- Laptop metrics and copied policy tables: `artifacts/cfr69_q01_q02_compare_20261024/`.
- Evaluator and launcher: [`evaluate_cfr69_p2_fresh_p1_d1.py`](../../../scripts/evaluate_cfr69_p2_fresh_p1_d1.py), [`start_cfr69_p2_high_precision_curve.sh`](../../../scripts/start_cfr69_p2_high_precision_curve.sh), [`start_cfr69_p2_cross_attacks.sh`](../../../scripts/start_cfr69_p2_cross_attacks.sh).
- Figure generator: [`plot_cfr69_q_highprecision.py`](../../../scripts/plot_cfr69_q_highprecision.py).
