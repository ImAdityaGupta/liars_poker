# 69 claims: selective two-step P2 attacker evaluation

**22 October 2026.** This experiment evaluates, without changing their saved policies, four P1 targets: pure B, P22 followed by B, M02's matched opening and first response followed by B, and M07's matched opening and first response followed by B. It runs on the 5090 after the M08 training launcher exits. The evaluation script is [`evaluate_cfr69_selective_two_step.py`](../../../scripts/evaluate_cfr69_selective_two_step.py); the waiting launcher is [`start_cfr69_selective_two_step_eval.sh`](../../../scripts/start_cfr69_selective_two_step_eval.sh).

## Attacker and comparison

The control is a fresh receding depth-one P2 responder to each complete P1 target. The new attacker uses that same responder at all P2 decisions except the **first reply to P1's opening**. At this first decision, it ranks P2 raises using the depth-one counterfactual action values, then looks through P1's reply and one further optimized P2 decision for the best two raises. Call and the original depth-one choice remain available. It adopts a searched raise only when the computed two-step value exceeds the depth-one best value. The P1 policy used for those counterfactual replies is the actual target's opening and first response, then B. P2's hidden hand is fixed throughout the search; possible P1 hands are weighted by the exact opening posterior. A branch with under 0.5% of the current counterfactual mass may be pruned during the deeper search.

Both attackers play the same sampled deals and use the same random draws for P1 and subsequent play, so the main statistic is the **paired change in P1 win rate**. The stronger attacker should make this change negative. The search applies at opening claims with at least 2% exact marginal reach under **any** of the four targets, a fixed common claim set; other opening claims retain depth one. The measured coverage is saved for every target. The initial full run requests 16 replicates of 8,192 games per target. CIs use replicate variation and therefore describe game sampling, conditional on the built attacker. This is a bounded two-step attacker, not a full depth-two best response or an exploitability certificate.

The key cost difference from training is that this evaluation computes a two-step choice only for `(opening claim, P2 hand)` states actually reached in sampled games and caches that choice. It does not estimate a new payoff column for every three-claim leaf and hand pair. The chosen opening replies are saved in `two_step_first_choices.npy` and can be reused if the game sample is extended. The ordinary depth-one responder still replans at every later P2 decision.

## Validation and live state

A two-replicate, 16-game no-change smoke with deeper search disabled gave **exactly identical paired outcomes**. A one-game real M07 pilot evaluated two candidate raises and completed its measured play/search work in about one second after model loading. A 32-game M07 pilot covered 29 new P2 opening decision states, searched 58 raises, and changed two decisions. Its paired P1 change was -2.97 percentage points with a wide 95% interval [-8.78, +2.85] points; it verifies execution, not attacker quality. The common selected opening-claim set in this pilot was claims 0–11, covering 99.2% of pure-B openings, 93.9% of P22, 97.7% of M02, and 92.3% of M07.

The full evaluation waited for the final M08 evaluation file and for the M08 launcher session to exit, so it did not compete with training. Outputs and progress are under `artifacts/cfr69_selective_two_step_20261022/{pure_b,p22_b,m02,m07}/` on both the 5090 and laptop. The four result files were copied and SHA-256 checked against the VM originals. The launcher exited after M07; no evaluator is still running.

## Completed whole-game evaluation

Each row uses 16 independent replicates of 8,192 games, or **131,072 games per policy**, with the same deals and random streams for the two attackers. Percentages are P1 wins; lower means a stronger P2 attack. The last column is a **paired difference**, two-step minus D1, in percentage points.

| P1 policy | Fresh D1 | Selective two-step | Paired change (95% interval) | Opening mass eligible for two-step | Changed P2 opening choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure B | 45.649% | **45.255%** | **−0.394** [−0.485, −0.302] | 99.2% | 287 / 1,485 |
| P22 then B | 45.843% | **45.528%** | **−0.315** [−0.448, −0.183] | 93.9% | 269 / 1,473 |
| M02 | 46.994% | **46.574%** | **−0.420** [−0.577, −0.262] | 97.7% | 304 / 1,481 |
| M07 | 48.792% | **48.587%** | **−0.205** [−0.245, −0.166] | 92.3% | 85 / 1,342 |

The new attacker finds more P2 value against **all four** saved P1 policies. Its additional gain is smallest against M07. M07 remains the strongest of these four under this attacker: its P1 win rate is 2.013 points above M02 on the matched replicate streams, paired 95% interval [1.711, 2.314] points. The D1 scores agree with the earlier, independently sampled D1 evaluations within their sampling precision.

This result does **not** establish that M07's pair-heavy opening is a Nash opening. The search only deepens P2's first decision, only the two raises ranked highest by D1, and only claims 0–11; M07's coverage is 92.3%. It still leaves the P1 B suffix in place. Thus it does not directly test how the opening would change if P1 could play better later, nor does it rule out a deeper attack through a P2 raise that looked weak to D1. The measured attack is nevertheless an independent whole-game policy test: its P2 choices are built from the target P1 policy and its scores come from fresh sampled play, not the training leaf table.

The saved [Pure B](../../../artifacts/cfr69_selective_two_step_20261022/pure_b/metrics.json), [P22+B](../../../artifacts/cfr69_selective_two_step_20261022/p22_b/metrics.json), [M02](../../../artifacts/cfr69_selective_two_step_20261022/m02/metrics.json), and [M07](../../../artifacts/cfr69_selective_two_step_20261022/m07/metrics.json) metrics include replicate payoffs, exact selected-claim coverage, attacker settings, and choice counts. Each corresponding directory also stores the selected opening choices and a progress record.
