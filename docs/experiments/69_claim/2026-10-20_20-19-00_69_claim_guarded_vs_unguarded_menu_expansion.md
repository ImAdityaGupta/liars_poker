# 69 claims: guarded versus unguarded solving after a new responder

**20 October 2026; RTX 5090 instance 55757575.** This is the direct follow-up to the [guard-objective test](2026-10-20_19-15-00_69_claim_guard_objective_test.md). The original P04 meta run remains paused and intact; the VM remains running. This experiment generated one new opponent option against the improved LP policy, solved two policies from the *same* enlarged value table, and evaluated both in complete games.

## What was held fixed

P1 opens with P22. At one of the same 100 selected first-response public roots, P1 uses the table being tested; outside that panel and after this decision, P1 uses B. The seven existing leaf options were `B`, `J`, always-call, and `R0`–`R3`. A fresh depth-one P2 responder to the **existing LP policy** supplied an eighth option, called `R5` in the sidecar files. `R5` is a name for this new option, **not** a responder to a source-run P05. At the leaf it replans for P2's first remaining decision and follows B thereafter, matching the cheap first-only option used for R3. Its continuation values were collected for all 100 roots with eight rollouts per supported leaf/hand pair. The same saved `R5` column was used in both new solves. The original P04 and existing LP policies were retained as controls.

Each root was solved as a finite-menu LP. P2 can select a continuation option separately after each P1 action and for each P2 hand. Both LPs maximize the chance-weighted entered-game value for P1. The **guarded** LP additionally bounds P2's entered value for *each P2 hand* by its estimated value against B's response, recomputed using the enlarged eight-option menu (tolerance `1e-6`). The **unguarded** LP omits those per-hand inequalities. There is no virtual opt-out action in either objective. These are exact numerical LP solves on estimated, finite-menu values, not exact solves of the 69-claim game.

## What the three solves mean

All three methods choose P1's action probabilities at a selected first-response root. Their P2 continuation values come from a finite menu, so any protection is relative to that menu and its estimated values.

| Method | What P2 can do in the local solve | What P1 optimizes |
| --- | --- | --- |
| Original **root gadget** (P04) | For each P2 hand, take a virtual B-reference opt-out payoff or enter and choose from the continuation menu. | The worst value including that virtual opt-out, using CFR+. Once P2 prefers opt-out, further gains inside the entered game may not change the objective. |
| **Guarded LP** | Choose a menu continuation after seeing P1's action; there is no virtual opt-out. | Maximize worst entered-game P1 value, subject to a separate constraint for every P2 hand: P2's entered value cannot exceed its B-reference value on the same table. |
| **Unguarded LP** | Choose a menu continuation after seeing P1's action; there is no virtual opt-out. | Maximize the same worst entered-game P1 value without the per-hand B-reference constraints. |

The gadget and guarded LP both use B-reference values, but they have different objectives. The LP explicitly rewards better play in the entered game after its constraints are met. The unguarded LP can trade a large loss on one P2 hand for gains elsewhere. P04 also used the earlier seven-option menu; the two new LPs used the same enlarged eight-option menu. Their comparison isolates the effect of the guard more directly than a comparison with P04 does.

Here, **guarded** refers to that local, estimated per-hand bound. It does not guarantee that the complete P1 policy beats fixed B in whole games: the table covers only selected roots, the continuation menu is finite, and nonterminal leaf values come from sampled rollouts.

The fresh option took about 25 minutes including the one-root smoke test and CPU contention with the LP shards. Summed CPU time for the 100 guarded LPs was 2,435 seconds; for the unguarded LPs it was 4,464 seconds. Eight shards overlapped solving with value collection. One unguarded root took much longer than typical but completed under the original solver. All 100 root pairs were saved without solver errors. A separate numerical-method pilot was stopped once that root completed; it did not enter these results.

## Local solve and held-out check

| Measure over 100 roots | Guarded update | Unguarded update |
| --- | ---: | ---: |
| Mean total-variation distance from existing LP, per P1 hand row | 0.0274 | 0.4874 |
| Mean gain in entered P1 payoff on the eight-option table, unweighted by root reach | +0.00016 | +0.23980 |
| Root/P2-hand checks exceeding the B-reference bound by `1e-5` on that table | 0 | 1,736 |
| Largest P2 excess over B reference | about `1e-6` | 0.9601 payoff |

The size of the unguarded in-table gain does not translate directly to game win rate. Its objective can gain on common P2 hands by losing badly on other hands; P2 chooses which raise brings a hand to a root. Under exact first-response reach against fixed B, the existing LP calls in 31.79% of all games, the guarded update in 31.82%, and the unguarded update in **58.71%**. Against J, the corresponding call masses are 31.66%, 31.69%, and **57.43%**.

An unused `R4` first-only option from the paused source run was available for 26 roots. Recomputing the B-reference value after adding R4 gives the following checks. R4 was generated against P04, so it is a held-out continuation, not a policy-specific best response to the new candidates.

| P1 policy | Guard checks over B reference exceeding `1e-5` | Largest P2 excess |
| --- | ---: | ---: |
| P04 | 45 | 0.00209 |
| Existing LP | 139 | 0.01890 |
| New guarded LP | 87 | 0.02027 |
| New unguarded LP | **738** | **0.82991** |

The guarded LP satisfies its training-table inequalities, but R4 still finds violations. Thus even the guarded result is not formally safe against omitted strategies or leaf-value error. The unguarded violations are much larger.

## Paired whole-game results

Each policy faced its **own** fresh full-game depth-one P2 responder on 64 replicates of 16,384 games (1,048,576 games). Fixed J and B each used 16 replicates of 8,192 games (131,072 games per policy). Within each opponent test the deals and random streams were matched. The table reports **P1 win rate**; higher is better. Paired intervals below describe game-sampling uncertainty conditional on these opponent policies.

| P1 policy | P1 win vs own fresh depth-one | P1 win vs J | P1 win vs B |
| --- | ---: | ---: | ---: |
| P04 root gadget | **44.3954%** [44.3238, 44.4669] | 51.7604% | 48.7233% |
| Existing guarded LP, seven options | **42.3363%** [42.2601, 42.4125] | **52.2830%** | 49.2105% |
| New guarded LP, eight options | Withdrawn; corrected rescore pending | 52.2825% | **49.2288%** |
| New unguarded LP, eight options | **30.9918%** [30.9086, 31.0750] | 48.9645% | 46.3153% |

**Correction (21 October):** the batched responder's lookahead bypassed saved P1 response rows at two-claim histories. The old depth-one results in this table are withdrawn; corrected P04, existing guarded LP, and unguarded LP scores are shown. Only the new eight-option guarded LP still needs corrected rescoring. Fixed J/B results are unaffected.

The unguarded policy lost 3.3185 points against J and 2.8952 points against B. Those fixed-opponent losses remain valid. Its corrected depth-one score is a much stronger attack: P1 wins 30.9918% [30.9086, 31.0750].

The earlier contrast between 46.3153% against B and 50.1605% against depth-one was an evaluator bug, not evidence that depth-one missed the weakness. The corrected responder exposes much greater vulnerability.

## What this says about the next iteration

Adding a fresh first-only responder to the guarded LP menu barely moved the policy or its fixed-opponent scores. Removing the per-hand guard changed the response toward calling and made ordinary fixed opponents much stronger. Its old claimed depth-one score gain is withdrawn; the corrected score shows that the current unguarded policy is **not** a useful replacement for the existing LP.

The next useful objective would keep an explicit budget on losses by P2 hand, perhaps allowing a measured amount of slack, and judge candidate policies against **B, J, and a fresh responder together**. A root-specific change should be retained only after paired whole-game validation. The large gap between depth-one and B on this policy also warrants a targeted stronger-responder test before using depth-one scores to select further policies. This run does not determine whether a softly guarded compromise exists.

Code: [new responder collector](../../../scripts/collect_cfr69_lp_responder_values.py), [paired LP solver](../../../scripts/solve_cfr69_guard_compare.py), [R4 audit](../../../scripts/audit_cfr69_guard_compare.py), [reach-weighted strategy analysis](../../../scripts/analyze_cfr69_guard_compare_strategy.py), [whole-game scorer](../../../scripts/evaluate_cfr69_guard_compare.py), and [batch/scalar responder check](../../../scripts/check_cfr69_guard_compare_responder.py). The laptop's ignored `artifacts/` directory contains the saved policy tables, columns, score files, replicate values, and logs. The full replay archive `artifacts/cfr69_guard_compare_replay_20261020.tgz` was copied in 23 verified chunks, reassembled with [the archive script](../../../scripts/assemble_cfr69_guard_compare_archive.py), checked against SHA-256 `e4bacaf17660dff87cc22eb8b1fd1abe1c60dc39f0afba17a26bb183e7b194d9`, and extracted locally. The extraction includes all 100 source B columns, 100 new R5 columns, and 100 guarded policy tables.
