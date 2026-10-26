# 69 claims: attacker leaf continuation cost pilot

**23 October 2026.** The third-decision meta run was paused at M03, 29/200 roots, while this pilot used the 5090. Its completed root records were preserved. The run was resumed after the pilot; the VM remains running.

## Question and method

The standard receding P2 depth-one search assumes P2 calls if P1 raises beyond its lookahead. The selective depth-two attacker makes the same assumption one P2 decision later. We scoped replacing that forced-call estimate with a continuation in which P1 follows B and P2 follows either B or its receding depth-one responder. These are sampled *leaf values*, not a new deployed attacker. Exact calls remain exact.

The [single-leaf benchmark](../../../scripts/benchmark_cfr69_attack_leaf_continuations.py) uses 256 chance-weighted legal hand pairs at one three-claim or five-claim history, with 4 and 16 rollout replicates. The [root benchmark](../../../scripts/benchmark_cfr69_attack_root_leaves.py) counts distinct five-claim leaves at one M08 opening infoset, then values a sample of 256 leaves across all compatible P1 hands at four replicates. The hand-pair sampling in the single-leaf benchmark does **not** condition on the complete public history, so its average payoff is not an attacker value. Both timing benchmarks use the existing batched continuation service. Search decisions would require weighting P1 hands by the correct posterior at every leaf.

## Measured cost on the 5090

At one M08 opening infoset (opening claim 8, P2 hand index 42), the call-leaf depth-two search considered the top two or top ten raises. The same ten-raise root was also passed through the architecture of the earlier 512-by-512 learned-value network with **fresh, untrained weights**; that measures only feature and forward-pass cost.

| Search width | Distinct continuation leaves | Sampled leaves | B value time, 4 rollouts | Receding D1 value time, 4 rollouts |
| --- | ---: | ---: | ---: | ---: |
| Top 2 | 934 | 256 | 0.528 s | 3.039 s |
| Top 10 | 2,450 | 256 | 0.499 s | 5.156 s |

The 256-leaf top-ten sample comprised 31,232 legal hand-pair queries and 124,440 sampled rollout rows; some final-claim calls were exact. Applying the sampled per-leaf times to all 2,450 leaves suggests roughly **5 seconds for B** or **50 seconds for receding D1** at this particular infoset, before accounting for reuse, batching changes, and different leaf-claim distributions. These are rough workload projections, not measurements of a complete attacker. A later five-claim leaf `(10,11,26,31,40)` was much cheaper; a three-claim leaf `(10,11,26)` also took under a second for 256 pairs. Leaf location matters.

Encoding all 2,450 leaves as `(P2 hand, public history)` took **0.020 s** and one untrained network forward pass took **0.095 s**. A learned continuation could therefore be fast at inference with this batching. We have **no trained M08-versus-B continuation model**: the earlier [learned-leaf experiment](2026-10-13_22-25-18_69_claim_depth1_frozen_continuation.md) trained against J with a different responder and gave no measured gain over its call-leaf control. The new timing says nothing about prediction error or whether the network would pick better actions. In that older implementation, complete learned-leaf search was much slower than its bare GPU forward pass, so end-to-end cost must be measured again after integration.

Separately, a matched 512-game M07 smoke with the existing **call-leaf** attacker took **14.2 s for top two** and **32.8 s for top ten**. It searched 490 versus 2,450 raises and changed 11 versus 21 cached opening choices relative to depth one. The sample is too small to assess attack quality; its top-ten achieved score was not better. The [attacker's completed 131,072-game study](2026-10-22_13-00-00_69_claim_selective_two_step_attacker_evaluation.md) still covers top two only.

## Decision

The cheapest meaningful next attacker test is a small matched set of opening infosets with **Call versus B-continuation** leaves, using the target P1 hand range and held-out whole-game outcomes. B rollouts are fast enough here that a new value network is not yet needed for this first quality test. Receding D1 continuation is substantially dearer but worth testing on the same limited set if B changes decisions or misses a vulnerability. Training a learned continuation should follow a frozen target and a curated action-selection validation set; raw inference speed alone does not justify using its estimates in search.

Small metric files are saved under [`artifacts/cfr69_attack_leaf_pilot_20261023`](../../../artifacts/cfr69_attack_leaf_pilot_20261023/) on the laptop. The resumed meta run remains at its existing [dashboard](http://127.0.0.1:18793/), which now displays P1-versus-B and P1-versus-J sampling intervals. Older fixed-opponent rounds use conservative intervals from the saved mean and game count; future rounds save empirical intervals from per-game returns.
