# 69 claims: scaling the start-of-game nested pilot

**21 October 2026.** This is a speed and value-model probe, not a new trained
policy. The prior guarded LP run remains paused and the 5090 remains running.

## Where the current 461-second pilot spent time

The 100-iteration, 10,000-traversal start-of-game pilot took 461.0 s. Summing
its per-iteration timers gives 194.3 s building Python branch trees, 154.6 s
inside GPU continuation rollout calls, and 112.1 s in backup, cache and other
work. It evaluated 13.61 million rollout rows for 5.14 million distinct leaves.
Most sampled leaves were new, so the large Python dictionary cache gave little
reuse. Changing only the rollout batch size will not fix its many small calls;
we must combine leaves from many traversals before evaluating them.

## Isolated 5090 throughput

Benchmark script: [`scripts/benchmark_cfr69_nested_scale.py`](../../../scripts/benchmark_cfr69_nested_scale.py).
The Q checkpoint is the D8M trainer's separate 81-input, 70-output, 256-wide
action-value MLP. Median warm GPU timings:

| Operation | Batch | Throughput |
| --- | ---: | ---: |
| D8M Q inference | 32,768 states | 144 million states/s |
| Batched B suffix rollout from three claims | 32,768 states | 1.18 million states/s |
| Dense 70-action regret update, aggregate then clip | 262,144 sampled rows | 683 million rows/s |

The update benchmark covers tensor aggregation and clipping only. The Q and
rollout inputs are synthetic (the rollout uses prefix `(0,1,2)`), so these are
component ceilings, **not** an end-to-end speedup. A model that directly
predicts continuation values could be far cheaper than repeated suffix policy
inference, but tree generation, legal actions, policy lookups, and accurate
sampling must also be batched. The full P1 first-response regret table has
`C(69,2) × 126 × 70 ≈ 20.7 million` float entries, about 83 MB; dense tabular
storage itself is affordable on this GPU.

## Can we reuse D8M Q as a leaf value?

Audit script: [`scripts/audit_cfr69_d8m_q_for_nested_leaves.py`](../../../scripts/audit_cfr69_d8m_q_for_nested_leaves.py).
We sampled 4,096 P22/B/B three-claim prefixes, conditioning each reply on a
raise to ensure a continuing leaf. For each, 32 suffix rollout replicates
estimated the B and J continuation values. We converted D8M Q's P2 action
values to a P1 leaf value by averaging under B's next-action probabilities
and negating. The prefixes include rare forced-raise histories, so this audit
is deliberately demanding and is not calibrated to natural reach.

| P2 continuation | Q bias (P1 payoff) | Q RMSE | Constant-mean RMSE | Correlation |
| --- | ---: | ---: | ---: | ---: |
| B | +0.215 | 0.719 | 0.746 | 0.400 |
| J | +0.180 | 0.773 | 0.740 | 0.201 |

The old Q is only a weak B-leaf predictor here and is worse than a constant
mean for J. It was trained on the D8M trainer's own action-return target, while
the playable blueprint is a saved average strategy and J is a different
opponent. It should not be substituted directly for these leaf values. Its
architecture could be used to initialize or design a new model.

## Proposed next implementation

Use the existing GPU traversal representation for large batches of sampled
deals, but replace neural regret lookup/fitting with indexed tabular regret and
average arrays for the first two P1 decisions and P2 menu. Within an iteration,
scatter-add sampled regret increments by information set, then clip once.
Score exact calls analytically and collect continuing leaves across the whole
batch before a GPU value pass. This directly removes the 194 s Python tree
build and much of the 112 s backup/cache overhead in the current pilot.

Train a continuation model on independent rollout labels with input
`(P1 hand, P2 hand, public three-claim history, continuation option)` and P1
signed return as target. A shared trunk with option-specific outputs or
option embeddings can predict B, J and each added frozen responder. Call stays
exact. Existing option labels remain valid when the **early** P1 table changes,
because P1 still follows frozen B after the depth limit; only the leaf reach
weights change. Adding a new frozen P2 strategy needs new labels/head but does
not force relabelling old B/J leaves. Changing P1's *post-cut* continuation
would change all targets and would require conditioning on that continuation or
new labels.

Direct predictions need held-out bias and decision checks: CFR+ can exploit
systematic value errors. A safer first use is as a baseline for selectively
sampled branches with inverse-inclusion residual corrections. If every branch
is rolled out anyway, subtracting and adding a network prediction at that
same branch gives no computational saving.

Machine-readable measurements are local under
`artifacts/cfr69_start_depth3_pilot_20261021/scale_benchmark.json` and
`q_leaf_audit.json`.
