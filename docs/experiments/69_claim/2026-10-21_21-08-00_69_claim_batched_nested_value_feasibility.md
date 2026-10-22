# 69 claims: batched nested-solve feasibility

**21 October 2026.** The guarded LP run stayed paused. These are isolated
throughput and leaf-prediction tests on the existing 5090, not a trained
replacement policy.

## Continuation values for multiple opponent options

[`train_cfr69_nested_leaf_values.py`](../../../scripts/train_cfr69_nested_leaf_values.py)
trains one 81-input, 256-wide, two-output MLP to predict P1's signed payoff
after a public three-claim history when P1 follows B and P2 thereafter follows
either B or J. The input includes both private hands and the public history;
the network estimates a per-deal payoff, while a playable P1 decision must
still average over possible P2 hands. The immediate-call value is exact and
has no network head.

Leaves are sampled from P22 openings, with B conditional raises plus some
uniformly chosen legal P2/P1 raises for branch coverage. Targets are independent
batched suffix rollouts. All three scale runs use the same 4,096-leaf validation
set, each labelled with 64 rollout replicates per opponent option.

| Training leaves | Replicates/option | Fit steps | Data + fit | B RMSE | J RMSE | B/J early-claim RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 8 | 600 | 2.37 s | 0.465 | 0.430 | 0.521 / 0.491 |
| 262,144 | 8 | 4,000 | 11.01 s | 0.361 | 0.321 | 0.439 / 0.392 |
| 1,048,576 | 16 | 10,000 | 65.28 s | 0.292 | 0.248 | 0.354 / 0.298 |

The held-out constant-mean RMSE is 0.667 for B and 0.664 for J. The 1M-leaf
model has correlations 0.900 and 0.928, respectively. The older D8M Q was
much weaker on this target. More data clearly helps, and collecting labels is
cheap on this GPU. Even the best model has material error in payoff units,
especially at early claims, so direct substitution into CFR+ is not yet
validated.

An independent-label audit on a fresh 4,096-leaf sample from the same
distribution found that two 64-rollout targets differ by just 0.034 RMSE for
B and 0.032 for J. This implies a single-label noise standard deviation of
about 0.024 and 0.023. Model RMSE on this sample was 0.294 and 0.249,
respectively; subtracting estimated target noise in quadrature changes these
to only 0.293 and 0.248. Thus the high validation RMSE is mainly model error,
not 64-rollout validation noise. At early third claims, label noise rises to
roughly 0.044 while model RMSE is roughly 0.36/0.30. The reproducible audit is
[`audit_cfr69_nested_leaf_noise.py`](../../../scripts/audit_cfr69_nested_leaf_noise.py),
with results in `artifacts/cfr69_start_depth3_pilot_20261021/label_noise.json`.

There are 52,394 increasing public three-claim histories and 14,160 valid
ordered private hand-type pairs, or **741,899,040 hand-pair/history leaves**
per continuation option. B and J therefore define about 1.484 billion
distinct values; immediate call is exact. The 1M training leaves cover at
most 0.14% of one option's combinatorial table. Fixed continuation removes
target drift, but the network must still learn claim-truth boundaries and
policy-dependent future play from a sparse sample. The current 81-feature
MLP receives rank counts and three one-hot claim positions, without an
explicit exact-truth or immediate-call decomposition. Its final minibatch
training MSE (0.070) is close to validation MSE (0.073), consistent with
underfitting or insufficient feature structure rather than classic overfit.

As a controlled feature ablation, we repeated the 1M-leaf, 16-replicate,
10,000-step fit with one additional input: the **exact truth of the latest
claim** for that hand pair. On the same validation sample used by the label
noise audit, RMSE fell from 0.294 to **0.200** for B and from 0.249 to
**0.158** for J. Late-third-claim RMSE fell from 0.224 to 0.062 (B) and from
0.204 to 0.033 (J). The new validation MSE is 0.032 versus the original
0.073. This is strong evidence that forcing the small MLP to rediscover
claim truth was a major avoidable source of error. Early-third-claim RMSE
remains about 0.301/0.251, so future-play prediction still needs work.
The checkpoint and metrics are `value_truth_1m_model.pt` and
`value_truth_1m_metrics.json` in the local artifact directory. Truth is
computable for per-deal leaf training, but a playable solver must integrate
predictions over P2's possible hands; it cannot use P2's actual hand as a
policy input.

An extra stress test enumerated each legal P1 third claim, used **both hands**
to choose the model's best robust B/J/Call value, and checked that action with
fresh rollouts. The model *underpredicted* the selected value by 0.158 on
average, rather than showing the expected maximization optimism. This is only
a model-error stress test: using P2's actual hand to choose an action is an
unplayable oracle, and the result does not certify policy safety.

## Batched traversals through the same cut

[`benchmark_cfr69_batched_p1_depth3.py`](../../../scripts/benchmark_cfr69_batched_p1_depth3.py)
samples many deals at once, expands every P1 opening, samples P2's first reply
from B, expands P1's call and legal second claims, queries the two-output
value model, and scatter-adds P1 regret increments into dense tables before
clipping. [`benchmark_cfr69_batched_p2_depth3.py`](../../../scripts/benchmark_cfr69_batched_p2_depth3.py)
samples the P1 opening, expands P2's first reply, samples P1's response from
B, evaluates B/J/Call at continuing leaves and aggregates P2 regrets. These
benchmarks use **frozen fallback policies and a uniform P2 leaf menu**; they
are not a complete iterative CFR+ implementation.

On varied seeds after GPU warm-up:

| Traverser | Roots per batch | Median elapsed | Root throughput | Peak allocated GPU memory |
| --- | ---: | ---: | ---: | ---: |
| P1 | 8,192 | 0.101 s | 80,776/s | 4.67 GiB |
| P2 | 8,192 | 0.0299 s | 273,692/s | 4.12 GiB |

The P1 batch generated about 7.6 million third-claim value rows; its 0.101 s
split was about 0.030 s P2-policy inference, 0.008 s P1-policy inference,
0.060 s value-network inference and under 0.001 s for regret aggregation.
The P2 batch expanded about 494,000 first raises, with roughly 93,000
continuing menu nodes. Its main cost was P1-policy inference (0.026 s).

The previous Python pilot completed 10,000 combined traversals in 461 s,
roughly 22/s. A warm P1+P2 batch has far higher raw throughput, but dividing
these numbers is **not** a credible full-solver speedup: the benchmark omits
dynamic regret-matched lookups, average-strategy accumulation, model correction
rollouts, new responder menu options, checkpointing and policy evaluation. It
still needs controlled correctness checks against the scalar 69-claim
traversal.

## What a full experiment needs next

1. Add regret-matched lookups for P1 opening/response, P2 first reply and P2
   menu, with P22/B fallbacks. Keep their tables on GPU. Record average
   strategies with correct own-reach weighting. Aggregate sampled increments
   by information set within each iteration, then clip once.
2. Validate batched game and regret math against the scalar **69-claim**
   implementation on identical deals, sampled actions, leaf values, backed-up
   values, regret increments and average-strategy weights. A smaller exact
   game is optional debugging, not a prerequisite for this scaling experiment.
3. Add more continuation options as separate output heads or option embeddings.
   Existing B/J leaf labels remain valid as the *early* strategy changes while
   P1's post-cut continuation remains B. A new frozen P2 responder needs a new
   label column. Keep old labels in replay when fitting new heads.
4. Check model error where the evolving solver puts probability, not only on
   the original P22/B leaf distribution. Spend rollouts on high-reach and
   decision-sensitive leaves, and use sampled residual corrections for any
   branches where unbiasedness is required. Compare whole-game fixed B/J and
   a fresh depth-one responder before claiming a better policy.

The local metrics and best model are under
`artifacts/cfr69_start_depth3_pilot_20261021/`:
`value_32k_metrics.json`, `value_262k_metrics.json`, `value_1m_metrics.json`,
`value_model_1m.pt`, `batched_p1_large.json`, `batched_p2.json` and
`selection_audit.json`. The 5090 remains running; the guarded LP processes
remain paused.
