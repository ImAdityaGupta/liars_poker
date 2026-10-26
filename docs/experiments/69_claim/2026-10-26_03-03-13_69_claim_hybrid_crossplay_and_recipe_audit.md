# Hybrid suffix: frozen cross-play and averaging/LR audit

## Question

Does the learned P1 suffix improve on B against the same learned P2? Could
averaging, root allocation or regret fitting hide further improvement?

This diagnoses the [hybrid experiment](2026-10-26_00-37-15_69_claim_hybrid_tabular_p2_neural_suffix.md).
Its objective is better P1 continuation with M10's first two decisions fixed.
P2 is an adapting opponent for that restricted game; standalone P2 robustness
is not the objective of this phase.

The run was briefly checkpointed at **2,365**, tested, and resumed unchanged.
Published O4 average policies/tables are from **2,350**; current regret policies
and online average networks are from checkpoint **2,365**. Thus the current/O4
comparison is informative but is not a pure same-checkpoint averaging ablation.

## Method

Use **524,288 paired deals**, correct joint hand probabilities including card
removal, seed 2026102603, GPU batches of 8,192 and common action draws. As in
the main evaluator, integrate CALL probability and sample conditional raises.
All scores below are **P1 win percentages**.

Hold P1's first two decisions at M10 and compare four suffixes:

1. B, the pinned D8M iteration-42,752 O4 snapshot.
2. The published O4 average neural suffix.
3. The checkpoint's online average neural suffix before O4 refitting.
4. The checkpoint's current neural regret-matching suffix.

Repeat against two separately frozen opponents: the published averaged P2
and the checkpoint's current training P2. The latter uses the actual current
tabular regrets at its first two decisions and neural regret matching later.
Neither opponent adapts during this test. These are not fresh-D1 evaluations.

Assert identical early payoff contributions and identical probability of
reaching P1's third decision across all four P1 variants. This checks that
the comparison changes only the intended suffix. Conditional improvements
are the paired whole-game change divided by the shared reach probability;
their CIs use a ratio-estimator influence function.

## Results

| P1 suffix | Versus averaged P2 | Versus current P2 |
|---|---:|---:|
| B | 49.54245% | 49.40437% |
| Published O4 | **49.62014%** | **49.47170%** |
| Online average | 49.60137% | 49.45602% |
| Current regret matching | **49.65984%** | **49.51862%** |

For the current P2 comparison:

| Suffix | Whole-game change vs B, percentage points [95% CI] | Change conditional on reaching P1 decision 3, percentage points [95% CI] |
|---|---:|---:|
| Published O4 | **+0.06734 [0.05781, 0.07686]** | **+0.7911 [0.6795, 0.9027]** |
| Online average | +0.05166 [0.04199, 0.06133] | +0.6069 [0.4935, 0.7203] |
| Current regret matching | **+0.11425 [0.10356, 0.12495]** | **+1.3423 [1.2172, 1.4674]** |

P1 reaches its third decision with probability **8.5118%** against current P2,
and **8.8640%** against averaged P2. Improvements to later decisions are
therefore diluted substantially in whole-game scores.

The eight batched matchups took about **9.1 seconds of play** total, excluding
checkpoint loading, replay audit and policy construction. Raw paired scores
are preserved; CIs cover scoring noise, not training or fitting variability.

### Interpretation

- The learned suffix demonstrably improves against the training opponent.
  B is not exactly optimal for this continuation problem.
- The improvement is small in whole-game terms. This does not establish a
  corresponding reduction in fresh-D1 exploitability.
- Current regret matching beats the historical averages against these two
  particular opponents. This suggests a possible averaging lag, but it does
  not show that replacing the average with the current policy is safer or
  less exploitable. There are also 15 updates between the compared snapshots.
- O4 improves on the online average in these comparisons. O4 is already
  active and useful; the implementation did not simply omit it.

## Recipe audit

### B and the historical evidence

B is the selected **D8M O4 average at update 42,752**, not an independently
trained blueprint. The [D8M recipe retrospective](../../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md)
records the inherited smaller-root training lineage. The final D8M recipe was
not validated as a from-scratch recipe for this new restricted game.

Larger updates were the strongest historical lever: 200k → 1M → 2M → 4M → 8M
sampled edges. Late fixed regret LR was `3e-4`, with 120 steps at batch 4096.
O4 used 5,000 steps at batch 16,384 and cosine fit LR `1e-3` → `1e-5`.
Those settings are present in the hybrid runner.

The [30-claim LR rescue](../30_claim/2026-10-06_23-58-18_30_claim_5090_regret_lr_fork.md)
replaced a decaying regret LR that had fallen to roughly `4e-5` with fixed
`1e-4`. Our hybrid regret LR is fixed at `3e-4`; it is not suffering that
particular decay. The later [30-claim `5e-5` continuation](../30_claim/2026-10-09_10-23-24_30_claim_lr5e5_continuation.md)
did not establish a sustained improvement over `1e-4`.

The [late 69-claim batch/LR comparison](2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md)
found a small benefit from regret batch 16,384 at `3e-4`; lowering LR to
`1e-4` did not help in that lineage. These results guide candidate settings,
but do not settle the best choice for the hybrid.

### Averaging and weight concentration

The hybrid normalises strategy-record weights by the source seat's total
traversal count, in addition to linear iteration weighting and inverse
path-selection probability. This was an explicit averaging change from the
historical variable-root runner; it prevents increasing root counts alone
from multiplying an iteration's intended averaging weight.

The 8M-row CPU reservoirs uniformly retain generated records; O4 samples rows
uniformly and uses their stored weights in the loss. At checkpoint 2,365:

| Replay | Records | Weight ESS | ESS / records | Median ESS per 16,384-row batch | Weight in largest 1% of records |
|---|---:|---:|---:|---:|---:|
| P1 | 8,000,000 | 1,325,147 | 16.56% | **2,982** | 15.03% |
| P2 suffix | 8,000,000 | 2,206,506 | 27.58% | 5,509 | 10.50% |

For P1, 74.0% of retained rows are at public depth 4, but they carry 48.8% of
the total fitting weight. Depth 6 carries another 37.2% and depth 8 11.9%.
That is a weighting fact, not proof those corrections should be removed.
Weight ESS measures concentration, not the number of independent infosets
or the effective precision of a final policy evaluation.

A useful frozen-fit test would compare the current weighted-uniform sampler
with weight-proportional sampling and an unweighted loss. The latter targets
the same full-replay weighted objective with a different gradient estimator;
do not multiply by weights again. The current per-minibatch normalisation
also introduces a ratio-estimator effect. No such sampling change was made here.

### Regret learning and root allocation

Across updates 2,200–2,350, mean P1 fit diagnostics were approximately
`n=0.02729`, `m=0.01956`, `e=0.02967`; P2 suffix values were `0.02329`,
`0.01407`, `0.02435`. Here `n` is the old-network/target gap, `m` the movement
made by fitting, and `e` the residual target gap, normalised by target scale.
The ratio of these mean gaps gives **e/n ≈ 1.09 for P1 and 1.05 for P2**.
This warrants inspecting regret fitting: the measured fit does not close
the target gap under that diagnostic. It does not prove that updates harm
the policy, because sampled cumulative targets are noisy and self-referential.

The root controller allocates about 4M sampled claim edges per seat, rather
than equal root counts. At update 2,350 that meant approximately **1.768M P1
roots and 19,821 P2 roots**, generating **307,583 P1 neural regret rows and
111,496 P2 neural regret rows**. P2's early tabular updates are additional.
Much of P2 traversal work expands the early tree, whereas most P1 roots end
before P1's learned suffix. Raw root counts are therefore a misleading balance
criterion. Equal edge work is a reasonable starting budget, not necessarily
the optimal allocation for P1 improvement.

## Suggested order of follow-ups

1. **Frozen averaging comparison first:** one checkpoint/replay, compare O4
   fit length and weight-proportional sampling. Score on the same frozen P2
   and fresh D1; retain the normal historical average as the control. A recent
   average is a separate intervention requiring correctly tagged new records;
   current replay does not retain generation timestamps for that reconstruction.
2. **One controlled regret-fit fork:** larger regret minibatch, or lower LR /
   a reset cosine schedule within each update. Change one factor first and
   compare per edge and per wall time. Do not reintroduce an indefinitely
   decaying LR based only on the 30-claim anecdote.
3. **Then more data per update:** test 16M versus 8M edges if target variance
   still looks limiting. Root allocation should be judged through useful
   suffix visits, learning quality and cost, not equality of raw root counts.

These are recommendations, not additional runs launched by this diagnostic.
The main run resumed with its existing learning recipe.

## Reproduction

- Script: `scripts/diagnose_cfr69_hybrid_crossplay.py`.
- VM results: `artifacts/cfr69_hybrid_crossplay_20261026/`.
- `results.json`: scores and paired/conditional intervals.
- `audit.json`: frozen checkpoint, recipe and replay-weight audit.
- `complete.json`: sample count, seed, batch and policy identifiers.
- Eight `*_scores.npy` files preserve paired per-deal scores.
