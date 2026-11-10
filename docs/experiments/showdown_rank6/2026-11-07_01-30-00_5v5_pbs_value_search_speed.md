# 5v5 PBS: cache range contributions and simplify value inputs

## Motivation and status

The user requested a pause and measured experiments aimed at a large search
speedup. Research VM58333403 saved round59 and paused at01:41:35UTC, with54,782
targets and19.394 measured training hours. The finite screen and follow-ups
completed by01:50:14UTC. The main recipe remains paused.

[Dashboard18810](http://localhost:18810) includes a separate speed-experiment
panel. Remote outputs: `artifacts/pbs55_speed_20261107`. Launcher:
`scripts/start_pbs55_speed.sh`; implementation: `scripts/pbs_value_speed.py`;
finite experiment: `scripts/run_pbs55_speed.py`.

The latest completed fixed74k match is round56, 1,280 public trajectories/seat:

| Network | P1 win, 95% CI | P2 win, 95% CI |
|---|---:|---:|
| Round36 |50.789% [50.143,51.435]|45.235% [44.648,45.821]|
| Round56 |50.167% [49.498,50.836]|45.162% [44.593,45.731]|

This does not establish improvement over round36. These are fixed-opponent
scores, not exploitability. Round56 collection took1,188.5seconds and fitting
11.4seconds: the immediate performance problem is local solving during target
collection, including neural **inference**, rather than gradient fitting.

## 1. What exactly is cached?

At a two-action block rooted at P1, consider leaves after claims `(c,r)`.
P1's own reach factor is `x_c(hand)`: its root factor times its probability of
claiming `c`. That factor is identical across P2's different replies `r`.
P2's factor `y_c,r(hand)` generally differs at every leaf.

This does **not** make P1's posterior hand distribution identical across those
leaves. Its posterior includes compatibility with P2's changed factor:

`m0(h) = normalize[x_c(h) * sum_g D(h,g) y_c,r(g)]`.

The current wide network has35,494 inputs. Its first affine layer separates
exactly into contributions from the latest claim, P1's factor, and P2's factor:

`z = claim_embedding + encode_x(x) + encode_y(y)`.

The encode functions include the existing square-root/log features and all-claim
conditional probabilities. Their outputs have512 entries. We cache these
512-entry contributions and normalized factors, then combine them and run the
remaining network layers at every leaf. Joint posterior centering is recomputed.
Exact terminal CALLs and counterfactual reach multipliers are also recomputed.

Two kinds of reuse:

1. **Across sibling leaves:** encode `x_c` once and gather it for each reply.
2. **Across alternating CFR updates:** updating P1 changes only P1's factors;
   P2's encoded contributions remain valid until P2 is updated, and conversely.

Cache keys include the complete public prefix at each of that player's actions.
The same raise after two different preceding claims is not the same decision.
Caches reset on every new local solve and are tied to one frozen network.

At the opening there are2,278 nonterminal depth-two leaves. A naive pair of
backups encodes4*2,278 factor rows per root/update. Steady-state caching encodes
67+2,278 rows, approximately3.89x less range-encoding work. This is an arithmetic
count, **not** a measured end-to-end speedup. Tree backups and later network
layers remain. Reordering floating-point sums can alter CFR trajectories, even
though the underlying algebra is unchanged.

## 2. A616-input model

| Input | Count |
|---|---:|
| Latest claim, including empty history |70|
| Full normalized range factors for both players |492|
| Each player's posterior probability of exactly1/2/3/4 cards of each rank |48|
| Each player's probability of any pair, multiple paired ranks, any trips |6|
| **Total** |**616**|

The summaries use blocker-corrected joint marginals, not independent ranges.
Full246-hand factors preserve correlations. The model keeps actor canonicalization,
two246-value output heads,512-wide hidden layers, zero-sum centering and the
exact forced-final-CALL override. Every CALL within the search tree stays exact.

This removes the huge all-claim odds vector and the sqrt/log copies. The first
layer shrinks from18.17million to0.315million weights. Total dense-layer arithmetic
falls roughly17x per leaf; actual search throughput may improve much less if
tree operations, memory movement or small batches dominate afterwards.

## 3. Measurements and quality checks

The screen is finite and records every result as it finishes:

1. Component timings: feature construction, network/centering, reaches and
   backups with supplied leaf values.
2. Existing model versus cached model on identical saved sparse ranges,512
   updates, both actor orientations. Record values, sampled first-decision
   distributions, setup/capture cost, runtime and peak memory.
3. Train fresh wide and compact networks on the same last16 saved target rounds,
   same canonical-PBS hash holdout,8,000 updates, batch1,024, Adam1.5e-4.
   Compare all-hand and reachable-hand RMSE, and early/middle/late buckets.
4. Sweep batches8,16,32,64,128,256,512 for cached-wide and compact models at
   early, middle and late roots. Above batch64, stop if the latest doubling
   improves aggregate throughput by less than3%, or at a memory limit. Root
   claim indices8,32,56 are zero-based. This measures capacity; any production
   choice must also account for padding when fewer real roots are available.

The original trained wide model is also scored, but it has seen some of these
rows during earlier training. The **fresh wide versus fresh compact** comparison
is the representation test with matched data and fitting budget. Labels are
bootstrapped search targets, not exact game values. Good RMSE would justify
further search/play tests; it would not prove good exploitability.

Local correctness checks passed for sparse and zero-support ranges, both actors,
cached counterfactual backups,64-step CFR trajectories and target accumulation,
cache reset on new roots,616 input dimensions, summaries and exact terminal CALLs.
Double-precision checks isolate algebra from GPU rounding. Full-length GPU
comparisons are still required.

Less-frequent neural refreshes are a separate, approximate modification. They
would retain conditional values for several updates while recomputing reaches
and exact calls. They are not included in the exact-cache comparison or silently
enabled in the main recipe.

## Results,7 November01:50UTC

![Local solve speed and held-out value quality](../../figures/pbs55_speed_20261107.png)

Evidence: [complete screen measurements](../../data/pbs55_speed_20261107.json).
Both timing repeats are retained; tables below use the faster repeat. Capture
and setup are recorded separately. No production recipe was replaced.

### Complete512-update local solves

These are **eight roots per batch**, including final target calculation, with
CUDA graphs. Claim indices are zero-based. All three variants use the same
tree shapes,246 hands and512 alternating updates. The compact network is a new
fitted value function; the caching variant uses the original frozen weights.

| Latest claim | Original wide | Wide with range cache | Compact616, streamlined | Compact speedup |
|---|---:|---:|---:|---:|
|8, early|15.492s|5.030s|2.425s|6.39x|
|32, middle|6.134s|2.302s|1.379s|4.45x|
|56, late|1.486s|0.993s|0.877s|1.69x|

The streamlined compact path reuses the marginals already computed for its
input summaries when centering outputs. It also skips the network's forced-final
CALL calculation on `Tree.boundary`, which cannot contain a final-CALL node.
The tree itself still evaluates every terminal CALL exactly. This saved another
17–20% relative to the first compact implementation. The streamlined and
unstreamlined compact paths produced **bit-identical sampled root policies and
averaged target values after512 updates**, at all three roots and both actor
orientations tested. CPU checks additionally compare complete64-update traces.

### What was expensive?

For13,688 early leaf rows (batch8), separate eager component measurements were:

| Component | Original | Compact before streamlining |
|---|---:|---:|
| Feature construction |8.060ms|1.191ms|
| Dense network and output centering, with features ready |5.321ms|0.771ms|
| Complete value forward, including terminal override work |13.723ms|2.833ms|
| Reach construction |0.828ms|0.821ms|
| Tree backup with supplied leaf values |3.936ms|3.901ms|

These isolated eager timings include dispatch and allocation; they must not be
added as a prediction of captured-graph runtime. They identify the bottleneck
shift: removing the huge representation makes the remaining tree operations a
larger share. Fitting each8k-update model took about45seconds; fitting remains
small compared with generating many search targets. Refreshing neural leaves
means **inference at new beliefs**, not retraining weights inside CFR.

### Value quality on identical saved targets

The dataset has14,124 PBS rows from rounds44–59:12,294 fitting and1,830 held out
by canonical PBS hash. Fresh models got the same8k fitting budget and selected
their best500-update validation checkpoint. This is one seed and one dataset.

| Model | Parameters | All-hand RMSE | Reach-weighted RMSE | Early | Middle | Late |
|---|---:|---:|---:|---:|---:|---:|
| Original round59 wide |18.951M|0.25195|0.22806|0.06204|0.12058|0.29671|
| Fresh wide, selected7k |18.951M|0.25162|0.23212|0.06100|0.12466|0.29593|
| Fresh compact616, selected8k |1.094M|**0.23675**|**0.22240**|0.06645|0.12934|**0.27668**|

Compact improves aggregate RMSE by5.9% versus the matched fresh wide fit, but
loses modestly on early and middle buckets. That matters: aggregate target RMSE
does not establish better selected actions or better whole-game performance.
The original trained model has seen some held-out rows during earlier training,
so it is a deployment reference rather than the matched representation control.

### Numerical effects of the wide cache

Double-precision CPU checks establish the algebraic equivalence. GPU regrouping
does change rounding. At an early root with sparse ranges after32 updates:

| Matmul setting | Single-forward RMSE / max error |512-update reachable target RMSE difference|Reach-weighted sampled root-policy TV|
|---|---:|---:|---:|
|`high`, existing recipe|0.000162 /0.002299|0.00583|8.18%|
|`highest`, full float32 multiplication|0.00000205 /0.0000303|0.00411|5.50%|

TV here compares a preassigned sample of eight iterate policies, not their
full reach-weighted average. Small arithmetic perturbations can change choices
over many CFR updates. This is not evidence that the cache worsens play, but it
precludes claiming bit-identical deployment. Full-float32 cached runtime was
6.018s versus25.897s for full-float32 original:4.30x at matched precision, or
2.57x versus the15.49s production baseline.

### Batch sweep and real collection

The wide-cache sweep reached an early-root memory limit at batch64. The initial
compact sweep reached batch64 and stopped on the predefined throughput criterion:
larger batches were already slowing early roots. The streamlined follow-up
checked16,32,64 as well. Best measured streamlined throughput:

| Root | Batch | ms/root/update | Relative to original production batch8 |
|---|---:|---:|---:|
|Early8|16|0.4723|8.01x|
|Middle32|64, effectively tied with32|0.1700|8.81x|
|Late56|64|0.03688|9.84x|

These gains assume full batches. Small actual groups can erase the benefit
through padding; changing numerical batch size also changes rounding. No
adaptive batch policy has been promoted into evaluation.

A complete compact collection pass used128 trajectories,512 updates at every
root and fixed numerical batch8. It finished in **70.58seconds**, generating
145 target PBSs across43 public-root groups. There were33 zero-support belief
fallbacks and no impossible joint beliefs. Targets are retained as
`artifacts/pbs55_speed_20261107/compact_collection.pt`.

That pass confirms integration with the actual collector, including private
linear iterate sampling and subsequent blocks. There is no matched full-round
baseline timing in this screen, and trajectories change with the new model.
The local-solve speedups must not be advertised as a measured whole-training
speedup or improved exploitability.

## Interpretation and next step

The compact representation is the most promising branch: substantially cheaper
solves and better aggregate held-out accuracy on this screen. It removes a
large avoidable cost without discarding the full belief state. The main
remaining questions are early-decision quality and improvement under repeated
training, checked against fixed74k matches. A short compact training branch with
the existing depth2/512-update sampling contract is the next useful test.

Range caching remains useful for existing wide checkpoints. Less-frequent value
refreshes would be an additional algorithm change; they were not needed to get
the measured gains here. Optimizing tree gathers/backups becomes more attractive
now that the large feature computation has been removed.
