# PBS18 convergence audit

## Result — 3 November,17:24 UTC

**The learned-value search experiment can produce a very low-gap policy.**
Depth-six block CFR+,1024 updates, and the frozen rich value model achieved
**0.0161431% exact whole-game gap**, independently verified with CPU FP64 best
responses. These are PBS experiment results, not a comparison with the best
existing fully tabular18-claim recipe.

The original plateau was not one bad learning-rate setting. Carrying each local
solve to its boundary mattered; deeper search moved neural queries out of the
most problematic early positions; and shallow averaged handoffs remained poor
even with terminal-solve leaf values. Larger networks and lower random-PBS RMSE
alone did not fix it. Targeted learning improved a fixed depth-four solver from
2.2059% to1.3118%, then showed diminishing returns. Hidden sampled depth-six
deployment also worked well, reaching0.1465% with32 seeds.

All23 regression tests pass. The audit is finished; the original unsuccessful
extension remains paused. Policies, models, results and figures are preserved.

## Objective

Find why better value RMSE has not translated into low exact exploitability.
Use the existing PBS GPU, retain previous data/results, and validate changes
against full best responses. A sub-1% whole-game gap is the initial practical
target; it is not a convergence guarantee. No claim that the method cannot work
will be made merely because a short training run fails.

The original extension is paused at its round03 boundary using STOP_OVERNIGHT.
The existing 5v5 recovery attempts are independent of this work.

![PBS18 convergence comparisons](../../figures/pbs18_convergence_audit.png)

## What the initial experiment actually did

- Supervised full-terminal equilibrium values at random and search-induced PBSs.
- 256-wide, two-layer value model, posterior-weighted hand loss with a 10% uniform floor.
- Two-action local CFR+ search, but discard its second action and re-solve
  immediately after the first action. Sample a CFR iterate independently at each
  newly solved history. Resolve terminal tails again too.
- Evaluate a finite population of only 16 private random seeds, using exact BR
  against its realization-equivalent behavioral policy.

The finite-population score is exact, but is not the exploitability of the
infinite-randomness search algorithm. Increasing the population changes the
policy being evaluated. Averaged local play is a distinct, generally unsafe
search variant, not a low-variance estimator of the sampled variant.

## Initial findings

Round03 (67,584 training states) scored20.2597% gap with64 search updates.
With the same network and16 seeds,256 updates scored22.5554%.
Validation RMSE fell from0.16653 initially to0.13400, while training RMSE remained
0.12469. Early validation RMSE remained0.20384. This is substantial prediction
error; more CFR updates alone cannot be expected to repair it.

### Carry a solve through its own boundary

New isolated `pbs18_search_audit.py` deploys the entire local policy until its
two-action boundary, then re-solves with the likelihood factors that policy
induces. Terminal-only solves deploy their averaged strategy through the end.

| Round03 model; exact whole-game BR | Search updates | Gap |
|---|---:|---:|
| Re-solve each action; local average |64|23.0069%|
| Carry two-action block; local average |64|11.1121%|
| Carry two-action block; local average |256|10.3531%|
| Carry two-action block; sampled,8 seeds |64|16.4394%|
| Carry two-action block; sampled,16 seeds |64|13.4546%|
| Carry two-action block; sampled,32 seeds |64|12.5618%|

The comparison of average strategies isolates a meaningful deployment change.
The sampled comparison additionally changes terminal-tail averaging and uses
different random draws; do not attribute all of its improvement to one cause.
Eight independent seed policies are now built together on the GPU:32 seeds took
133 seconds, versus roughly30 seconds per seed in the earlier serial evaluator.

### Capacity and features

Queued fits reuse exactly training03 and the fixed validation set:

1. Actor-canonical representation,512-wide three-layer SiLU network, unclipped
   output heads with a zero-sum projection. Initial inputs are the two ranges
   and latest claim.
2. Same architecture plus square-root/log ranges and exact conditional truth
   probabilities for every possible claim and every private hand.

These are diagnostic bundles: an improvement does not separately identify
capacity, role symmetry, activation or output parameterization as its cause.
Compare the rich features to the otherwise matching plain model to isolate
their added contribution. Features are cached for fitting, not recomputed on
every training step. The final forced call remains exact.

## Correctness checks and interpretation

The existing independent BR checks remain applicable. New tests verify whole
terminal-block deployment equals the direct solved policy, local/global edge
mapping and batch consistency, actor exchange symmetry, zero-sum values, exact
final calls, and all-claim feature probabilities against explicit conditioning.
FP32 batch arithmetic can perturb policies near tied regrets; tests also check
the resulting exact score instead of demanding bit-identical ties.

ReBeL's paper distinguishes sampled iterates from deploying the average and
describes moving to a subgame leaf. Its released recursive solver has a path
that copies the local strategy to all interior nodes and re-solves at leaves.
This motivated the block comparison, not a claim that our implementation now
inherits the paper's safety theorem.
[Paper](https://arxiv.org/abs/2007.13544),
[reference recursive solver](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc).

## Evidence

Remote/local source files: `scripts/pbs18_search_audit.py`,
`scripts/pbs18_value_v2.py`, `scripts/train_pbs18_value_v2.py`.
VM artifacts: `artifacts/pbs18_20261103/audit`, `capacity_plain`, `capacity_rich`.
Earlier data and models remain in `iterative`; the original recipes are unchanged.

## 16:08 UTC: capacity results and next isolation

| Model | Validation RMSE | Training RMSE | Block average gap64 | Gap256 |
|---|---:|---:|---:|---:|
| Original round03 |0.13400|0.12469|11.1121%|10.3531%|
| Actor-canonical512,plain |0.09552|0.06290|10.3632%|12.3265%|
| Actor-canonical512,rich |0.09502|0.05071|11.6282%|12.0557%|

The larger model removes considerable training error but leaves generalization
error, and improved held-out random-PBS error is still insufficient for stronger
play. Rich features lower training/unweighted hand error but have not improved
the policy in this test. These fits took roughly90 seconds apiece using cached
features, so fitting cost is not the main constraint.

An all-zero boundary range was previously normalized to another all-zero vector,
which is outside the training distribution. Explicitly substituting a uniform
range is a defined off-path convention. On the original model this changed
block-average gaps to11.3030%/11.3280% (64/256), so this issue does not explain
most of the plateau. The new models use the explicit fallback.

An accurate-terminal-oracle check at last claim11, actorP1, found0.03384% gap
with the old neural leaves and0.03375% with accurate leaves, both64 updates.
This shows that shallow search can work well in a later part of this game; the
failure is not uniform across all positions. It does not validate early-game
leaf predictions or prove that arbitrary unsafe handoffs are sound.

Next comparisons: deeper blocks; uniform rather than posterior-weighted hand
loss; denser data from the deployed searches. The latter uses a random-priority
reservoir over **every** CFR iteration at leaf beliefs, including explicit
fallbacks for zero ranges, with both sampled and averaged deployment paths.
Fresh search queries receive accurate terminal labels;10% are held out from
fitting. Fitting samples50% fresh data,50% the cumulative dataset. This tests
whether errors at solver-selected beliefs, rather than generic validation
accuracy, are the main remaining bottleneck. Four sequential rounds are queued
after the diagnostics, with exact whole-game BR after each fit.

## 16:29 UTC: low-gap configuration and independent verification

For the same rich model,256 CFR+ updates and averaged block deployment:

| Public action depth | Exact-tail threshold | Exact whole-game gap | Policy construction/eval |
|---|---:|---:|---:|
|2|4|12.0557%|36.99s|
|2|6|12.0472%|36.47s|
|4|4|2.20592%|24.75s|
|4|6|2.20592%|23.62s|
|6|4|0.0655863%|16.80s|
|6|6|0.0655863%|17.13s|

The terminal-tail change does not explain the large gain. With larger blocks,
the model is queried further down the game and fewer separate solves are needed.
These times construct the entire playable policy for full BR; they are not
per-decision latency. Depth6 at the opening explicitly represents31,180 public
nodes versus262,144 in the full game. This is feasible in18 claims, not an
automatic scaling prescription for69 claims or larger games.

`verify_pbs18_policy_numpy.py` independently uses CPU FP64 conditional chance
probabilities and handwise best-response backups, without Tree.backup/evaluate.
It found seven under-normalized policy rows from the previous1e-30 denominator
floor at extremely small positive realization weights. The normalized copy has:

- Gap: **0.0655857766%**.
- P1 win against exact BR: **53.69645049%**.
- P2 win against exact BR: **46.23796373%**.
- Gap change versus the original GPU score: **-0.0000005668pp**.

The normalization bug is real but does not explain the result or the plateau.
Stable rescaling now preserves normalization for tiny positive weights; new CPU
and GPU regression tests cover this. Original files are preserved. Verified copy:
`artifacts/pbs18_20261103/independent_low_gap.pt`, with adjacentJSON evidence.

Depth4 targeted-learning gaps after the first two refinements:1.9584%,1.4364%,
versus2.2059% before. Depth2 remains less stable. Further checks compare zero and
older learned values at depth6, and accurate terminal oracles at the opening.
These are needed before attributing the low gap to value learning alone.

## What is now established

### The low gap is real, but depth is the main intervention

At depth six, 256 updates, with all other search settings fixed:

| Leaf values | Exact gap |
|---|---:|
| All zero |4.523406%|
| Initial round00 learned network |0.069289%|
| Original round03 learned network |0.066194%|
| Larger rich-feature network |0.065586%|

The network contributes materially compared with zero leaves. But the initial
network already suffices for very strong play when consulted deeper in the tree.
It would be incorrect to credit the approximately 300-fold reduction from the
old round03 result primarily to better fitting or features. That comparison also
changes deployment and the evaluated policy population.

The same-depth comparison isolates why further generic fitting was disappointing:
large improvements in aggregate RMSE did not improve depth-two decisions.
Both errors at search-selected beliefs and how the resulting strategy is handed
off require attention. The early oracle test below prevents attributing the
average-deployment plateau primarily to prediction error alone. There is no
fixed payoff matrix during these local updates:
the continuation network is queried again using each iteration's new beliefs.

### Learning does improve a useful shallower solver

Four refinements collected beliefs throughout every local CFR iteration,
accurately relabeled them, and refitted with half of each minibatch from fresh
data. Each used roughly 18,400 new PBS queries, with a fresh 10% holdout.

| Refinement | Depth-two gap,256 updates | Depth-four gap,256 updates |
|---|---:|---:|
| Before |12.055731%|2.205921%|
|1|8.278065%|1.958376%|
|2|10.634129%|1.436399%|
|3|6.825640%|1.358437%|
|4|11.073154%|1.318264%|

This is real progress at depth four, with fixed search settings and full best
responses. Depth two is unstable; adding data does not by itself cure it.
These four fits selected checkpoints by held-out value RMSE, not policy gap.
The subsequent matched-depth-four experiment additionally collects from the
256-update depth-four solver and selects fits by exact gap, retaining the
previous model if none improves it. Any resulting monotonicity from this
acceptance rule must be distinguished from spontaneous monotonic learning.

The matched-search follow-up completed two rounds, adding 22,551 and 22,216
queries. Round1's 4k fitting checkpoint improved the gap to1.311787%, but its
8k/12k/16k checkpoints scored1.773%/1.781%/1.701%. Round2's four checkpoints
scored1.794%/1.776%/1.881%/1.344%, so the previous model was retained. We stopped
this sequence after round2 rather than spending the originally planned two more
rounds on a recipe with negligible recent gains. All data and rejected-fit scores
are retained. This is evidence of diminishing returns, not impossibility.

### What “depth” and the saved policy mean here

Depth counts **public actions**, alternating between players, not each player's
own decisions. Calls terminate immediately and use exact payoffs. At a neural
leaf the service receives the latest claim, acting player, and both hand
likelihood vectors; the card-removal deal matrix supplies their correlation.
The local strategy updates both players' likelihoods while solving. Play carries
that strategy to the block boundary and then solves again with the induced
likelihoods. Exact-terminal blocks continue through the end.

For evaluation we enumerate all histories and save the resulting behavioral
policy. This makes full best-response scoring possible; it is not a giant
continuation table used to train the value network. In a large game, deployment
would solve only the encountered subgames. The full-policy construction timings
above cannot be interpreted as online per-action latency.

### Hidden-randomness verification at depth six

With the rich model and256 updates, carrying sampled local strategies to their
boundaries and averaging only terminal solves gave:

| Hidden private seeds per player | Exact finite-mixture gap |
|---|---:|
|4|0.284609%|
|8|0.147206%|
|16|0.131594%|
|32|0.146492%|

The32-seed complete-policy evaluation took184 seconds with eight seeds batched
together. The slight nonmonotonicity is not an evaluation confidence interval:
these are different finite policies, each scored exactly. More seeds do not
guarantee a better particular finite realization. This comparison shows that
strong improvement also survives hidden sampled deployment, rather than being
exclusive to the empirically successful average-policy variant.

## Limits of this result

- This is ordinary 18 claims, four ranks, two cards per player, not 18e or 69.
- Labels still come from accurate terminal teachers. We have not established
  convergence of fully bootstrapped ReBeL-style training without those teachers.
- Average block deployment has an excellent measured policy here, but no general
  nested-solving safety guarantee. Full BR certifies this particular finite game.
- The depth-six opening has 31,180 public nodes. Its cost grows combinatorially
  with claim count. The transferable lesson is to improve useful search-boundary
  accuracy and deployment, not blindly use six exhaustive layers in larger games.
- These scores are deterministic full best responses, so sampling confidence
  intervals are inappropriate. Arithmetic precision and finite solver budgets
  are the relevant numerical qualifications.

## Practical settings identified so far

| Setting | Evidence and recommendation for this experiment |
|---|---|
| Deployment boundary | Carry each solved block to its boundary. Re-solving after every action was materially worse here. |
| Search depth | Depth six produces a very low exact gap; depth four is a useful harder learning benchmark. Depth two remains difficult. |
| Search iterations | 256 is sufficient for the depth-six result. Increasing iterations at inaccurate depth-two leaves did not help reliably. |
| Value data | Include beliefs encountered throughout the actual CFR solve, not just generic random PBSs or the final rollout path. |
| Value fitting | Warm-start; 50% fresh / 50% cumulative samples; cosine learning-rate decay; evaluate saved fits by the resulting policy. |
| Model size | A 512-wide three-layer model reduces prediction error, but the original 256-wide model already works at depth six. |
| Features | Rich conditional-claim features help fitting error; no isolated policy advantage has been established. |
| Hand loss | Switching to entirely uniform hand weights did not improve depth-four play: 2.309% versus 2.206%. |
| Model acceptance | For this exactly evaluable game, retain the incumbent unless full BR improves. Record rejected fits too. |
| Randomness evaluation | Report the number of hidden private seeds. A finite-mixture score is not the infinite-population algorithm's score. |

The implementation also tests an average-belief value-query variant inspired by
ReBeL Appendix I. It extrapolates counterfactual values between successive
linearly weighted average beliefs before the regret update. This is a diagnostic
variant with simultaneous CFR+ updates, not a claim to reproduce the paper's
certified algorithm. A fixed-continuation algebra test and an independent
simultaneous-CFR comparison test cover its implementation.
[ReBeL Appendix I](https://arxiv.org/html/2007.13544v2#A9).

The frozen rich-model test completed:

| Search variant | Depth | Updates | Exact gap |
|---|---:|---:|---:|
| Current-belief alternating CFR+ |2|256|12.055731%|
| Average-belief extrapolation variant |2|256|10.218425%|
| Current-belief alternating CFR+ |4|256|2.205921%|
| Average-belief extrapolation variant |4|256|2.209014%|

This does not justify replacing the working solver. It also does not rule out
average-belief training: the network was not retrained for that variant, and the
variant changes simultaneous versus alternating updates as well as leaf queries.

### Why this is not a “more GPU hours” conclusion

The first matched-depth-four refinement took 504 seconds: 151 seconds collecting
search queries, 57 seconds labeling them, and the remainder fitting plus repeated
exact policy evaluations. The fused teacher and batched policy builder make
these experiments affordable. But adding the wrong data, selecting a model by
the wrong metric, or running more iterations against inaccurate early values
can still make the policy worse. The direction of improvement matters more than
raw iteration count.

## Final solver-budget and handoff checks

With the same frozen rich value model, increasing depth-six CFR+ from256 to1024
updates improved the exact GPU gap from0.065586% to **0.016142%**. The latter
construction and full evaluation took60.24 seconds. P1/P2 defender win rates
against their respective exact best responses were53.72613%/46.25772%.
Independent CPU verification gives **0.0161431386%**, with defender win rates
53.72613080%/46.25772607%. The CPU/GPU gap difference is0.000001456 percentage
points. There are no invalid policy rows; maximum FP32 normalization error is
0.000000596. Verification is recorded alongside the final saved policy.

For the early oracle isolation, only the opening two public actions use
depth-limited CFR; after that the policy solves to terminals. Both versions use
64 trunk updates and64 updates for the deployed terminal continuations:

| Opening leaf service | Whole-game gap under average deployment |
|---|---:|
| Rich neural model |10.926258%|
| Terminal subgame solves,128 updates per query |10.331314%|

The oracle is approximate: its largest observed subgame gap was0.331933%, and
the128 leaf-service calls took199.34 seconds. This is much better supervision
than an unconstrained value guess, but not an exact oracle or a bound on every
off-support hand value. The result is strong evidence that better leaf fitting
alone does not repair this shallow average-deployment configuration. A final
controlled handoff check reused the *same* oracle opening solve, comparing its
average policy against privately sampled iterates and solving terminal tails
under each resulting belief. This avoided repeating the oracle solve for seeds.

| Same oracle opening solve | Exact whole-game gap |
|---|---:|
| Averaged trunk, then resolve |10.331983%|
| Hidden sampled trunk,8 seeds |5.355655%|
| Hidden sampled trunk,16 seeds |3.582893%|
| Hidden sampled trunk,32 seeds |3.391979%|

Thus handoff/deployment itself explains a substantial part of this oracle
example's error. It does not establish that the remaining3.39% is exclusively
network error: there is no network in this check. Finite trunk/terminal budgets,
approximate oracle values and finite seed population remain. Nor does this
experiment estimate the effect of neural errors in an otherwise identical
sampled configuration. The sound conclusion is that shallow search, training,
and deployment must be validated together; generic RMSE alone is inadequate.

## Recommended next use

For a reproducible strong PBS18 policy, use depth six,1024 updates, exact calls,
terminal solves when at most six raises remain, and carry each local strategy
to its boundary. Average deployment is the strongest measured configuration;
its safety here is established by full evaluation, not a general theorem.
The32-seed sampled policy is retained as a separate alternative.

For further *learning* research, depth four is the more informative benchmark:
it leaves enough difficult continuation work to test improvements. Keep the
incumbent unless exact BR improves; do not restart an indefinite depth-two
training loop with the same recipe. Before scaling, the unresolved priorities
are reliable shallower handoff, values on the deployed search distribution, and
bootstrapped targets that do not require full-terminal teachers. No evidence
here justifies declaring PBS/value learning incapable of working.

## Reproduction and preserved artifacts

```bash
python scripts/pbs18_search_audit.py \
  --model artifacts/pbs18_20261103/capacity_rich/model.pt \
  --out artifacts/pbs18_20261103/reproduce_depth6 \
  --only block_average --depth 6 --exact-tail 6 --updates 1024
```

- VM root: `/root/liars_poker/artifacts/pbs18_20261103/`.
- Best policy: `verified_rich_depth6_long/block_average_1024.pt`.
- Independent check: `verified_rich_depth6_long/independent.json`.
- Best depth-four refinement: `targeted_depth4/round01/fit/model.pt` and its
  `eval_depth4/block_average_256.pt`; round02 retained the same model.
- Hidden sampled alternative: `sampled_rich_depth6/block_sample_256.pt`.
- Local backup: `artifacts/pbs18_convergence_20261103/pbs18_convergence_compact.tar.gz`,
  **15,118,720 bytes (14.42MiB)**. Contains selected policies/value models,
  compact evidence, figure and per-file SHA256 manifest. No training datasets,
  giant continuation tables or resumable optimizer states were downloaded.
- Archive SHA256: `d0bc5d6730fb0f272d36a6b8360be682326402df3f725c33498ddf7d1a232d84`.
- [Machine-readable scores](../../data/pbs18_convergence_scores_20261103.json)
  and [independent best-policy check](../../data/pbs18_convergence_best_20261103.json).

The download was verified both against the VM archive hash and by streaming
every selected artifact against its manifest hash. No tensor deserialization
was needed on the laptop. No remote artifacts were deleted and no VM was stopped.
One cache regression originally demanded bit-identical FP32 results and failed
on a single-ULP difference; it now uses tight numerical tolerances while still
checking both policy and exact gap. All23 tests pass after that correction.
