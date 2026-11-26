# PBS numerical audit, complete terminal solves, and supervision redesign

14 November 2026. Follow-up to the
[plateau diagnostics](2026-11-14_11-35-00_pbs_plateau_diagnostic_plan.md).

![Measured terminal solve costs and B12 replay allocation](../../figures/pbs55_terminal_and_supervision_20261114.png)

## Scope

- Authorized now: numerical implementation audit/fixes and efficient complete-tail
  solver implementation, correctness checks and timing sweeps on GPU B.
- Discussion first: changing the training distribution, deeper frontier teachers,
  and restricted-game baselines. **These have not been enabled in a learner.**
- Both learners stay paused at A21/B12. Faulty GPU A stays stopped with its disk
  retained. No long training run or automatic resume is scheduled.

## Results at a glance

- **Supervision:** only 2.25% of extra query labels are at public plies 1–4,
  versus 80.6% of non-opening ordinary labels. Protecting early frontiers is
  a justified next design change; the precise allocation remains a proposal.
- **Terminal solving:** complete tails with 8/12/14 raises left cost roughly
  35 ms / 0.63 s / 2.55 s per PBS at 512 updates when batched. At 8 raises,
  this is faster than the measured four-ply neural path. Local exact BR checks
  give a stopping criterion that neural frontiers currently lack.
- **Numerics:** concrete cancellation/dtype issues were corrected in an opt-in
  path, but the longer neural stability gate still fails. A fixed exact-CALL
  control agrees closely. Do not declare numerical robustness solved.
- **Recommendation:** discuss protected, stronger early-frontier supervision
  and an 8–12-raise complete-terminal teacher. Keep restricted middle-game
  baselines separate from claims of full-game safety or exactness.

## 1. Supervision proposal: priority is not latest-claim order

Three different notions must be recorded separately:

1. **Public ply:** how many public actions preceded the PBS, counting both seats.
2. **Origin:** which search generated this neural query, including the shared
   opening, its source ply, and the query's depth within that search.
3. **Use:** its reach under the relevant average profile, and whether it was
   sampled through reach weighting or uniform legal exploration.

A four-ply opening frontier can already have a high latest claim. It still
influences the opening decision. Conversely, the actual claim index remains a
useful *cost* predictor for complete solving because it determines how many
raises remain. It should not by itself determine training importance.

### Proposed collection and labelling contract

- Reserve a separate reservoir for queries from the shared opening and the
  earliest subsequent searches; do not let later query counts evict them.
- Preserve the actual `(x,y,actor,last)` used by search, plus source/history,
  capture iteration, alternating phase and sampling provenance. Reconstructing
  a different posterior would change the supervised decision problem.
- Keep both likely branches and legal alternatives. A branch with little joint
  reach can still matter for a player's deviation, so full-reach weighting
  alone is insufficient. Retain the existing counterfactual hand-coverage floor.
- Allocate labelling quotas before grouping for GPU execution. Batch by compatible
  tree shape; interleave coarse quotas rather than rebuilding a graph per row.
- Give protected examples protected replay capacity and explicit fitting weight.
  Increasing capture alone will not help if fitting later washes it out.
- Maintain a fixed held-out panel scored by source ply, origin, actor and teacher
  quality. Do not choose a recipe solely by the moving global replay RMSE.

The previously discussed 55/30/15 split of labelling **compute** between
opening/early, middle and late sources is a starting proposal, not a chosen
setting or an optimum. We should also show the resulting numbers of examples:
cheap terminal labels can be numerous even with a smaller time allocation.

### Stronger frontier labels

A captured neural query is currently relabelled by a separate local search.
That is a legitimate opportunity to give it a stronger teacher than the network
prediction it replaces. Proposed teacher order:

1. Complete terminal solve when affordable, with an exact local BR-gap check.
2. Broader/deeper bounded search otherwise, with a converged local solver budget.
3. Preserve legal-action coverage when using selective depth; do not turn the
   guide policy's low probability into an unsupported-action exclusion.

“Deeper by default” should be conditional on measured cost and source importance,
not a promise to build a complete four-ply tree at every early frontier. The
remaining action count may still be large after many actual plies. Also, a
different deeper teacher that retains neural leaves is not an exact oracle.

## 2. Numerical implementation work

Added opt-in `stable_numerics` to generic and specialized CFR-AVG engines:

- Stable linear correction `F_t + (t-1)/2 * (F_t-F_(t-1))`.
- Centered action advantages, normalizing the probability sum explicitly.
- Subtract the advantage before adding it to accumulated regret, avoiding
  `(regret + large_value) - large_value` cancellation.
- A candidate local roundoff rule discards advantage increments within eight
  machine-epsilon units of the local action-value scale. It is **not** a fixed
  absolute regret cutoff and never truncates accumulated regrets.
- Tree degree/uniform construction now retains the deal tensor's dtype, so a
  float64 reference does not silently begin with float32 uniform probabilities.

Historical search defaults remain legacy arithmetic. This preserves the meaning
of saved A/B policies while the candidate is tested. No model representation,
output constraint, sampling rule or fitting objective has been changed.

The final local CPU suite passed **20 checks**, including terminal backup parity,
own-reach averaging, sampled/current versus average-belief coupling, selective
forest behavior, and scale invariance of small-reach advantages. These small
tests validate arithmetic independently of the trained network.

### GPU gate: important remaining sensitivity

The real B12-network gate also tests both actors, float32/float64, single versus
batched PBSs, eager versus CUDA graphs and repeated reset/run cycles. Graph
execution and resets agree exactly in the completed comparisons. Nevertheless,
some neural-backed solves remain sensitive to batching or implementation order,
even with the candidate arithmetic. **Do not treat the stable candidate as fully
validated or claim that all numerical issues are fixed.** A first-divergence
trace was used to distinguish rounding at ties from a logical discrepancy
or unstable feedback through approximate neural leaves.
Actor1 cases swap the saved factors to exercise the opposite orientation; they
are synthetic numerical test inputs, not a measured actor1 visitation sample.

## 3. Complete terminal solver

`scripts/pbs_terminal_solver.py` implements a complete conditional public-belief
game with every remaining legal raise and exact CALL outcomes. It uses no neural
network. CFR+ still approximates the equilibrium; `Tree.evaluate` computes exact
best responses within this conditional game to assess convergence.

Efficiency changes:

- Group CALL matrix contractions by claim across all depths.
- Compute only the opponent reach needed by each alternating update.
- Accumulate one pre-update, linearly weighted, own-reach average; terminal
  solves need no second set of average-belief leaf queries.
- Capture the fixed update in a CUDA graph and batch independent PBSs.
- Sweep batch sizes under a memory cap and record setup separately from updates.

Complete-tree node count is `2^remaining_raises`. The initial 5090 sweep reached
14 remaining raises before an SSH proxy disconnect stopped its attached process.
Completed results were saved. GPU B remained healthy; subsequent finite probes
run under a detached supervisor with time limits and no learner resume.

Measured best batches at512 updates (update cost only):

| Raises remaining | Public nodes | Best measured batch | Seconds per PBS, amortized updates | Single-PBS seconds |
|---:|---:|---:|---:|---:|
| 4 | 16 | 2,048 | 0.00184 | 0.65 |
| 6 | 64 | 512 | 0.00802 | 0.90 |
| 8 | 256 | 128 | 0.0346 | 1.17 |
| 10 | 1,024 | 32 | 0.149 | 1.48 |
| 12 | 4,096 | 64 | 0.630 | 2.10 |
| 14 | 16,384 | 16 | 2.55 | 3.72 |
| 16 | 65,536 | 4 | 10.40 | 11.46 |

These amortized numbers are not single-request latency. Most are projected
from64 timed updates; separate512-update quality runs confirm the scale. The
full sweep includes batches up to8,192 for cheap tails and16 remaining raises.
The highest attempted batch was not always fastest: at4 raises2,048 beat8,192;
at8 raises128 beat512. Memory caps skipped oversized candidates before allocation.
Inputs use saved B12 range factors; where an exact last-claim group was absent,
the nearest saved group supplied a synthetic timing workload, explicitly marked
`matched_last=false`. Such cases do not establish real-play frequency.

On eight actual index54 PBSs (14 raises remaining),512 updates produced local
gap values between0.00089% and0.00967%. These are conditional exact BR gaps,
not whole-game exploitability, and do not by themselves establish safe policy
replacement. Network-free terminal labels are the immediate use under study.

At128 updates, maximum local gaps on the eight-position timing panels were
0.0310%,0.0201%,0.0598% for10/12/14 remaining raises, respectively. This suggests
an initial128 updates plus a local gap check, continuing difficult cases, could
be much cheaper than always doing512. This adaptive stopping policy has not yet
been integrated. The small panels are not a guarantee for arbitrary beliefs.

For1,000 labels,512-update compute alone is approximately35 seconds at8 raises,
10.5 minutes at12,42.6 minutes at14, and2.89 hours at16. That supports a cost-aware
terminal teacher, not unrestricted exact solving at every neural query.

## 4. Restricted complete games in the middle: discussion only

At a PBS reached after6-8 public plies, there can still be dozens of legal raises.
Complete expansion may be infeasible despite the long history. A smaller public
action menu could instead be solved all the way to terminal CALLs. Keeping
8/10/12 future claims gives256/1,024/4,096 public nodes, regardless of how many
claims the original game allows. The existing terminal timings therefore give
a first computational estimate; no restriction has been added to actual play.

For a useful first baseline experiment:

- Always retain CALL and choose the public claim menu without access to either
  actual hidden hand. Avoid interpreting nearby claim indices as strategic
  similarity. A union of plausible moves across supported hand types and
  categories is more meaningful.
- Freeze the menu for the local solve. Changing it discontinuously with every
  tiny belief change can create another unstable value function.
- Compare the restricted-game values with CALL and stronger full-action labels
  on the same PBSs. Use it as an input or a baseline plus learned correction
  before trusting it as the final continuation value.
- Restricting both players generally gives **neither an upper nor a lower bound**
  on the original game's value. It can remove important bluffs, responses and
  signalling choices. A small restricted-game gap says nothing about omitted
  actions without additional checks.

This is potentially useful because it supplies a strategically consistent
multi-action baseline with exact terminal outcomes. Its bias and extra cost must
be measured; it is not automatically better than the very cheap CALL baseline.

## Artifacts and status

Remote: `artifacts/pbs_numerical_review_20261114/` on GPU B58333403.
`before_sources.tar.gz` preserves the pre-edit implementations. Finite supervisor
`scripts/run_pbs_numerical_review.py` writes per-stage logs and status, and never
restarts learning. Later finite probes are under `final_v2/` and preserve the
earlier failing results. The final compact results archive is44,111 bytes with
SHA256 `e4b86806fa4a39e90dcbf2711c97c77778d0bd8f7e896c391b9b45c630a28a0e`;
it contains no full model or replay download.

## 5. Public-ply coverage: direct audit of the saved B12 replay

This counts retained replay rows, **not the fraction of games visiting a ply**.
Public ply counts actions by both seats combined. If 'six moves each' means12
public plies, it belongs in the9-12 bin, not the5-8 bin.

| Public ply | Ordinary labels | Extra query labels | Median raises left: ordinary / query |
|---|---:|---:|---:|
| 0 | 12 | 0 | 69 / - |
| 1-4 | 22,049 | 2,054 | 39 / 14 |
| 5-8 | 5,253 | 81,842 | 28 / 8 |
| 9-12 | 53 | 7,356 | 10 / 2 |
| 13+ | 1 | 55 | 2 / 2 |

Only2.25% of the91,307 extra query labels are within the first four public plies.
About80.6% of non-opening ordinary labels are there. The labels serve different
purposes, so their distributions need not match, but the imbalance confirms that
our extra-query budget does not prioritize early-search accuracy.

Among retained ordinary labels at plies5-8,15.5% have at most8 raises left,
23.8% at most12, and27.3% at most14. Median remaining raises is28: it would be
incorrect to schedule complete solving for every position just because several
plies have passed. These percentages describe this replay, not deployment reach.

### Concrete proposed next data design, pending discussion

1. Preserve source public ply, full history, source search budget, capture
   iteration/phase, reach-versus-uniform origin and teacher settings through
   capture, labelling and replay. The existing replay keeps history but discards
   much of this provenance.
2. Reserve the shared opening's frontier queries separately. Give other early
   searches their own bucket; do not let tens of thousands of cheaper late
   queries determine the allocation implicitly.
3. Sample relevant branches using a mixture of average-profile reach and legal
   exploration. Preserve counterfactual hand coverage. A zero-probability branch
   can become the next profitable deviation, so reach alone is not sufficient.
4. Spend a protected part of **teacher compute** on stronger labels at those
   frontiers. Use full terminal solves when affordable; broader bounded solves
   otherwise. A high claim reached in the opening still belongs to this bucket.
5. Protect both replay capacity and minibatch sampling for these examples.
   Report target error and convergence separately by origin/public ply, alongside
   the existing aggregate metric. A common evaluation panel should not silently
   change teacher budgets between comparisons.

I would first improve the teacher at the opening frontier rather than expand the
opening itself again. This directly improves the continuation values on which
the existing opening search depends. No collection, quota or fitting change from
this proposal has been implemented.

## 6. Numerical follow-up: findings and limits

The first failing float64 trace isolated a real cancellation event: on update2,
one solver produced action values around+8.08e-28 and the other-8.08e-28, after
subtracting much larger operands. Regret matching amplified these into different
pure/mixed choices. Measuring roundoff only relative to the tiny *result* missed
the issue. The candidate now also measures cancellation against the operands.

This reduced the worst generic-versus-specialized weighted value discrepancy in
the six64-update float64 comparisons from0.01148 to0.00001664. CUDA graph/eager
execution and reset/repeat comparisons remained exactly equal. Nevertheless,
float32 still had substantial disagreement at some positions. A successful
process exit is **not** a passed numerical-equivalence test.

An additional isolated implementation splits each frontier CFV into exact CALL
plus learned residual. The CALL part is linear in opponent realization reach,
so its CFR-AVG finite difference can be replaced algebraically by a direct CALL
backup using the current profile. Only the residual needs differencing. Tests
verify this identity at depths2/3/4 and for both actors. This is a numerical
decomposition of the same baseline, not a different training target.

The split is currently diagnostic-only. Historical A/B policies still use their
original arithmetic by default; no saved model has been replaced.

### The longer test changes the conclusion

At64 updates, CALL decomposition plus float64 reduced the worst weighted
generic/specialized discrepancy on the failing index35 panel to1.38e-7.
However, at512 updates, actor0 again diverged: weighted value RMSE0.01204,
maximum conditional value difference0.16209, and maximum root action-probability
difference0.49198. Single-versus-batch also diverged (weighted RMSE0.00310).
Actor1 was also sensitive: implementation weighted RMSE0.02670 and
single-versus-batch0.00498, with maximum conditional differences0.19424/0.04782.
Those are comparisons between computations, **not exploitability or win rates**.

Keeping solver arithmetic double while leaving neural inference float32 did not
reliably cure the problem either: the64-update actor1 implementation comparison
had weighted discrepancy0.01509. Merely changing arithmetic precision is not a
sufficient demonstrated solution.

The final control sets the learned residual to zero, leaving exact CALL
continuations in the same search. At512 updates in float32, maximum conditional
value disagreement was8.42e-7 between implementations and2.98e-7 between batch
sizes; weighted RMS was at most1.51e-7. This is strong evidence that the learned,
belief-dependent continuation feeds back into the long-solve sensitivity. It
does not prove every neural branch is logically correct or that more precision
can never help. It does show that repeated epsilon adjustments are not an
adequate validation strategy.

**Current gate: terminal solving passes its arithmetic and local-gap checks;
general neural-backed search is not yet certified numerically stable.** The
opt-in arithmetic fixes are retained for reproducibility, not promoted to the
production learners. Exact repeatability at fixed shape remains different from
insensitivity to batch shape and implementation order.

Next numerical work should use the saved failing PBSs as a regression panel and
test local-value consistency/sensitivity, not choose a threshold until all
policies happen to match. Possible controlled experiments include damping the
belief/value feedback or regularizing near-indifferent regret matching. These
would be explicitly named algorithm changes, and should be judged by target
quality and playing strength rather than advertised as exact arithmetic fixes.
No such change has been applied in this task.

## 7. Same-PBS complete versus neural search timing

Eight PBSs per batch,512 updates, RTX5090; neural refresh4. Neural times are
projected from64 updates, including the final target extraction in that timed
measurement; complete times are measured512-update runs. Setup is excluded.
The12-raise panel reuses nearby saved beliefs and is synthetic at its claim index.

| Raises left | Two-ply neural, batch seconds | Four-ply neural, batch seconds | Complete terminal, batch seconds | Exact terminal scoring seconds |
|---:|---:|---:|---:|---:|
| 8 | 0.480 | 2.395 | 1.273 | 0.075 |
| 12 | 0.501 | 3.867 | 5.186 | 0.144 |
| 14 | 0.527 | 5.030 | 20.834 | 0.190 |

Complete solving at8 raises was1.88x faster than this four-ply neural path;
at12 it cost1.34x as much, at14 it cost4.14x as much. Two-ply search remained
cheaper at all three sizes. These are timing comparisons, not matched-strength
policy results. They support an initial full-terminal teacher cutoff around
8-12 remaining raises, with14 used selectively, instead of a mandatory
four-ply neural cutoff even where the complete game is affordable.

### Restricted games: recommended first use

A frozen public menu of8-12 future claims could make a middle-game terminal
teacher affordable at similar table sizes. It would be a **biased restricted
game target**, unlike complete terminal solving, and must retain CALL. Choose
claims using public beliefs and a union over plausible private hands/categories;
do not condition the common tree on the actual dealt hand, or equate adjacent
claim numbers with strategic similarity.

The economical first use would be additional supervised labels or an occasional
stronger local solve. Recomputing this baseline inside every neural query could
cost more than the search it is intended to improve. Using it as a value baseline
would require its own explicit refresh/caching contract and evidence that it
reduces prediction error enough to justify the cost. This remains a proposal.

## 8. Completed work and remaining decision

- Both learners remain paused atA21/B12; GPU A stopped with disk retained,
  GPU B available. No new learning run, quota changes or restricted-game policy.
- Twenty CPU tests passed; GPU comparisons cover both actors, eager/graph,
  reset, batch shape, float32/float64, real frozen B12 values, complete terminal
  payoffs and a zero-residual control. Passing unit tests does not override the
  explicitly failed long neural-sensitivity gate.
- Complete solver groups CALL contractions across depths, uses alternating
  counterfactual reaches and linear own-reach averaging, CUDA graphs and tuned
  batches. It rejects invalid/impossible PBS factors and reports solve, setup and
  scoring time separately.
- Code/results are under`artifacts/pbs_numerical_review_20261114`; source archives
  preserve the original implementation and each diagnostic revision. No model,
  replay, checkpoint or other experiment artifact was deleted.
- Final44,111-byte results archive downloaded and SHA-256 verified on the laptop;
  extracted JSON files include all failing and successful checks. Final local
  source archive SHA-256:
  `2964cda0390e0919829d768e3efd4c45f99e748d63cba7738d467c85cdaf3dba`.
- The immediate discussion is how much teacher compute to protect for the
  opening/early frontiers. My recommendation is to prioritize that allocation
  and verified terminal teachers before paying for larger opening trees again.
