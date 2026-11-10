# 2v5: repeated local search with a learned belief-value boundary

## Question

Can a short, whole-game search/value-learning loop improve a saved hybrid
policy against a fresh D1 responder, without building another complete frozen
continuation column? User requested an ambitious, low-compute playable test.
No additional baseline training/control arm is run.

## Status

Completed on continuation VM 58333403 on 2 November 2026. Production meta work
was safely paused during construction of `d1_p1_04`, then resumed after both
bounded pilots. Other GPUs untouched. No pilot policy was promoted.
Pilot output: `artifacts/showdown_2v5_meta_20261031/belief_search_20261102/`.
The trace, progress JSON, initial network and rolling final network are saved.
Results below are negative; training loss is not exploitability.

## Playable policy

At every public decision, solve two public actions using 16 simultaneous CFR+
updates and linear strategy averaging. All legal raises and all private hands
are retained. CALL payoffs and the forced call at the highest claim are exact.
The remaining leaves query a small value network with public history, both
seat reach vectors, actor, and exact current-claim truth probabilities against
the opponent range. Outputs are signed continuation values for every hand of
both seats. The chance kernel retains card removal; reach vectors are not
treated as independent posterior marginals.

Regret backups convert conditional neural values into counterfactual values
using the opposite player's reach and the exact deal kernel. The root strategy
is initialized from the saved hybrid; small positive initial regrets are scaled
by counterfactual mass. Search can change both opening and later play.

For evaluation, each public prefix's range is reconstructed from the search
policy's own earlier average strategies for both players. This defines a fixed,
history-based policy whose responses can be independently queried by D1. No
actual opponent hand is used. A public-state cache avoids duplicate solves.

**This is unsafe average-policy resolving, not ReBeL's sampled-iteration safe
handoff.** It also uses approximate learned values and short local solves. No
safety or equilibrium guarantee is claimed. Local solutions can disagree across
successive roots; whole-game evaluation is essential.

## Initialization and training

- Source: the existing 2v5 meta experiment's `baseline` hybrid policy pair.
- Sample games with 10% uniform-legal exploration and matching range updates.
- Select 256 public-position/range examples from all game depths.
- Initialize values using every compatible deal (4,896) and two frozen-policy
  rollouts per deal. Integrate by hand using exact chance and supplied ranges.
- Fit the 256-wide, two-hidden-layer network for 600 minibatches.
- Sweep opening-search batches 1, 2, 4, 8, 16, with four CFR updates per timing.
- Run approximately five minutes of search/value training: solve 64 sampled
  roots per round, add search root values to replay, fit 100 minibatches.
- Every second round collect eight new exploratory games using repeated search.
  Their initial replay labels are current-model predictions; later sampled
  solves replace that weak supervision with search-derived targets. This is a
  minimal pilot replay scheme, not a mature data-balancing recipe.

Frozen-policy rollouts initialize the model only. The search boundary then uses
the value model, not B or the source hybrid's forced continuation. No recursive
solve is invoked inside each leaf query.

## Evaluation and limits

Fresh D1 must query the actual search target, including hypothetical raised
histories. The initial timing-sized evaluation is 64 games per attacker seat,
with conditional opponent-hand marginalization and a 240-second evaluation
budget. This is intentionally a feasibility/large-effect probe: its confidence
intervals cannot resolve a small gain. The same sampled deals are used for the
saved hybrid reference. The pilot logs incomplete evaluations explicitly rather
than substituting a responder against the original hybrid.

Five minutes refers to improvement training; initialization, tuning, and
evaluation have separate measured costs. The wall limit is checked between
rounds, so one round can overrun slightly. The network plus source-policy path
and search-update count define a reconstructible policy; the source artifact
must be retained alongside the network.

## Implementation and checks

- `scripts/showdown_belief_search.py`: range-conditioned network, batched local
  CFR+, reconstructible repeated-search policy.
- `scripts/run_showdown_belief_pilot.py`: bootstrap, training, timing and D1.
- `scripts/deploy_showdown_belief_pilot.py`: isolated deployment to paused VM.
- `tests/test_showdown_belief_search.py`: serial/batch agreement, conditional
  zero-sum consistency with an exact leaf oracle, per-hand terminal decisions,
  zero-support handling, gradients, independent deal-enumerated backups.

Initial tests caught a PyTorch advanced-indexing axis-order error before VM
launch; corrected by indexing adjacent action axes. Three initial tests passed
locally and on the VM; independent deal-enumeration coverage was added next.

## Initial timings

- Bootstrap positions plus all-deal rollout targets: 4.65 seconds; fitting
  included: 9.62 seconds. Source-policy loading took another approximately 5s.
- Opening searches, four updates: batch 1/2/4/8/16 achieved approximately
  47/106/163/203/220 roots/s. This is a timing sweep, not convergence evidence;
  batch 16 was the largest tested and is not established as the hardware limit.
- Training's 16-update solves took roughly 1.6--1.9s for 64 mixed-depth roots
  grouped by latest claim/actor, plus approximately 0.7--0.8s fitting.
- Independent explicit-deal backup test also passes locally (four tests total).

## First pilot: negative result and correction

The first five-minute run completed 110 rounds / 7,040 training-root solves,
plus search used to collect exploratory games. Total elapsed including load,
bootstrap, fitting, batch timing and both-seat evaluation was 366 seconds.

These are **defender** win rates against each policy's own fresh D1, on 64
games per seat. Brackets are approximate 95% sampling intervals. These small
evaluations establish a gross regression, not small policy differences.

| Policy | P1 win rate | P2 win rate |
|---|---:|---:|
| Source hybrid, same sampled deals | 34.73% [25.48, 43.98] | 67.61% [61.02, 74.19] |
| Search with initialization network | 4.81% [2.40, 7.21] | 10.71% [6.57, 14.85] |
| Search after five-minute training | 5.62% [0.83, 10.41] | 43.41% [37.48, 49.34] |

Fresh D1 for the trained policy took 22.7s for P2 and 28.6s for P1, with 3,829
public roots searched cumulatively. The original policy is scored only as a
reference; it did not receive a separate training-control allocation.

### Learned zero-sum inconsistency

An audit found that the two independently learned value heads did not preserve
zero-sum consistency under their supplied belief. The root search's predicted
signed utilities summed to +0.4134 at initialization and +0.3825 after training,
instead of zero. This is a defect in the approximate boundary, not evidence that
the underlying zero-sum game benefits both players simultaneously. Exact-leaf
oracle backups pass independent deal-enumeration tests, including asymmetric
hand counts and multiple raises.

A corrected second five-minute run completed in
`belief_search_zero_sum_20261102`. Its network outputs are shifted by their
joint-belief-weighted mean residual and commonly scaled if necessary to retain
the [-1,1] utility bounds. This enforces zero-sum consistency at each queried
belief; exact forced-call values still bypass the prediction. It does **not**
make the predictions accurate or make unsafe handoff safe.

Seven tests now cover the core, including learned-boundary and backed-up root
zero-sum consistency, asymmetric backups, and history-query order invariance.
The original networks/results are preserved; checkpoint metadata records which
projection is used so old policies are not silently reinterpreted.

## Corrected pilot result

The second run completed **88 rounds / 5,632 training-root solves** in 302.9s.
Total elapsed including initialization and evaluation was 380.8s. Fresh D1
took 33.2s for P2 and 26.5s for P1, with 3,730 public roots searched in total.

| Corrected policy | P1 win rate vs own D1 | P2 win rate vs own D1 |
|---|---:|---:|
| Five minutes, zero-sum boundary | **8.48% [2.73, 14.23]** | **44.12% [38.74, 49.50]** |

![Fresh D1 comparison for source and search policies](../../figures/showdown_belief_search_20261102.png)

The projection fixes a real internal inconsistency, but does not rescue this
recipe. Differences between the two trained pilots are too small relative to
these intervals to establish an improvement. Both are substantially worse than
the source hybrid. Do not use these 64-game reference scores to replace the
high-precision source-policy scores in the Showdown progress table.

### What we established

1. **Compute feasibility:** whole-game repeated two-action search with a neural
   boundary is implementable at modest cost. It is not necessary to recursively
   expand every leaf or build a full continuation table for this policy.
2. **This learning recipe fails:** 256 bootstrap roots and a few minutes of
   self-generated value targets do not produce a competitive policy here.
3. **Arithmetic checks are useful but insufficient:** seven targeted tests pass,
   including exact-oracle backup comparisons and range reconstruction. They do
   not establish that learned values are accurate, local solving has converged,
   or average-policy handoff is safe.
4. **The initial boundary was already inadequate:** search before improvement
   training was very poor. The training loop substantially recovered P2 from
   that starting point but did not recover source-policy performance.

The likely issues include inadequate coverage of the beliefs actually queried
by search, bootstrapping from inaccurate targets, short local solves, and unsafe
composition. This experiment does not separate those causes. In particular,
the zero-sum correction was necessary internal bookkeeping, not a demonstration
that value accuracy or handoff is now correct.

A useful next investigation would keep the same whole-game evaluator and
inspect values on the leaf beliefs/actions selected by search, together with a
local-update-count sweep. Do not simply extend this training loop overnight.

## Retained artifacts and operations

- Both VM output folders retain `bootstrap.pt`, `latest.pt`, `trace.jsonl`,
  `summary.json` and logs. The original pilot also has raw initialization replay
  scores and the opening inconsistency audit.
- `load_search_policy` reconstructs a saved pilot from its network, projection
  flag, source-policy path and search-update count. Its source hybrid must remain
  available; a network checkpoint alone is not a self-contained policy archive.
- Compact scores are saved locally in
  `docs/data/showdown_belief_search_20261102.json`; PNG/SVG figures accompany them.
- `finish_showdown_belief_pilot.py` verified completion and lock release, removed
  the pilot's pause markers, and restored the main continuation queue plus its
  existing long-solve and later-meta follow-ups. Production resumes at the saved
  `d1_p1_04` progress. No continuation columns or production policies were changed.
