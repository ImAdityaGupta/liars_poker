# Small studies of whether and how SoG-inspired learning improves play

## Latest results: 23:10 UTC

**The larger-data cycle improved the measured own-D1 gap.** It is the third
learning update of the explicit CALL-or-learned-matrix continuation model,
resumed from cycle 2. This is a fitted continuation-game model, not the earlier
unconstrained two-head neural value network. Each policy below faces its own
fresh D1 with the same normalized evaluator; these are not head-to-head scores.

| Policy | Public trajectories per seat | P1 win, 95% CI | P2 win, 95% CI | Own-D1 gap, 95% CI (percentage points) |
|---|---:|---:|---:|---:|
| Initial fitted continuation | 256 | 46.09% [45.24, 46.95] | 48.78% [47.57, 50.00] | 5.12 [3.63, 6.61] |
| Cycle 3: larger-data recipe | 128 | **47.88% [46.79, 48.98]** | **50.06% [49.08, 51.04]** | **2.06 [0.59, 3.52]** |
| Hybrid 152k calibration | 256 | 46.10% [45.02, 47.17] | 49.01% [48.28, 49.74] | 4.89 [3.59, 6.19] |

Gap is `100% - P1 win% - P2 win%`. It measures this approximate attack, not
exact exploitability. Public trajectories are sampled; compatible private hands
are integrated, with the same hybrid rollout control variate.

Using the matched first 128 trajectories per seat, cycle 3 reduces the initial
model's gap by **3.24 pp [0.83, 5.65]**. Its reduction relative to hybrid152 is
**2.31 pp [-0.13, 4.74]**: promising, but not a decisive superiority result.
These paired differences use equal sample counts, so their means differ from
subtracting the unequal-size headline panels. Intervals are exploratory and do
not adjust for the many ideas screened earlier in this study.

The larger cycle generated **4,096 labels**: 2,048 new search queries and 2,048
refreshed replay inputs, from 3,568 distinct public histories. Replay grew to
10,364 inputs. Collection took **3.0 minutes**, labels **20.5 minutes**, and
4,000 fitting updates **20 seconds**: **23.9 minutes** for collection and
training. The new-policy evaluation took another **21.5 minutes**, plus a shared
opening solve. The initial-policy 256/seat confirmation took **36.1 minutes**
of scoring. That finite queue completed successfully at **22:55 UTC**.
Following the user's approval, **five further cycles started at 23:49 UTC**;
see the live run below.

Original frozen-holdout RMSE improved **0.3182 to 0.3073**; fresh-target heldout
RMSE improved **0.3243 to 0.3032**. This supports continuing to test the learning
process, but does not yet establish a monotonic compute-to-strength curve.
Cycle 3 changes teacher batching and iteration budgets as well as label count:
the result cannot isolate the causal effect of more data. The next useful test
is repetition of this now-fixed recipe, with larger confirmations when warranted.

Numeric evidence: `artifacts/pbs_sog_learning_lab_20261121/scale_confirmation.json`.
The table and figure below include the new results.

## Live run: cycles 4–8, started 23:49 UTC

**Dashboard: [localhost:18813](http://localhost:18813).** Historical initial,
cycles 1–3, CALL and hybrid152 scores are included. The dashboard adds new
evaluations automatically and shows numeric per-seat CIs, own-D1 gap, fresh and
fixed-heldout errors, stage progress, timings and an estimated next-result time.
Charts support drag/scroll zoom, reset, and cycle/label-count/learning-time axes.
The 32-trajectory legacy cycles are marked separately. The dashboard is read-only.

The run resumes `matrix_cycles_mixed_large/checkpoint.pt`, retaining the fitted
matrices, Adam optimizer and replay. Five additional cycles follow the same
recipe as cycle 3: 12 self-play trajectories; 4,096 labels (half new, half
refreshed); 128–256 teacher updates; batch64 with claim bins of8; 4,000 fitting
steps; 4,096 opening/512 later played-policy updates; 128 own-D1 trajectories per
seat after every cycle. No depth, growth-selection or leaf-game capacity change
is part of this run. It finishes after cycle 8 for review.

The last full cycle took about49 minutes including evaluation setup, so the
initial estimate is roughly4–5 hours for the five cycles. Collection duration
and later search cost can change as the policy changes. The next-result time
on the dashboard is an estimate from completed large cycles, not a deadline.

Artifacts: `artifacts/pbs_sog_learning_lab_20261121/matrix_cycles_repeat/` on
VM61054688. Every cycle saves its policy and targets; the rolling checkpoint
contains optimizer and replay. `worker.json` records the exact command and
source hashes. Worker PID270482; dashboard PID270575; hidden local tunnel
PID11344. Disk had5.4GiB free at launch; the finite run is expected to add well
under1GiB. No existing artifacts were deleted. The previous production learners
remain paused.

Live browser validation passed: saved score values, all four charts, mouse-drag
zoom, preservation of zoom across refresh, alternate horizontal axes, historical
panel toggle and narrow-screen layout. The worker reached12/12 collection games
with12,244 captured queries at23:55UTC before teacher labelling.

### Depth discussion — proposals only, not implemented

The current two-ply base already has selected branches at4/6/8 plies. A full
four-ply opening would increase *coverage*, while a larger selective budget
would concentrate extra work. These are distinct tests. The new coherent leaf
model warrants revisiting depth even though older neural/GSG depth studies were
mixed; those studies changed both continuation behaviour and solver details.

First freeze a promising new checkpoint. Compare its current search with a
four-ply opening, keeping later search fixed; then study deeper later searches
separately. Both should preserve the explicit frontier averaging and specify the
same root-gadget handoff semantics. Measure solve time and peak memory before
choosing the evaluation budget. Opening cost is amortized across games, but full
four-ply enumeration is much larger than the current sparse tree. Terminal solves
earlier in the late game and selective expansion in the middle are subsequent
cost/strength tradeoffs. No implementation or timing run for these changes has
been authorized in this turn.

The richer two-player frontier game remains on hold. First establish whether
the current representation improves across repeated fixed-recipe cycles; this
gives a clean reference for any later capacity increase.

## What the promising policy actually is

Implementation checked against `pbs_sog_matrix_value.py`,
`pbs_sog_explicit_choice.py`, `pbs_sog_fast_choice.py`, `pbs_sog.py`, and
`run_pbs_sog_matrix_cycles.py`. The evaluated candidate is
`matrix_cycles_mixed_large/policy_02.pt`: the third learning update, after the
initial fit and two smaller updates. No new experiment was launched for this
explanation.

### The learned object: a small artificial continuation game

For each latest claim, store one matrix indexed by **acting player's hand ×
other player's hand**. In this symmetric 5v5, six-rank game there are 246 hand
types and 69 claims: 4,175,604 fitted coefficients, about 16 MiB of float32 model
weights. This is a learned payoff table, not a table of action probabilities
and not an MLP that independently predicts two players' values.

The matrix's utility is the exact CALL payoff plus a fitted correction, bounded
to [-1,1] for search. At an unexpanded frontier, the acting player chooses:

1. **CALL:** settle the current claim using the exact game rules.
2. **CONTINUE:** end this *artificial local game* with the learned matrix payoff.

CONTINUE represents the omitted future. It is not a legal extra action in the
real game, a rollout of B/hybrid, or a fixed legal continuation policy. The real
agent only chooses ordinary legal moves and searches again later.

The search never sees the opponent's actual private hand. For each possible own
hand, it averages a matrix row over the opponent's current range with deck
compatibility. If the actor chooses differently with different hands, the other
player's value includes exactly that same hand-dependent choice. Both players'
values therefore describe one zero-sum game. Different ranges produce different
values and decisions even though the matrix coefficients stay frozen.

### How it chooses real moves

The current search starts with **all legal actions for two public plies**, then
has two growth passes, each preceded by 16 CFR+ selection updates. It spends up
to 4,096 additional public edges on reachable branches, with a small exploration
floor, in two-ply extensions up to depth 8. This version uses reach-based
selection, not the earlier proposed deviation mixture. All 246 private hands
are retained. With at most 10 larger claims remaining, it expands to terminal
CALLs instead of using artificial continuation leaves.

After growth, the fixed tree gets **4,096 CFR+ updates at the shared opening,
512 at subsequent solves**. The frontier CALL/CONTINUE choices have their own
regrets and their own reach-weighted, linearly weighted strategy averages.
Recomputing a greedy frontier choice after averaging would be a different policy.
The agent plays its own-hand row of the final behavioral average, sampling the
ordinary action from that row. It does **not** sample a hidden CFR iteration.

The opening solve supplies P1's first action and P2's first reply. Later,
each player's new solve is anchored immediately after that player's previous
action, before the opponent's next response. One solve consequently covers all
possible opponent replies. The observed reply selects the applicable row.
This is a nested resolving policy, not the older fixed-depth block policy.

At each handoff, the previous solve supplies our updated hand weights and an
opponent value bound for every hand. A root opt-out gadget lets the opponent
choose the bound or enter the new search. Its entry choices determine an
opponent range inside the solve; we do not simply assume the opponent followed
a fixed B or hybrid strategy. These bounds concern the previous **approximate
continuation game**. They do not certify that the new real-game policy is safe
or globally unexploitable.

### What a learning cycle does

Freeze the current matrices; collect self-play searches and their actual
frontier queries, including counterfactual-relevant queries; choose new inputs
and old inputs to refresh. For each selected public belief state, solve a new
local real-action tree with the frozen matrices farther down. Evaluate both
players under the same averaged complete local strategy to obtain targets.
Then fit the matrices so their small continuation games approximate those
targets across many belief states.

The latest cycle used 12 self-play trajectories, 2,048 new queries plus 2,048
refreshed inputs, and 128 teacher updates extended to 256 when the restricted
game residual exceeded 0.01. Teachers were batched in groups up to 64 and shared
growth within claim bins. Four thousand Adam steps fitted the model using new
data and replay. The replay has 10,364 inputs. The initial labels came from
CALL-leaf searches; later cycles bootstrap from the current learned game.
Evaluation opponents supplied no training labels. Hybrid appears as a scorer
control variate, not as the policy being imitated.

Thus learning is intended to compress the result of additional real search
into a cheap leaf model. More rounds can extend what the leaves represent,
but approximation, target drift, and limited data can also undo gains. There
is no monotonic improvement guarantee.

### Next avenues, in priority order

| Direction | Why it matters | Clean first test |
|---|---|---|
| Repeat the current larger-data recipe | Establish whether compute reliably improves the model, rather than selecting one good checkpoint | Several fixed-recipe cycles, with held-out errors and own-D1 confirmations; retain all checkpoints |
| Spend more search on a frozen model | Separate model improvement from solver/tree-budget improvement | Vary later CFR updates and expansion budget separately, keeping opening/model/evaluation methodology fixed |
| Improve target quality and coverage | The teacher is approximate; low local residual does not certify correct omitted continuation | Audit fresh early queries with larger trees; compare current teacher with a stronger teacher on the same inputs |
| Enrich the artificial continuation game | Currently the opponent has no decision after abstract CONTINUE; the actor's value cannot model every response to its own range | Add a small opponent response choice between learned payoff matrices; retain explicit CFR and compatible values |
| Compress/payoff-share the matrices | Independent hand-pair entries become expensive as ranks and hand counts grow | Low-rank factors or a shared hand-feature model generating payoff entries, while retaining the same explicit game |
| Extend exact endings and selective depth | Exact terminal payoffs remove continuation approximation, and cheap matrices make broader search feasible | Time bounded terminal extensions and hand compression, then confirm actual policy strength |
| Transfer useful search into a hybrid policy | Hybrid remains a strong, cheap-to-play alternative | Distill improved real action distributions, then validate/retrain; do not assume imitation preserves exploitability |

The central hypothesis is that **learning a continuation game with mutually
consistent values is easier to use reliably in CFR than learning unconstrained
value vectors**. The current evidence supports investigating it, not declaring
general neural value learning inadequate. The one-matrix model is also quite
restricted: an opponent response after CONTINUE is a natural capacity extension.

## Historical interpretation at 21:23 UTC

**Interpretation update:** these are small recipe screens, not capacity limits
for neural learning. The CALL-floor adapter also had a numerical defect, fixed
at20:26 and validated on GPU at21:13; earlier floor results below retain that
provenance. The explicit continuation-game candidate is unaffected. Its repeated
learning curve is still unproven, so the next test increases labelled data and
confirmation sample sizes rather than declaring a winning architecture.

**Evaluation convention:** the numerical audit found only one changed hand
on an exact tie across16 real-policy contexts, with no skipped certain CALL.
Future panels normalize float64 reply rows and use earliest-action ties within
1e-12, matching the established tensor evaluator. Historical panels retain
their original convention; corrected whole-game confirmations are queued.

- More data helps prediction: the small model's original held-out RMSE went
  **.395 → .326 → .297**, from 1,024 labels, to 6,268, to 7,292 with targeted
  opening-query coverage. These are approximate teacher targets, not true values.
- The collector was dropping live counterfactual queries merely because their
  joint play probability was zero. This is a concrete coverage omission.
- The first fitted policies played substantially worse than the untrained CALL
  reference. More ordinary data alone did not repair this. Targeted coverage
  improved the point estimate, but still left a large weakness.
- Enforcing the acting player's legal-CALL value reduced the targeted model's
  own-D1 gap from **24.28 to 14.33 percentage points**, using identical weights.
  The paired estimated reduction is **9.95 pp [3.82, 16.09]**. This has not yet
  demonstrated superiority to the CALL-only reference (11.02 pp).
- Larger networks, a smoother output map, and the tested shared-hand decoder
  did not give an easy improvement. Exact player-swap augmentation also did not
  help at the matched fitting budget.
- Analytical CALL targets can be generated much faster. Simultaneous updates
  save time too, but have not earned adoption on convergence or strength.
- Raw regression before clipping, the tested modified CFR-AVG change, and
  derivative-consistency penalties did not provide an easy rescue.
- Two fresh-data learning cycles move the constrained model's own-D1 gap
  **15.34 → 14.47 → 12.88 pp**. The trend is encouraging but the intervals
  overlap; the CALL reference remains better on the current screen.
- A fitted fixed-payoff model converged locally but failed badly in whole-game
  play (75.18 pp gap). Consistency is not enough when the continuation is wrong.
- Adding an explicit legal CALL choice **and accumulating its strategy inside
  CFR** produces the strongest result so far: **5.29 pp own-D1 gap
  [3.14, 7.44] on 128 public trajectories per seat**. The first 32 gave 3.48 pp;
  the larger estimate supersedes that initial point estimate. This is promising,
  not proof of superiority to the historical hybrid or of low true exploitability.
  The matched CALL-only comparison now has128 trajectories/seat too: **11.97 pp
  [9.18,14.76]**. The paired estimated gap reduction is **6.68 pp
  [3.61,9.75]**. The smaller instantaneous-choice ablation gives8.71pp; the
  paired first32 comparison favors explicit continuation CFR by5.22pp
  [1.53,8.92]. These are exploratory comparisons across several tested ideas.
- Further finite tests include explicit continuation
  choices, more search with cheap leaves, and exact full-game training within
  a compact latest-claim policy family.
- Repeated learning is not established yet. The explicit-game model's first
  two updates scored2.93pp and5.15pp on32 trajectories/seat. Its original
  held-out RMSE improved.3331→.3272→.3182, but the second update weakened P1
  while strengthening P2. Wider confirmation will separate that tradeoff
  from sampling variation.
- The matched hybrid152 calibration passed action-value parity against the
  established tensor D1 path. On256 public trajectories/seat it scores
  P1 **46.099%[45.025,47.174]**, P2 **49.008%[48.280,49.737]**,
  gap **4.892pp[3.594,6.190]**. This is consistent with the historical hybrid's
  roughly5pp D1 gap. The candidate's5.29pp estimate is comparable within these
  intervals; superiority to hybrid has not been demonstrated.

## Purpose and budget

![Continuation-game improvement and uncertain repeated learning](../../figures/pbs_sog_coherent_learning_20261121.png)

### 20:28 UTC — isolated CALL-floor numerical issue and recovery

The message-model screen stopped **before training** at its fitting-versus-search
inference gate. The cause was the experimental actor-CALL-floor constraint:
when the other player's posterior was already at -1, a rounding-sized positive
mean adjustment was divided by effectively zero remaining room. Its clamped
ratio became one, potentially flipping off-support counterfactual hands from
+1 to -1. Feature differences themselves were below5e-7.

The fix bounds exact-CALL arithmetic to[-1,1] and ignores mean corrections below
16 machine epsilons before dividing by remaining room. This preserves the
constraint's zero-sum identity to numerical tolerance, rather than amplifying
roundoff. Four local tests passed, including saturated off-support hands.
GPU inference parity must pass before fitting proceeds. Future floor evaluations
have a distinct `floorNumerics2` tag. **Earlier floor-policy results retain their
old implementation and should not be interpreted as clean architecture tests.**
The explicit learned-matrix game and direct CALL reference do not use this
floor adapter; their reported results are unaffected by this issue.

The failed inference gate halted all dependent coordinators. Independent finite
speed studies have restarted, followed by mixed-claim batching gates, corrected
inference, same-evaluator hybrid calibration, and full learning/resume smokes.
No old production learner was resumed. The first matched opening benchmark
shows about1.6x improvement from skipping discarded opponent-backup calculations,
with bit-identical solver states; further batches are still running.

The completed CALL range-mixture screen scored P1 **44.404%[41.835,46.972]** and
P2 **48.243%[44.108,52.378]**, gap **7.353pp**,32 trajectories/seat. This is an
interesting small panel, not established superiority to the ordinary CALL
resolver; it changes both the range mixture and the opt-out construction.

User authorized approximately four hours of adaptive experiments starting
21 November2026 at13:10 UTC. The indefinite cold run stays paused. Preserve
its checkpoint/data and all older artifacts. No new rental or deletion.

**Scope extension at16:07 UTC:** the user reviewed the initial findings and
authorized continued autonomous research until **00:00 UTC,22 November**, unless
interrupted, including more ambitious ideas. The CALL reference remaining best
is the central concern. Continue finite, informative experiments and broaden
beyond fitting variants; require actual playing evidence before a long restart.

The objective is concrete understanding of target quality, fitting, generalization,
search cost and repeated improvement, rather than maximizing completed rounds.
GPU experiments will be finite; subsequent tests depend on observed results.

## Starting evidence

Paused cold collection:18 trajectories,6268 distinct candidate PBS inputs,
3354 at ply<=4. They are correlated search inputs, not independent games.
Fresh CALL-residual policy's own-D1 gap was11.02pp with about5.46pp95% half-width;
32 trajectories per seat took275 seconds excluding the shared opening. Thus
short strength screens are feasible, but precision must match the effect size.

## First screen

1. Verify that bypassing the zero-residual network produces bit-identical
   search policies and targets. Benchmark the resulting analytical CALL path.
2. Label1024 diverse saved inputs with a frozen CALL teacher,512 CFR updates,
   standard two growth passes and4096 additional edges. Check128,512 and2048
   updates on identical batches from three claim regions. These are approximate
   local targets, not true values.
3. Fit linear, one-hidden-layer128, and current three-hidden-layer512 correction
   models from scratch. Same2664 inputs, CALL baseline, projection, labels,
   history-grouped holdout and fitting objective; two initialization seeds.
   Record learning curves up to8000 inexpensive fitting steps.
4. Inspect the results before deciding which models deserve fresh own-D1 scoring,
   a stronger-teacher test, or small repeated collection/fitting cycles.

Neither H152 nor actual-policy D1 supplies training inputs or labels. Their
scores guide research choices, so these repeated screens are not an untouched
final test. No historical weights or replay seed the cold fits. Saved inputs
from the paused cold collection are used with their provenance retained.

## Interpretation rules

- Stable targets + poor training fit: investigate fitting/representation.
- Good training fit + poor history-held-out fit: investigate coverage/capacity.
- Better predictions + worse own-D1: inspect decision errors and bootstrap use.
- One good fit is not proof that repeated learning compounds.
- Compare wall time and strength together; smaller MLPs must be timed inside search.

## Artifacts

`artifacts/pbs_sog_learning_lab_20261121`: input labels, target-stability subsets,
compact fitted models, JSONL events and run log. Code is isolated in
`scripts/pbs_sog_learning_lab.py` and `scripts/run_pbs_sog_learning_lab.py`.
Findings and decisions will be appended below.

## 13:29 UTC — first findings and correction to the diagnostic

The selected1024 inputs span955 public histories. Public plies:
1:5,2:251,3:258,4:80,5:294,6:66,7:50,9:20. They come from the paused cold
collector; none have been selected against an evaluation opponent.

On eight saved inputs near claim20,256 updates, replacing the zero-correction
network with an analytical CALL adapter gave **bit-identical policies and
targets**, taking9.45s instead of12.74s (**1.35×**). This only skips features
and the MLP; it retains the original normalization/projection operations.
A more direct counterfactual CALL calculation is being tested separately.

**Diagnostic correction:** the batched teacher grows one shared public tree
for its batch. Selecting a smaller subset also changes the branch-selection
distribution. Comparing its labels with the original full batch would conflate
update budget and tree selection. That planned subset comparison is replaced
with a fixed-batch budget sweep, plus a separate batch-composition comparison.
The first complete label file will be retained before stopping that worker.
No training results or earlier policy artifacts are removed.

The local CALL-frontier gaps reported so far are mostly small. These measure
convergence within the approximate local game, **not whole-game exploitability**.
They do not establish that CALL values, growth selection, or learned continuations
are adequate. Those are separate questions in the following tests.

## 13:48 UTC — matched cold fits and target stability

![Cold fitting curves, with held-out histories and baseline references](../../figures/pbs_sog_small_learning_20261121.png)

The split has817 training rows and207 held-out rows, with every variant of a
public history kept on the same side. Both heads are scored in centered utility
units [-1,1], weighted by their blocker-corrected private-hand posteriors.
The fitting loss is half uniform-hand and half posterior-weighted Huber loss.

| Model | Parameters | Training weighted RMSE, two seeds | Held-out weighted RMSE, two seeds | 8,000 fitting updates |
|---|---:|---:|---:|---:|
| Linear | 1.31M | .0752 / .0730 | .4392 / .4377 | 41–42s |
| One hidden layer,128 units | .405M | .0572 / .0547 | .3953 / .4006 | 45s |
| Three hidden layers,512 units | 2.14M | .1368 / .1215 | .4270 / .4000 | 55–56s |
| CALL baseline, no fit | — | .7469 | .6846 | — |
| Half-mixture baseline, no fit | — | — | **.3173** | — |

These are predictions of the **saved approximate teachers**, not error against
true whole-game equilibrium values. All learned models substantially overfit;
the larger model also fits the training data worse than the smaller one. The
larger models have3.5–4.1% posterior-weighted training mass simultaneously clipped
outside a bound and wrong by more than.1, versus1.3–1.5% for the small models.
This motivates a matched smoother-output test, not a conclusion that clipping
explains every error. Target zero-sum discrepancies average only about3–4e-6.

### Matched teacher audit

| Latest claim / actor | 128 vs2,048 updates: weighted target RMS | 512 vs2,048 | 512-update local gap |
|---|---:|---:|---:|
| 20 / P1 | .01827 | .004314 | .000492 |
| 38 / P2 | .0000264 | .00000167 | .00000126 |
| 52 / P2 | .004512 | .000718 | .0000207 |

Eight identical PBS inputs were used at each budget. These are three small
groups, not a universal teacher-budget guarantee. At claim38, changing the batch
from8 to16 moved the first8 labels by only5.5e-7 RMS in this particular case.

At claim20, increasing expansion from4,096 to16,384 extra edges (512 updates
in both) moved targets by **.09162** RMS and the mean P1 game value by.03577
on average in absolute value. It cost18.21s versus10.97s on the direct CALL path.
Thus deeper continuation treatment changes this teacher much more than extra
CFR updates. The larger tree still uses approximate CALL leaves; it is not an oracle.

The direct counterfactual CALL algebra passed float32 and float64 checks and a
full-solve comparison (target RMS difference5.1e-8). It takes10.94s versus15.81s
for the normalized CALL adapter at512 updates, **1.45× faster**. This is additional
to avoiding the zero MLP; do not multiply timings from different budgets into
a precise end-to-end speedup.

### Next decisions

Fresh actual-policy D1 screens are running for the small and large models using
the baseline trajectory seeds. No strength claim follows from the fitting table.
Next finite studies: cheaper, more plentiful CALL labels with the original207
held-out labels unchanged; and the same fitting experiment with a smoother
bounded output map. The indefinite learners remain paused.

## 14:08 UTC — first complete playing-strength screens

Actual-policy D1 is constructed afresh against each deterministic average-policy
agent. Each panel uses32 public trajectories per seat, exact integration over
compatible private deals, and the same hybrid rollout action control. Seeds
match the cold baseline. This is D1 vulnerability, not full exploitability.

| Model | P1 win rate,95% CI | P2 win rate,95% CI | D1 gap `100% - P1 - P2` | Panel time, excluding shared opening |
|---|---:|---:|---:|---:|
| Untrained CALL reference | 43.235% [41.643,44.828] | 45.742% [40.520,50.964] | 11.023pp | 275s |
| Small, seed211101 | 35.474% [32.336,38.613] | 34.033% [27.524,40.542] | 30.493pp | 505s |
| Large, seed211101 | 32.470% [28.708,36.233] | 34.860% [30.761,38.959] | 32.670pp | 519s |

Both fitted agents deteriorated substantially. Small beats large on held-out
prediction error, but neither is a useful policy improvement yet. This is why
the experiment checks strength after a single fit instead of assuming that more
rounds will fix the problem. Follow-up tests distinguish more coverage, output
saturation, and changing teacher dynamics once neural leaves replace CALL.

### Coverage hypothesis: zero joint reach is not zero counterfactual relevance

Code review found that `capture_frontier` excludes every node with zero joint
reach. The search still queries some of these leaves: one player can have zero
current reach while the opponent factor is positive, so its value can enter a
counterfactual regret calculation. Their normalized input includes the actual
uniform fallback used by the existing inference path. An instrumented opening
will count these cases and save a sample; this is a hypothesis about missing
supervision, not yet a measured explanation of the strength loss.

The [SoG paper](https://arxiv.org/html/2112.03178v2) samples network queries for
recursive teaching and uses10% uniform-action exploration for poker. It also uses
simultaneous regret updates and a50/50 mixture involving the previous opponent
range in its resolving gadget. Our filter, alternating updates and unregularized
gadget are explicit deviations. These facts do not establish which deviation
matters here. A separate simultaneous-update prototype has passed independent
terminal-backup, convergence and gadget tests; GPU parity/timing remains to be run.

## 14:20 UTC — more data helps prediction, without needing a larger network

Collected the remaining 5,244 saved PBS inputs in **734 seconds (12.24 minutes)**,
giving 6,268 labels total. The new teachers used 128 updates, escalating to 512
when the local residual exceeded .01, with the direct analytical CALL leaf path.
The original 1,024 labels retain their original 512-update targets. This changes
the data recipe; it is not a bit-identical speed comparison.

The original **207 held-out inputs and targets are unchanged**. All new variants
of a held-out public history remain held out. Fits restart cold with the same
seeds, loss, batch size, learning rate and 8,000 updates.

| Model | Training RMSE, two seeds | Original held-out RMSE, two seeds | All 1,284 held-out rows |
|---|---:|---:|---:|
| Small, 1,024 labels | .0572 / .0547 | .3953 / .4006 | — |
| Small, 6,268 labels | .0764 / .0748 | **.3260 / .3285** | .3482 / .3552 |
| Large, 1,024 labels | .1368 / .1215 | .4270 / .4000 | — |
| Large, 6,268 labels | .0677 / .0748 | **.3435 / .3259** | .3302 / .3284 |

All errors use the same posterior-weighted utility convention as above. More
data reduces held-out error by roughly 18% for the small model and 18–20% for the
large one. The larger model is no longer clearly worse at fitting training data,
but it still gives no consistent advantage on the original held-out set.
Neither model yet clearly beats the unfitted HALF baseline's .3173 on that set.

This supports a data/generalization bottleneck. It does **not** show that the
expanded model plays better. The next fresh D1 screen will test that directly.
The targeted coverage audit will also retain actual rare-claim and zero-joint-
reach queries, to distinguish missing early inputs from insufficient density
within already represented inputs.

## 14:38 UTC — coverage omission confirmed; solver and output checks

![Data volume and omitted counterfactual query weight](../../figures/pbs_sog_lab_coverage_20261121.png)

In the CALL opening, 3,564–3,686 of roughly 5,578 frontier queries per captured
iterate had **zero joint reach but nonzero counterfactual reach**. They were
excluded by the existing collector. Their share of the audit's counterfactual
weight was 32.9–34.2%. In the first fitted small model it was 9.1–15.6%.
The weight is the sum of opponent compatibility masses, averaged over queried
hand rows. It is **not visitation probability, a fraction of games, or a proof
that every omitted leaf matters equally to the opening decision**.

This omission includes low-claim branches absent from the original data.
The audit preserved 3,468 distinct omitted inference inputs, plus positive-reach
samples for 5,310 total inputs. They use the actual normalization and uniform
fallback that the search queried. A bounded test is independently labelling
1,024 of these, then refitting the small model. The old 207 test targets remain
unchanged; new query histories have a separate held-out score.

### Cheap output/architecture screen

| Variant, original 1,024 labels | Training weighted RMSE, two seeds | Held-out weighted RMSE, two seeds |
|---|---:|---:|
| Small, existing projection | .0572 / .0547 | **.3953 / .4006** |
| Small, rational output | .1274 / .1055 | .4181 / .4142 |
| Large, rational output | .1477 / .1507 | .4347 / .4696 |
| Shared private-hand decoder | .1065 / .1066 | .4283 / .4219 |

Neither alternative helped in this screen. The rational map still saturates
when the baseline itself is exactly ±1; it is not a complete fix for lost
gradients. A separate raw-regression-loss test is queued: train baseline plus
raw correction, but continue to apply the same bounded projection at inference.

### Learned leaves change the convergence problem

At the eight claim-index-20 PBSs, the expanded small model's local frozen-leaf
gap was .03353 at 512 updates and .03235 at 2,048. Its targets moved by .02021
RMS. The claim-38 and claim-52 tests were much more stable. At the initial
opening, the first small model had a .14875 local gap after 4,096 updates,
versus .000046 for the analytical CALL reference. These are diagnostics in
the approximate local game, not whole-game guarantees.

Simultaneous updates passed independent terminal/gadget tests, bit-exact paired
leaf evaluation, and GPU graph/eager checks. At claim 20, 512 updates took
13.36s versus 18.61s for alternating updates (1.39× faster), but the local gap
was **worse**, .04772 versus .03353. At 1,024 simultaneous updates it was .04056
in 23.78s. The target's zero-sum discrepancy improved from 1.56e-4 to about
1e-8, as expected when both heads use the same profile. This is useful engineering
but insufficient evidence to adopt it for strength.

Next diagnostic: reuse the previously tested modified CFR-AVG finite difference
on identical fixed public trees and frozen networks. This tests whether querying
average beliefs settles the early local solve. It has no gadget and will not
silently replace the playable agent. The CALL-linear-leaf equivalence and
inspection-state preservation checks pass.

## 15:02 UTC — ordinary data scaling fails the gameplay check

The expanded small model's fresh own-D1 screen is complete:

| Frozen leaf model | P1 win rate, 95% CI | P2 win rate, 95% CI | Two-seat D1 gap |
|---|---:|---:|---:|
| Analytical CALL reference | 43.235% [41.643, 44.828] | 45.742% [40.520, 50.964] | 11.023 pp |
| Small, 1,024 ordinary labels | 35.474% [32.336, 38.613] | 34.033% [27.524, 40.542] | 30.493 pp |
| Small, 6,268 ordinary labels | 34.793% [30.869, 38.717] | 35.910% [31.673, 40.146] | 29.297 pp |

Each row uses 32 public trajectories per seat, with compatible private hands
integrated and action controls. The gap is `100% - P1 win% - P2 win%` against
the two separately constructed own-D1 attackers. It is an approximate attack
metric, not exact exploitability. The expanded panel cost 601 seconds excluding
the shared opening. These intervals cannot distinguish the two fitted models;
they can distinguish their large deterioration from the CALL reference.

### Targeted queries do improve prediction further

Added 1,024 labelled actual opening queries, including counterfactual-only
inputs. With 7,292 labels total and the same 8,000 fitting steps, the small model
achieves **.29667** posterior-weighted RMSE on the unchanged 207 original test
rows, and **.36252** on 209 held-out new-query rows. The expanded large model's
error on those new-query rows was .54692 before this addition. Training error
is .08513. Gameplay evaluation of the targeted small model is underway.

Exact seat-swap augmentation was also tested with paired histories kept in the
same split. It did not help at the matched 8,000-step budget; for example the
second expanded-data seed scored .35542 on the original test set, compared with
.32852 without augmentation. This is a negative result for this budget, not a
claim that symmetry augmentation can never help.

### What the next checks isolate

1. **Fitting through clipping:** regress the raw baseline-plus-correction values,
   while preserving the same bounded inference outputs. This can restore
   gradients for incorrect saturated predictions.
2. **Known decision constraint:** the acting player's subgame value cannot be
   below its legal immediate-CALL value. An inference-only projection enforces
   this while retaining bounds and posterior zero sum. Unit tests and a grouped
   GPU inference parity check protect the implementation; strength is unproven.
3. **Solver dynamics:** compare current-belief and modified CFR-AVG queries on
   identical trees with the same frozen network. This isolates the local solver
   from changes to data or topology.
4. **Value consistency:** an optional cheap derivative check asks whether the two
   learned conditional-value heads satisfy an envelope relation implied by an
   exact differentiable subgame value. Zero-sum projection alone does not enforce
   that relation. This is a diagnostic hypothesis, not an established cause.

All studies remain finite and sequential. The original production learners are
paused, and no evaluation opponent supplies training labels.

## 15:15 UTC — targeted coverage helps, but does not cure the weakness

![Prediction error versus actual-policy own-D1 performance](../../figures/pbs_sog_lab_strength_20261121.png)

The targeted model finishes at **P1 36.843% [33.195, 40.491]**, **P2 38.873%
[35.442, 42.303]**, a **24.284 pp** own-D1 gap. Its point estimate improves on
the ordinary-data models, but the samples are too small to establish the size
of that gain precisely. It remains substantially worse than the analytical
CALL reference. This is a useful distinction: the coverage omission is real,
and fixing it improves held-out prediction; it is not the whole explanation.

The raw-regression screen gives another negative result. On 7,292 labels the
small model reaches .31842 original-test RMSE, worse than .29667 with the old
projected loss. On 1,024 labels it fits training data to .03191 while test error
is .41260. Removing clamp-induced gradient loss does not by itself solve
generalization. The inference-only legal-CALL floor lowers those errors to
.30085 and .35915 respectively; its actual-policy test is queued separately.

### Paper comparison relevant to scale

The SoG poker implementation uses only three action types, with one sampled
raise size. It also learns a policy prior for expansion, mixes the gadget's
opponent range with its previous range, and supplements recursive search
targets with sampled game outcomes. Our full-action tree, reach-only expansion,
unregularized gadget and search-only labels differ in all four respects.
See [SoG: methods and supplement](https://arxiv.org/html/2112.03178v2).

My inference is that our much wider early frontier amplifies coverage and value
errors. This is a reason to measure early-search failures explicitly, not evidence
that action restriction or any particular paper component will fix them.

## 15:22 UTC — the averaging change is not a rescue for this fitted model

This comparison resets both solvers on **the same frozen public topology** and
the same expanded-data small network. Neither solve has a root gadget.

| Position / budget | Current-belief CFR+ local gap | Modified CFR-AVG local gap |
|---|---:|---:|
| Eight claim-index-20 PBSs, 2,048 updates | .03454 | .12147 |
| Initial opening, 1,024 updates | .13768 | .31196 |
| Initial opening, 4,096 updates | .11288 | .41212 |

Opening time is 94s versus 101s at 4,096 updates. The modified formula passed
the exact-CALL equivalence test and preserves its difference history during
inspection. This is nevertheless a negative result for its use with this
frozen model. The reported gap holds the final queried leaves fixed; it is a
local diagnostic, not the exploitability of the full nonlinear value service.
No production solver has been switched to this variant.

### A more structural hypothesis to test

For a differentiable exact subgame value `F(x,y)` in unnormalized reach factors,
the two counterfactual heads satisfy an envelope relation:
`CF1 = dF/dx`, `CF2 = -dF/dy`. A pair of arbitrary neural outputs can sum to
zero in expectation while violating this relation. We tested the derivative of
the public value implied by the network against its own predicted heads.

The exact-CALL control passes. The fitted models show substantial inconsistency,
but a naive conditional-value norm exaggerates it by dividing by nearly zero
compatibility masses. The follow-up uses **squared counterfactual errors divided
by the aggregate squared mass norm**, with half-uniform/half-factor hand weights.
It also records the original diagnostic for transparency. This avoids letting a
nearly impossible hand dominate merely through a tiny denominator.

A bounded fitting experiment keeps the same cold small network and inference
path, adding this consistency penalty at strengths 0, .1 and 1 for 4,000 steps.
Its four-step GPU smoke test runs first. It does not enforce convexity/concavity,
guarantee correct game values, or establish that this is the main cause of weak
play. It is a test of that hypothesis, with a matched no-penalty fit.

After these screens, a small end-to-end smoke test will check fresh self-play
query collection, independent teaching, fitting and own-D1 evaluation. The
finite-cycle sampler retains counterfactual-only inputs and batches its CPU
metadata transfers. An independent test confirms the zero-own-reach fallback
matches inference and that capture does not alter reach buffers.

## 15:32 UTC — enforcing the legal CALL option improves actual play

The same targeted-data model, with **no retraining**, scores:

| Inference rule | P1 win vs own D1, 95% CI | P2 win vs own D1, 95% CI | D1 gap |
|---|---:|---:|---:|
| Original bounded heads | 36.843% [33.195, 40.491] | 38.873% [35.442, 42.303] | 24.284 pp |
| Add legal-CALL floor | **41.742% [37.804, 45.680]** | **43.927% [41.428, 46.426]** | **14.332 pp** |

This is a 9.953 pp reduction in the gap's point estimate. The constrained panel
took 475s excluding its opening. It is the clearest actionable improvement in
the lab so far, but has not established an advantage over CALL-only. The
constraint raises the acting player's head to its exact CALL value where needed,
and lowers the other head to keep posterior zero sum and utility bounds.
It is a necessary condition on a subgame value, not a full realizability test.

With paired public trajectory seeds, the P1 gain is 4.899 pp [-.110, 9.908],
the P2 gain is 5.054 pp [1.510, 8.598], and their combined gap reduction is
9.953 pp [3.817, 16.088]. These are exploratory normal intervals from32
public trajectories per seat, not a confirmatory untouched evaluation.

Follow-up: fit the constrained outputs directly from a cold initialization,
then collect fresh queries and bootstrap for a finite number of cycles. This
tests whether the corrected model can actually improve through learning.

### Additional restricted-model diagnostic

A second small study fits one bounded payoff matrix per latest claim, indexed
by acting player's hand and opponent's hand. Seats share the actor-relative
table. Both heads come from the same matrix, so their counterfactual values are
linear in the opponent's factor and describe a fixed zero-sum leaf game.
The table has about 4.2 million scalars (roughly16 MiB), without a neural forward
pass during search. Independent scalar-payoff and two-seat orientation tests pass.

This approximation cannot represent a general belief-dependent equilibrium
value function. Its purpose is to test whether a more restricted, mutually
consistent approximation gives better search despite possibly worse RMSE.
It is not an asserted solution to the full game and does not provide a global
safety guarantee for later re-solving.

## 15:46 UTC — constrained fitting and coherent approximation screens

Training the small model with the legal-CALL output constraint included takes
76s for8,000 updates. Original held-out weighted RMSE is .30245, versus .29667
for the unconstrained coverage fit. A fresh own-D1 comparison is running;
small RMSE differences are not used to decide which policy is stronger.

The fixed-payoff matrix fits in18s. Training RMSE is .15768, original held-out
RMSE .37664, and all-held-out RMSE .40158. Despite that worse prediction error,
its opening frozen-leaf-game gap is .000269 after1,024 updates (19s). Its
whole-game fresh D1 screen follows the constrained network screen. This is a
diagnostic of value consistency, not a claim that a latest-claim-only payoff
table is expressive enough to represent equilibrium continuations.

Consistency penalties of .1 and1 severely compromise fitting. Even .001 gives
.37832 original-test RMSE after4,000 steps. The derivative diagnostic improves,
but the actual prediction tradeoff has not earned a full gameplay evaluation.
No production algorithm is changed on the basis of this penalty.

A useful further restricted model gives each private acting hand a choice
between exact CALL and the learned matrix. Both heads then use that same
choice. This enforces the legal option within a coherent leaf game, rather
than repairing two unconstrained heads after prediction. It is being checked
against independent payoff calculations before any GPU experiment.

## 15:55 UTC — constrained cold fit is comparable; now test learning

The constrained cold fit scores **P1 42.804% [39.262, 46.346]**, **P2 41.853%
[36.967, 46.738]**, a **15.344 pp** own-D1 gap. This does not establish a gain
over applying the constraint after fitting (14.332 pp). Prediction RMSE for
that post-fit constrained reference is .29000; its unconstrained version was
.29667. The improvement in gameplay is much larger than this small change in
average prediction error suggests.

Two finite learning cycles are queued from the constrained cold fit. Each uses
six self-play trajectories, shared4,096-update opening /512 later updates,
eight intermediate capture times,1,024 fresh teacher inputs,256 teacher updates
before claim-index40 and128 later, and8,000 fitting updates with persistent
Adam. Own-D1 is measured on32 public trajectories per seat after each fit.
The replay begins with the7,292 saved labels; newly generated targets use the
frozen current model, not an evaluation opponent. The CALL constraint is used
in collection, teaching, fitting and play.

Query sampling is40% joint reach,40% counterfactual compatibility weight,
20% uniform over counterfactually live inputs. The final label selection is
stratified by ply/claim band with a preference for distinct public histories.
Thus it covers deviations as well as ordinary play, without treating either
distribution as the sole source of relevant inputs. Fresh-target and original-
target errors are logged separately to distinguish adaptation from forgetting.

## 16:15 UTC — broaden the investigation; consistency alone is insufficient

The user extended this adaptive laboratory until midnight UTC and encouraged
more ambitious changes. Both old production learners remain paused.

The fixed payoff matrix has now completed actual-policy D1 evaluation:
**P1 20.712% [14.746, 26.678], P2 4.111% [-3.539, 11.761]**;
gap **75.177 pp**. The negative interval endpoint comes from the unbiased
control-variate estimator and normal interval, not a negative win probability.
The scalar payoff and seat-orientation checks pass. A tiny local solve gap
therefore provides no evidence that the approximated continuation is good.
This restricted model is rejected as a playable candidate.

Adding an explicit legal CALL choice to the matrix improves original held-out
RMSE to .33307 and all-held-out RMSE to .32656. But an instantaneous best-choice
oracle gives a .09971 opening local gap after1,024 updates. Its two heads pass
independent payoff and GPU parity checks. Before interpreting this as another
learning failure, the next diagnostic compares instantaneous continuation
choices with **explicit leaf regrets and reach-weighted leaf averaging** on
the same fixed payoff game. This distinguishes a bad payoff model from a
problem in constructing the average policy across changing continuation choices.
It is not yet evidence of a solver bug.

The explicit two-action frontier passes independent scalar-payoff, zero-sum,
inspection-preservation and small-game convergence tests. Separately, the first
fresh-data constrained learning cycle is finishing its1,024 labels; its fit and
own-D1 evaluation follow before deciding whether more bootstrapping is worthwhile.

## 16:28 UTC — exact compact-policy training as an ambitious alternative

The earlier [HALF oracle diagnosis](2026-11-15_23-21-58_5v5_call_teacher_learning.md)
already found the discontinuous-continuation averaging issue. Today's explicit
choice test is a regression/extension to a learned payoff model, not a newly
discovered general flaw. The new random small-game check reproduces the pattern:
at512 updates, explicit leaf CFR has mean gap .000087, current-choice queries
.00573, and the finite-difference average-query variant .06179.

The saved targets pass a separate CPU audit. Original1,024 target means:
CALL-floor shortfall9.4e-6, posterior zero-sum residual7.6e-6. Across the fresh
cycle's1,024 targets these are2.45e-4 and1.24e-4. All target entries are within
the utility bounds. The network's substantial structural errors are therefore
not explained by gross sign/bound errors in these labels.

### A policy class with exact whole-game evaluation

An experimental policy table conditions on **seat, own hand and latest claim**.
It deliberately forgets earlier public claims. For a frozen pair of these
policies, all future values can be computed backwards over the69 latest-claim
states, for every compatible hand pair. A forward pass computes state
occupancies and exact derivatives of expected full-game utility. There are no
rollouts or neural value predictions in this training objective.

This differs from the earlier last-claim baseline: that baseline independently
constructed each state's policy with shallow solves; this pilot updates the
whole policy pair using its actual complete-game values. It is still an
**imperfect-recall policy restriction**, not an exact full-game equilibrium
solver. In particular, familiar CFR convergence claims do not apply.

The finite screen compares conditional-value regret matching with optimistic
mirror updates at two step sizes. Both sides train through self-play. At128,
512 and2,048 updates, score the resulting legal policy against its own full-
history D1 on128 public trajectories per seat, integrating private hands.
The displayed average is weighted by state occupancy; it is explicitly not
claimed to equal a full perfect-recall realization-weighted average.

Independent scalar tree enumeration and finite-difference utility derivatives
pass on a small game. A production timing gate will stop the screen if updates
are too slow. If this family is useful, its exact frozen continuation matrices
could provide another cheap physical baseline for local search. If D1 exploits
it heavily, that directly rejects the abstraction as a standalone policy.

## 16:34 UTC — first fresh-data learning cycle

The cycle completes in18.8 minutes for collection,1,024 labels and fitting,
plus the shared opening and10.1 minutes of D1 scoring. The resulting policy
scores **P1 41.401% [37.994,44.807]**, **P2 44.127% [41.995,46.259]**;
gap **14.473 pp**. The initial constrained fit was15.344 pp. This is not
evidence of a meaningful improvement yet. The second finite cycle is proceeding.

Fresh held-out weighted RMSE after fitting is .35083; original held-out RMSE
is .30670. Training RMSE is .08611, so generalization remains a substantial
problem. Old shallow targets still constitute about88% of the8,316-row replay.
Fresh-data weighting and target refresh are therefore separate questions from
simply running additional SGD steps. No weighting change has been applied to
the two-cycle comparison.

## 17:02 UTC — resolving summaries and opponent-range regularization

Two further changes are prepared as an isolated experiment, based on the
[SoG paper](https://arxiv.org/html/2112.03178v2). The present implementation
uses a uniform opponent factor multiplied by the gadget's enter probability.
The experimental version adds a fixed contribution from the previous solve's
opponent range. Its entering factor is
`0.5 * uniform * enter + 0.5 * previous_opponent_factor`. The opponent's
policy average uses this same realization weight. This changes the auxiliary
objective; it is not an asserted full-game safety guarantee with learned leaves.

The second change supplies the next resolve with accumulated self-play
counterfactual values instead of a best response against frozen frontier
predictions. Both heads must be accumulated at the **same pre-update policy
profile** as the policy average. Taking the ordinary P2 backup after updating
P1 would mix different profiles, which particularly matters at rare nodes.
The implementation reuses the existing phase-zero neural prediction and adds
one backup, rather than another neural forward pass.

Four CPU checks pass: alpha=1 reproduces the original engine exactly; entering
and averaging use identical range weights; accumulated values equal an
independent pre-update calculation; and the cached neural prediction belongs
to the correct alternating phase. A GPU graph/eager parity gate and real-game
policy queries precede whole-game tests. The first strength screen compares
the combined change on the existing coverage model with a CALL floor and on
the CALL reference. If it helps, the two changes need separate ablations.

No old learner has resumed. The current finite queue finishes the second
learning cycle, tests explicit continuation choices and extra search, then
tests the compact whole-game policy and these resolving changes.

## 17:10 UTC — second cycle and explicit continuation results

Cycle two scores **P1 42.171% [38.102,46.240]**, **P2 44.952%
[42.482,47.421]**, gap **12.877 pp [8.11,17.64]**. Its original-target
held-out RMSE is .30305 and fresh-target RMSE .32410. Training RMSE remains
.08518. These two fresh-target sets differ, so their error change is not a
matched improvement measurement. The current evidence supports testing further
learning, but not claiming that it has beaten CALL.

The production-size fixed two-action continuation diagnostic now passes its
GPU graph/eager gate. On the same6,647-edge opening at2,048 updates:

| Frontier handling | Local restricted-game gap | Time including setup |
|---|---:|---:|
| Instantaneous best-choice query | .07836 |43.2s|
| Tested modified average-query calculation | .68544 |45.0s|
| Explicit frontier regrets and own-reach average | **.000149** |60.5s|

This is a large convergence difference for this particular fixed continuation
game. It does not establish that the learned matrices represent the actual
continuation well. Whole-game own-D1 scoring of the explicit-choice policy is
running next, followed by the extra-search CALL comparison.

A separate small representation screen is queued. It retains the full input
and CALL correction but adds two rounds of learned messages between private
hands, averaged using **exact blocker-conditioned opponent probabilities**.
This is more expressive than the earlier shared-hand decoder. It will first
check feature/inference parity and timing, then fit the same7,292 saved labels.
No gameplay win is inferred from fitting error alone.

### Averaging check for the compact whole-game experiment

The one-claim pilot will also retain32 uniformly spaced current policies and
define a finite, linearly weighted lottery over those policies. Its all-hand
query updates the member weights using that player's own past action
likelihoods. This implements the lottery's exact behavioral strategy; it does
not reveal the private member to D1. It can remember the public history through
these posterior weights even though each member uses only the latest claim.

This is a separate policy from the occupancy-averaged table. It is not claimed
to be the average over every training iterate. An independent path-likelihood
test passes. Comparing both against their own D1 helps determine whether policy
averaging loses useful information in the compact abstraction. The final
population is small enough to retain; no older artifacts are deleted.

## 17:25 UTC — promising explicit-choice policy; prioritize confirmation

The explicit two-action leaf policy scores **P1 46.676% [44.689,48.663]** and
**P2 49.840% [46.908,52.772]** against its own D1. The combined gap is
**3.484 pp**, with an exploratory95% interval of approximately[-0.06,7.03].
The negative lower endpoint is sampling uncertainty, not a negative true gap.
Scoring took7.8 minutes excluding opening construction.

This is materially more promising than the earlier learned models. It is still
only32 public trajectories per seat. The main candidate is now queued for128
per seat, retaining the first32 and appending independent trajectory indices.
The extension checks that the regenerated opening is **bit-identical** before
merging scores. A matched instantaneous-choice policy is scored afterward:
it uses the same fitted matrices but does not keep explicit frontier regrets
and realization-weighted averages. This separates the continuation-model
choice from the averaging treatment.

The waiting compact-policy experiment is temporarily held so confirmation runs
first. It resumes automatically after successful completion, followed by the
range-summary and representation tests. The candidate weights and source are
being preserved with checksums. No older experiments are resumed or deleted.

### Additional depth option prepared, not yet measured on GPU

Short remaining tails can be completed inside the public tree instead of
using any leaf predictor. Independent topology checks confirm that this keeps
all legal actions and equals a full terminal tree when the entire remainder
fits. Before selective growth, the opening has2,552 edges normally; closing
all tails of at most4 remaining claims gives6,174 edges, at most6 gives18,017,
and at most8 gives64,232. These are real extra nodes, not another approximate
value oracle. Timing and strength tests can follow the current confirmation.

## 17:50 UTC — confirmation and the next structural comparisons

The 128-trajectory confirmation is underway. Its regenerated opening passed
the **bit-identical** check against the first panel before appending games.
The original 32 trajectories per seat are retained. A further independent
regression confirms that replacing CALL with two identical CALL choices
reproduces the CALL-only search, both with and without a root gadget.

The next finite comparisons separate three possible explanations:

1. **Correctly averaging continuation choices.** Compare explicit continuation
   CFR with the instantaneous-choice oracle using the same learned matrices.
2. **Learning the continuation payoff.** Compare the learned option with a
   deterministic policy: each acting hand chooses its best legal raise against
   the unconditional, blocker-corrected prior, then the opponent calls. Its
   payoff matrix is exact for that policy. A fictitious zero-payoff option is
   a second diagnostic; it is not a legal continuation or a safety bound.
3. **Sharing statistical information between hands.** Fit payoff corrections
   using bilinear features of each hand's per-rank multiplicities. This has
   66,309 trainable coefficients, compared with 4,175,604 independent matrix
   entries. After fitting, it compiles to the same matrix format, so gameplay
   uses exactly the same continuation solver. Two learning rates are screened
   on saved data before choosing any gameplay test.

The short-tail timing study is also queued. It adds real legal terminal
branches where few claims remain; it does not substitute a separate oracle.
These follow the already queued compact-policy, range-summary and message-model
studies. All jobs run sequentially. The old production learners remain paused.

Initialization of each separate evaluator has sometimes taken about five
minutes before its first candidate event. Startup phase timers and temporary
Python stack diagnostics are now enabled for subsequent jobs. They are
disabled before scoring and do not change a policy or its random streams.

## 18:10 UTC — confirmation, ablation, and a finite learning follow-up

The explicit learned-continuation policy finished 128 trajectories per seat:
P1 **46.122% [45.023,47.221]**, P2 **48.586% [46.736,50.436]**;
combined own-D1 gap **5.292 pp [3.141,7.444]**. Its weights, source archive and
checksum receipt are saved locally under
`artifacts/pbs_sog_learning_lab_20261121/frozen/explicit_choice_211101`.
The 16.7 MB model's SHA-256 matches the remote receipt.

The instantaneous-choice ablation scored P1 **43.377% [40.808,45.946]**,
P2 **47.914% [44.724,51.104]**, gap **8.709 pp** on the common initial
32-trajectory panel. This supports studying explicit continuation CFR further;
it is not a precise estimate of its advantage yet. The tighter CALL-only
comparison is now running.

### Learning test prepared

Two finite cycles will start from the frozen learned-matrix candidate. Each
uses six self-play trajectories, then labels up to 1,024 PBS inputs with a
frozen explicit-game teacher at 512 updates. Half the inputs are newly captured
search queries and half refresh old inputs. Both target heads evaluate the
**same averaged complete policy**, including its continuation choices, and
must satisfy a numerical zero-sum check. Training samples half fresh/refreshed
labels and half replay, rather than letting old labels dominate by count.

Each fit uses 4,000 Adam steps and is followed by fresh own-D1 scoring.
The original held-out CALL targets remain frozen as a separate reference;
new-target errors are not presented as directly comparable across cycles.
A 32-PBS GPU memory/parity gate and a complete small collection/fit/evaluation
smoke precede the two cycles. CPU capture-on/off policy parity passed exactly.

### Compact-policy pilot repair

The first compact-policy run passed 128 and 512 updates, then rejected its
averaged policy at 2,048 because a probability row was not normalized. Its
average divided by a separately accumulated occupancy with a fixed `1e-30`
denominator floor. That formula can produce a row sum below one for a positive
but very small occupancy. The repair normalizes the accumulated action masses
themselves, with scaling before division; a corresponding finite-mixture
posterior normalization was corrected too. Five CPU tests pass, including
explicit tiny-probability cases. The rerun records both old and corrected
normalization errors to verify this diagnosis on the GPU.

Those formulas belong to the new compact-policy pilot, not to the completed
search-policy evaluations. Existing results and failed logs are retained.
Independent range-summary, representation and simple-continuation studies were
requeued after the current finite learning tests. No production run resumes.

<!-- LAB_SCORE_TABLE_START -->
## Whole-game evidence collected in this study

Each policy faces its **own fresh D1**. The sample count is public trajectories per seat; compatible private hands are integrated. The hybrid supplies only a scoring control. These are approximate attack gaps, not exact exploitability. Intervals are exploratory 95% normal sampling intervals; the gap interval combines independent seat variances. Evaluation times exclude the shared opening solve. The 128-trajectory confirmation includes the original 32, and its time is only the extension scoring time.

Rows marked **normalized D1** use normalized float64 defender rows and earliest-action ties within1e-12. Other rows retain the original evaluator. Different numerical conventions are not pooled; see the numerical audit below.

**Pre-fix floor** marks policies affected by the later-discovered CALL-floor numerical defect. Those rows are historical evidence, not clean architecture comparisons. The direct CALL and explicit continuation-game models do not use that adapter.

| Candidate | Trajectories P1/P2 | P1 win, 95% CI | P2 win, 95% CI | D1 gap, 95% CI (pp) | Evaluation |
|---|---:|---:|---:|---:|---:|
| CALL-only reference | 32/32 | 43.24% [41.64, 44.83] | 45.74% [40.52, 50.96] | 11.02 [5.56, 16.48] | 4.6 min |
| CALL only, 128/seat comparison | 128/128 | 42.81% [41.49, 44.13] | 45.22% [42.76, 47.67] | 11.97 [9.18, 14.76] | 9.5 min |
| CALL only, 16,384 extra growth edges | 32/32 | 42.71% [40.18, 45.23] | 47.55% [41.95, 53.14] | 9.75 [3.60, 15.89] | 4.1 min |
| call_direct_range0.5_mean_cf_stableD1 (normalized D1) | 32/32 | 44.40% [41.84, 46.97] | 48.24% [44.11, 52.38] | 7.35 [2.49, 12.22] | 5.8 min |
| Frozen hybrid 152k, same actual-D1 scorer (normalized D1) | 256/256 | 46.10% [45.02, 47.17] | 49.01% [48.28, 49.74] | 4.89 [3.59, 6.19] | 1.2 min |
| Large network, 1,024 labels | 32/32 | 32.47% [28.71, 36.23] | 34.86% [30.76, 38.96] | 32.67 [27.11, 38.23] | 8.6 min |
| Fixed payoff matrices | 32/32 | 20.71% [14.75, 26.68] | 4.11% [-3.54, 11.76] | 75.18 [65.48, 84.88] | 7.9 min |
| CALL-or-matrix leaf game | 32/32 | 43.38% [40.81, 45.95] | 47.91% [44.72, 51.10] | 8.71 [4.61, 12.80] | 6.2 min |
| Explicit CALL-or-matrix continuation | 32/32 | 46.68% [44.69, 48.66] | 49.84% [46.91, 52.77] | 3.48 [-0.06, 7.03] | 7.8 min |
| Explicit continuation, 128/seat confirmation | 128/128 | 46.12% [45.02, 47.22] | 48.59% [46.74, 50.44] | 5.29 [3.14, 7.44] | 16.4 min |
| Explicit CALL-or-matrix continuation (normalized D1) | 256/256 | 46.09% [45.24, 46.95] | 48.78% [47.57, 50.00] | 5.12 [3.63, 6.61] | 36.1 min |
| Small network, 1,024 labels | 32/32 | 35.47% [32.34, 38.61] | 34.03% [27.52, 40.54] | 30.49 [23.27, 37.72] | 8.4 min |
| Small network, 7,292 labels + query coverage | 32/32 | 36.84% [33.20, 40.49] | 38.87% [35.44, 42.30] | 24.28 [19.28, 29.29] | 10.6 min |
| Same coverage model + CALL floor [pre-fix floor] | 32/32 | 41.74% [37.80, 45.68] | 43.93% [41.43, 46.43] | 14.33 [9.67, 19.00] | 7.9 min |
| small_coverage_211101_floor_range0.5_mean_cf_stableD1 (normalized D1) [pre-fix floor] | 32/32 | 38.85% [34.17, 43.53] | 44.29% [42.13, 46.46] | 16.86 [11.71, 22.01] | 12.3 min |
| Small network, 6,268 labels | 32/32 | 34.79% [30.87, 38.72] | 35.91% [31.67, 40.15] | 29.30 [23.52, 35.07] | 10.0 min |
| Cold fit with CALL floor [pre-fix floor] | 32/32 | 42.80% [39.26, 46.35] | 41.85% [36.97, 46.74] | 15.34 [9.31, 21.38] | 7.4 min |
| Constrained learning cycle 1 [pre-fix floor] | 32/32 | 41.40% [37.99, 44.81] | 44.13% [41.99, 46.26] | 14.47 [10.45, 18.49] | 10.1 min |
| Constrained learning cycle 2 [pre-fix floor] | 32/32 | 42.17% [38.10, 46.24] | 44.95% [42.48, 47.42] | 12.88 [8.11, 17.64] | 10.0 min |
| Explicit continuation learning cycle 1 | 32/32 | 46.68% [43.60, 49.76] | 50.39% [47.64, 53.13] | 2.93 [-1.20, 7.06] | 7.9 min |
| Explicit continuation learning cycle 2 | 32/32 | 43.39% [39.39, 47.39] | 51.46% [49.69, 53.23] | 5.15 [0.77, 9.53] | 7.7 min |
| Explicit continuation, 4,096-label cycle 3 (normalized D1) | 128/128 | 47.88% [46.79, 48.98] | 50.06% [49.08, 51.04] | 2.06 [0.59, 3.52] | 21.5 min |
| Explicit continuation, 4,096-label cycle 4 (normalized D1) | 128/128 | 46.68% [45.17, 48.19] | 49.57% [48.58, 50.57] | 3.75 [1.94, 5.56] | 21.5 min |
| Explicit continuation, 4,096-label cycle 5 (normalized D1) | 128/128 | 47.50% [46.21, 48.78] | 48.85% [47.87, 49.84] | 3.65 [2.04, 5.27] | 24.0 min |
| Explicit continuation, 4,096-label cycle 6 (normalized D1) | 128/128 | 46.01% [44.46, 47.56] | 50.69% [49.78, 51.59] | 3.30 [1.51, 5.10] | 23.7 min |
| Explicit continuation, 4,096-label cycle 7 (normalized D1) | 128/128 | 47.25% [45.54, 48.96] | 49.59% [48.61, 50.58] | 3.16 [1.18, 5.13] | 26.4 min |
| Explicit continuation, 4,096-label cycle 8 (normalized D1) | 128/128 | 47.68% [46.48, 48.88] | 49.22% [48.12, 50.33] | 3.10 [1.47, 4.73] | 24.0 min |
| Explicit continuation, 4,096-label cycle 9 (normalized D1) | 128/128 | 47.30% [45.94, 48.65] | 49.23% [48.26, 50.20] | 3.47 [1.80, 5.14] | 23.6 min |
| Explicit continuation, 4,096-label cycle 10 (normalized D1) | 128/128 | 46.76% [45.38, 48.14] | 49.40% [48.09, 50.70] | 3.84 [1.95, 5.74] | 23.9 min |
| Explicit continuation, 4,096-label cycle 11 (normalized D1) | 128/128 | 47.68% [46.50, 48.87] | 48.86% [47.75, 49.97] | 3.46 [1.83, 5.08] | 25.5 min |
| Explicit continuation, 4,096-label cycle 12 (normalized D1) | 128/128 | 47.79% [46.64, 48.93] | 49.65% [48.61, 50.69] | 2.56 [1.02, 4.11] | 26.8 min |
| Explicit continuation, 4,096-label cycle 13 (normalized D1) | 128/128 | 47.99% [46.90, 49.08] | 50.04% [49.04, 51.05] | 1.97 [0.48, 3.45] | 24.4 min |
| Explicit continuation, 4,096-label cycle 14 (normalized D1) | 128/128 | 48.19% [46.97, 49.41] | 48.01% [46.59, 49.42] | 3.81 [1.94, 5.67] | 26.3 min |
| Explicit continuation, 4,096-label cycle 15 (normalized D1) | 128/128 | 47.33% [45.97, 48.69] | 49.56% [48.46, 50.66] | 3.11 [1.36, 4.86] | 26.6 min |
| Explicit continuation, 4,096-label cycle 16 (normalized D1) | 128/128 | 47.46% [46.29, 48.63] | 48.97% [47.85, 50.09] | 3.57 [1.95, 5.19] | 27.6 min |
<!-- LAB_SCORE_TABLE_END -->

### 18:38 UTC — a stronger result, and the next learning/data tests

The matched128/seat comparison is now complete. Explicit continuation CFR has
P1 win46.122% [45.023,47.221] and P2 win48.586% [46.736,50.436], against each
seat's own actual-policy D1. CALL-direct has42.812% [41.490,44.134] and45.216%
[42.761,47.670]. Pairing identical trajectory seeds estimates a6.680pp gap
reduction [3.615,9.746]. This establishes a useful improvement over this CALL
reference, with the limitations of the approximate attacker and exploratory
candidate selection. It does not establish superiority to the historical hybrid.

What changed is more than an output constraint. At each frontier, the acting
player has two explicit actions: exact CALL, or a learned payoff matrix over the
pair of hands. The second action stands in for continuing the real game. Its
payoff is learned from the same saved value targets; it is not a rollout of an
evaluation opponent. Both players' values come from that one small zero-sum
game. Its choice has CFR regrets and an own-reach-weighted strategy average,
just like a decision earlier in the local tree. The abstract frontier actions
are used for planning; actual play resolves when it reaches that frontier.

This distinction matters: recomputing an instantaneous best choice at the
average beliefs gave a worse point estimate. The larger improvement also came
with a much smaller local fixed-game residual. We still need to distinguish
proper reconstruction of the continuation average from the effect of using a
regret minimizer at that continuation; a separate greedy-but-properly-averaged
ablation is queued.

Two finite self-play learning cycles are running. Each makes1024 labels: roughly
half new actual search inputs, half refreshed prior inputs. Teachers use512 CFR
updates, with batched groups up to32. Fitting uses4000 cheap Adam updates and
half fresh/half replay minibatches. Both teacher heads evaluate the same complete
average strategy. Own-D1 follows each cycle. The first cycle is still collecting
labels; its numerical zero-sum checks pass.

Data-efficiency diagnostic queued: mine values at expanded interior subgames
from these same solves. Keep only reached states whose *local restricted-game*
BR residual is at most0.01 utility. Validate a sample by independently solving
exactly the inherited subtree for2048 updates. This is a way to obtain additional
labels, not a claim that shallow inherited subtrees give full-game equilibrium
values. CPU enumeration checks passed for consecutive and nonconsecutive claim
histories. No mined labels have entered training yet.

A same-evaluator hybrid calibration is also queued. It first compares all-hand
D1 action values with the established tensor D1 implementation, then scores the
frozen152k hybrid using this laboratory's integrated-hand scorer. This gives a
more direct anchor for the new result.

### 18:55 UTC — first coherent-model learning cycle and bounded follow-ups

The first cycle completed1024 labels in27.3min and4000 fitting steps in22.1s;
collection plus labels plus fitting took30.9min. The replay contains7804 distinct
inputs. Original held-out error moved.33307 to.32720. Fresh/refreshed held-out
error moved.34416 to.32875. Own-D1 scoring is in progress; partial scores are not
being treated as a completed result.

Teacher labels cover944 distinct histories:310 ply2,181 ply3,129 ply4,266 ply5,
64 ply6,51 ply7,20 ply9 and3 ply1. These include actual intermediate solver
queries, counterfactual-live queries and refreshed older inputs, not only sampled
real-play roots. The strong fixed-game model removes neural inference inside
teachers, but compiling/solving many small last-claim groups still dominates.

Additional finite diagnostics:

- Skip two discarded payoff products in the non-acting player's continuation
  backup. Full-solve CPU parity is bit-exact, including gadgets and both actors;
  GPU parity/timing across batches1,8,32 is queued before adoption.
- Compare32/128/512/2048 teacher updates on identical selected trees and PBSs.
  Record per-hand target movement as well as the local game residual.
- Test a two-player continuation model. The current successful frontier lets
  the actor CALL or take one learned matrix; the opponent has no decision there.
  The richer model lets the opponent choose between two learned matrices after
  continuation. It therefore allows the actor's value to respond to its own
  range through the opponent's reaction. This is a small abstract Bayesian game,
  not a claim that its continuation actions are legal real-game policies.

The richer model's scalar-payoff, zero-sum, convergence, duplicate-action
reduction and fitting-gradient checks passed on small games. The fitting screen
starts around the successful one-sided model, to isolate added capacity, and is
bounded to2000 updates or10min. This is a warm capacity diagnostic, not a fair
cold-training comparison. In actual search, both frontier choices are explicit
CFR decisions; the differentiable inner solve is only used during model fitting.
No broad learning run for this extension has been authorized by evidence yet.

### 19:14 UTC — repeated learning and shared-tree teacher batching

The first explicit-game update scored P1=46.679% [43.595,49.764], P2=50.388%
[47.643,53.133], gap2.933pp [-1.20,7.06] on32/seat. The paired change from the
starting model's same32 seeds is a0.552pp gap reduction [-4.457,5.560]. Thus the
right interpretation is strength retained, with no established learning gain
from this one cycle. Its next cycle is generating labels.

A more substantial throughput prototype now passes small-game checks: different
latest-claim PBSs can share a superset tree. Each row gets its own legal root
raises and its own exact root CALL payoff. Illegal first branches have zero
probability and are excluded from root best responses. Later public nodes use
the ordinary rules. Tests compare complete fixed-tree solves with independent
legal games for both actors, including a deeper expansion that is legal for only
some batch rows. This teacher-only prototype does not support a root gadget.

The GPU benchmark will compare batches16/32/64 against separate last-claim
groups, using exactly matching restricted subtrees. Shared growth can select a
different tree than growing each input alone; that is explicitly separated from
the fixed-tree parity and timing check. The purpose is to replace numerous
small, underfilled teacher batches without changing which actions are legal.

### 19:38 UTC — numerical audit result and continued learning

The priority audit completed and automatically resumed the learning worker.
Across eight sampled attacker contexts for the hybrid and eight for the initial
explicit-choice policy, normalizing defender probability rows in float64 and
using the established earliest-action tie rule changed **one hand's action**,
on an exact tie. Its unconditional hand mass was0.0094%; this is not its actual
frequency in play. There were **no skipped guaranteed-win CALLs** in these
contexts. Maximum action-value movement was2.1e-7. This makes a large numerical
explanation less likely, but the small context sample cannot prove unchanged
whole-game strength.

Future laboratory evaluations use normalized rows and an earliest-action tie
tolerance of1e-12. Their directory names include `stableD1`; the recipe records
the numerical convention. Historical evaluations are retained separately, and
the extension tool refuses to merge different conventions. A matched hybrid
calibration and corrected-policy confirmations remain required. The current
learning worker had already imported the legacy evaluator, so its two cycle
scores remain explicitly legacy until rescored.

The second learning cycle finished fitting. Its original held-out error moved
from0.32720 to0.31816, with8316 distinct replay inputs. Fresh-target error at the
end was0.32262. These are modest fitting improvements; own-D1 scoring is still
running and will determine whether the policy improved.

### 20:07 UTC — learning tradeoff, compact-policy result, further directions

Cycle2 scored P1=43.391% [39.389,47.393], P2=51.460% [49.688,53.233],
gap5.149pp [0.77,9.53], on32/seat with the legacy evaluator. Relative to the
initial model's same32 seeds, the paired gap reduction is **-1.665pp
[-6.596,3.266]**. Better held-out prediction has not established better play.
The corrected128/seat comparison includes this frozen cycle2 model.

The compact latest-claim standalone policy is fast but weak. Regret updates
take0.00814s each;2048 updates cost roughly17s. Its corrected-D1 gap is21.08pp
on128/seat, or17.70pp for a properly conditioned private mixture of32 iterates.
Those intervals are wide and neither is competitive with the search candidate.
The earlier failed normalization came from separate floating-point accumulations:
legacy error reached1.67e-5, with **zero** positive occupancies below1e-30.
The repaired action-mass normalization stayed within3.6e-7. Tiny-mass examples
were useful regression tests, but were not the observed cause here.

The ordinary neural model with CALL floor, a50/50 prior/gadget mixture and
mean-CF handoff bounds scored P1=38.848% [34.171,43.525], P2=44.291%
[42.127,46.456], gap16.861pp, using normalized D1. This is no easy rescue.
The analogous CALL-only variant is running. These altered gadget objectives
carry no asserted full-game safety guarantee.

A CPU-only audit found7292 distinct input keys among7292 original rows, with
**no exact input crossing train and holdout**. They represent4452 histories.
There are1742 ply2,1622 ply3 and1007 ply4 labels; claim bands48–68 account for
4489 rows. The data remain correlated search inputs, and the tail-heavy claim
distribution must not be confused with whole-game visitation frequencies.

Finite follow-ups prioritize the coherent continuation model:

- Confirm the initial and twice-updated policies, and CALL, with normalized D1.
- Hold the initial model fixed and increase additional public-tree budget from
  4096 to16384 edges. This tests whether more search helps without fitting.
- Fit a small shared scalar payoff network from scratch: own-hand rank counts,
  other-hand rank counts and claim descriptors produce a payoff for a
  hypothetical hand pair. The network is compiled into matrices; actual policy
  queries still receive no opponent private hand. Exact CALL and both players'
  values remain part of the same continuation game. This shares statistical
  information across claims and hands rather than predicting two unconstrained
  PBS value heads. The fitting cap is4000 steps or5min, followed by a32/seat
  own-D1 screen. Compilation parity and zero-sum/gradient checks passed on CPU.
- A legal compact-policy continuation can also be evaluated exactly by DAG
  backup, with no rollout noise. One extra remembered claim is a separate
  bounded standalone-policy test, if time remains; it is not yet running.

The mixed-root batching prototype additionally supports replacing root claims
and beliefs in-place while reusing a captured solver. CPU reset/fresh parity
passed; its GPU benchmark includes that reuse check before any adoption.

### 21:20 UTC — measure learning with more data, and confirm promising scores

The user's review identifies an important limitation of these screens: a few
thousand correlated PBS inputs cannot establish the ceiling of a neural
representation. Although each input supplies both players' all-hand values,
these scalar targets are correlated. Their count is not comparable to an equal
number of independent trajectories in the hybrid training runs. A failed small
screen means that a particular short recipe failed, not that the model cannot
learn with adequate data. Conversely, more data alone cannot repair an
inconsistent target or an unstable value-to-policy construction.

The intended scaffold is a fixed recipe with a measurable strength-versus-compute
curve: fresh search queries, refreshed replay, consistent continuation targets,
cheap persistent fitting, and larger own-D1 confirmations at useful checkpoints.
Separate the effect of fitting, new information, and more search. Improvement
every cycle is not guaranteed; the important test is improvement over increasing
data/compute budgets with uncertainty reported.

Completed efficiency checks:

- Removing discarded payoff products is bit-exact on the tested full solver
  states. Representative GPU solves improved about1.4–1.65x.
- Mixed-claim batches passed graph-reuse checks and independent fixed-subtree
  comparisons. For early claims4–11, batches16/32/64 took40.04/68.77/126.49s
  for512 updates, versus101.42/110.64/144.91s for separate claim groups.
  Batch64 had the best absolute positions/second, using10.63GiB allocated.
  For claims20–27, batch32 took46.64s versus83.94s. Posterior-weighted target
  differences were about0.00009–0.00014; this comparison is not bit-exact.
  Sharing growth across a batch can also choose a different restricted tree.
- At128 versus2048 teacher updates, weighted target differences were0.0140,
  0.0136,0.00748 and0.00129 at the four tested claim locations3,17,37,58.
  Thus128 updates are a useful throughput option, not equivalent labels to512.
- The CALL-floor numerical repair passed its real-GPU inference gate. Maximum
  counterfactual-value difference was below6e-11 in the two inspected batches.
  This repair does not change the explicit continuation model.

The next finite scaling cycle resumes the second coherent-model checkpoint:
12 self-play trajectories; up to4096 labels, half new queries and half refreshed
replay; mixed-claim bins of8 with batch64;128 teacher updates, extended to256
when the largest root residual in a batch exceeds0.01 signed utility. This
residual measures convergence of the frozen restricted game only. Fitting stays
at4000 Adam updates and the played policy stays at4096 opening/512 later search
updates. The new policy gets128 own-D1 trajectories per seat; the original
promising model gets a separate256-per-seat confirmation with normalized D1.
The already queued256-per-seat hybrid calibration provides the same-scorer
anchor. The adaptive path must pass a complete smoke before the larger cycle.

This is a practical higher-throughput recipe test, not a clean isolation of
dataset size: batching/growth sharing and teacher budgets also change. We will
retain all targets and report fixed-heldout, fresh-heldout and actual-policy
scores. No improvement in playing strength is assumed from lower RMSE alone.

### 21:28 UTC — what would constitute a reusable improvement process?

The small query-coverage network reached training weighted RMSE0.0851 but
held-out RMSE0.3314 after8000 fitting updates (5799 train/1493 heldout inputs).
That is direct evidence of a generalization gap. It is consistent with too
little diverse data, but also with representation limitations and approximate
target variability. More fitting of the same targets is not an adequate test of
whether the architecture can improve with substantially more data.

Equally, the explicit continuation game and ordinary network have similar
headline held-out errors but very different policy scores. Structural validity
of the value calculation matters, not only average prediction accuracy. This
motivates retaining the coherent game construction while improving its data.

| Extra compute buys | Quantity to track | Failure it can reveal |
|---|---|---|
| More distinct relevant PBS inputs | Fresh/history-heldout error and data coverage | Generalization limited by data or distribution |
| Better solves for those inputs | Target movement and restricted-game BR residual | Weak or drifting bootstrap targets |
| More fitting on fixed inputs | Training versus held-out learning curves | Underfitting, overfitting, or model bias |
| More actual policy search | Own-D1 at a fixed frozen continuation model | Solver or tree-budget limitation |
| More evaluation trajectories | Narrower seat-specific and paired intervals | Apparent progress due to sampling variation |

The goal is an improving envelope of confirmed policies under a stable recipe,
not a claim that every self-training cycle must improve. Inner CFR convergence
only certifies the restricted game currently being solved. It does not certify
that a bootstrapped continuation model is correct for the full game. Repeated
learning must earn that conclusion through fresh-policy evaluation. Selecting
the best of many noisy screens also requires a new, larger confirmation panel.

At21:26 the larger-data cycle started after full mixed-batch, resume and adaptive
teacher smokes passed. Production learners remain paused; no other GPU training
job was added. This is a finite follow-up within the midnight research budget.

### 21:32 UTC — zero-probability hands and supervision conventions

A short GPU audit compared two ways to complete the frontier strategy for a
hand whose incoming own range weight is exactly zero. The existing average
multiplies by that weight, leaving the frontier's default50/50 choice there.
The alternative cancels the fixed incoming factor before accumulating, retaining
the counterfactual strategy learned inside the solve. For positive weights the
factor cancels mathematically in the usual behavioral average.

On two saved groups of five PBSs each,53.1% and60.2% of the two-head hand entries
had zero incoming own weight. The alternative changed uniform-head RMSE by
0.0460 and0.00775, with maximum off-support differences0.448 and0.111.
Posterior-weighted changes were below1.2e-8; supported-hand maximum movement was
below1.2e-7. Both are valid completions of a strategy at unreachable hands in
that particular game. This does not invalidate the measured whole-game scores.

It does show why more scalar targets are not automatically more useful data:
our fitting loss assigns half its weight uniformly over hands, so it also learns
these completion conventions. The relative-reach completion is a reasonable
future target variant, not yet an adopted policy change. Keep the current
larger-data cycle unchanged to avoid conflating another target definition with
its result. The audit's guardian resumed the label worker automatically at
21:31; no progress was discarded.

### 22 November, 01:43 UTC — cycles 4–5, collection diversity, and storage review

The finite continuation run remains healthy, with cycle 6 collecting teacher
labels and GPU utilization at 100%. Cycles 4 and 5 each took about 52 minutes
including their opening construction and whole-game evaluation. No recipe,
queue, or retention setting was changed during this review.

| Checkpoint | P1 win vs own D1 | P2 win vs own D1 | D1 gap, 95% sampling CI |
|---|---:|---:|---:|
| Initial fitted continuation | 46.09% | 48.78% | 5.12% [3.63, 6.61] |
| Cycle 3 | 47.88% | 50.06% | 2.06% [0.59, 3.52] |
| Cycle 4 | 46.68% | 49.57% | 3.75% [1.94, 5.56] |
| Cycle 5 | 47.50% | 48.85% | 3.65% [2.04, 5.27] |
| Hybrid 152k, same scorer | 46.10% | 49.01% | 4.89% [3.59, 6.19] |

Cycle 3 remains the best point estimate. The two new cycles do not establish
further strength improvement or a decisive advantage over hybrid. Fixed-original
held-out weighted RMSE nevertheless falls from 0.30731 after cycle 3 to 0.29070
after cycle 4 and 0.28397 after cycle 5. This is genuine improvement against that
saved target set, not evidence that the bootstrapped full-game values are exact.
The whole-game table above retains individual seat intervals; the figure is
updated through cycle 5.

**What twelve collection games actually provide.** Search captures multiple
frontier branches at eight intermediate iterations and at its final policy;
the inputs include counterfactual-live branches as well as ordinary reached
branches. Each labeled PBS supplies both players' values for all 246 hands.
These are correlated targets, not 492 independent examples per PBS.

| Learning cycle | Self-play games | Distinct candidate PBSs | Solved PBS labels | New / refreshed | Distinct labeled histories | Replay size |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 12 | 12,244 | 4,096 | 2,048 / 2,048 | 3,764 | 12,412 |
| 5 | 12 | 10,346 | 4,096 | 2,048 / 2,048 | 3,776 | 14,459 |
| 6, collection complete | 12 | 10,499 | pending | pending | pending | pending |

This fills the label budget, but twelve sampled game paths are still a small
source of different later-game root beliefs. Some games terminate inside the
already shared opening and add no new queries: 3/12 in cycle 4 and 3/12 in
cycle 5 had unchanged pool counts. Merely capturing more iterates of the same
few searches would not supply equivalent diversity to visiting more games.

The next straightforward scale change would be **48 collection games with
the same 4,096-label budget**, preserving the fresh/refresh split initially.
The marginal collection cost after game 1 was about 17–21 seconds per game
in these two cycles. Extrapolating to 36 additional games gives about 10–12
extra minutes per cycle, with uncertainty from game length and search reuse.
Labeling already costs 21 minutes, fitting about 20–22 seconds, and own-D1
scoring 21–24 minutes. This proposed change is not yet applied. It would test
broader data coverage without multiplying the most expensive labeling work.
The twelve training games are separate from the 128 public evaluation
trajectories per seat, whose compatible private hands are integrated.

**Read-only disk audit.** About 5.2 GiB remains on the 150 GiB filesystem.
The current learning laboratory is about 2.2 GiB; the largest allocations are
older experiments. Inventory uses allocated blocks and accounts for hardlinks,
not a naive sum of apparent file sizes. Nothing has been deleted or compressed.
Evidence: `artifacts/pbs_storage_audit_20261122.json`; inventory script:
`scripts/audit_pbs_storage_20261122.py`.

All paths below are relative to `/root/liars_poker`, except the migration bundle.

| Candidate | Reclaimable GiB | What removal would cost |
|---|---:|---|
| `artifacts/pbs_own_d1_20261119/preserved_openings/{A011,GSG,HALF0}` | 28.09 | Rebuilding the old per-iterate opening policy/belief banks before repeating those hidden-iterate evaluations; scores and learned model files are elsewhere |
| `artifacts/pbs_n006_precision_20261117/opening` | 15.96 | Rebuilding N006's opening bank; completed scores and trajectory prefixes can stay |
| `artifacts/pbs_repair_20261120/workflow_smoke/opening_{resume,mean}.pt.zst` | 2.66 | Repeating a superseded workflow smoke solve; retain its small logs and records |
| `artifacts/pbs_repair_20261120/learned_gsg_o4096_m2048_v2/opening_resume.pt.zst` | 5.50 | Exact resumption of the old repair opening solve; retain its mean policy, topology, prefixes and results |
| `archive_receipts` — the two `.tar.zst` files only | 5.32 | Redundant VM archive copies; matching-size laptop archives and prior verification receipts exist, to recheck before removal |
| `/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.zst` | 1.91 | Redundant migration transport bundle; extraction was verified during migration |
| `artifacts/showdown_2v5_meta_20261031/columns` | 7.89 | Recomputing historical 2v5 continuation columns if those meta-iterations are resumed; policies and scores can remain |

A conservative alternative retains all three old mean opening policies,
topologies and metadata, deleting only their `belief.zst` / `sampled.zst` banks
and N006's `belief.npy` / `sampled.npy`: **40.55 GiB** instead of 44.05 GiB for
the first two rows. With the two smoke tensors, repair resumable checkpoint,
duplicate archive files and migration archive, that would reclaim about
**55.94 GiB**, leaving roughly **61 GiB free**. The historical 2v5 columns would
add another 7.89 GiB if desired. This is a proposed list, not deletion approval.

The old D1 worker 82989 and repair coordinator 220711 are still SIGSTOP-paused.
Any approved cache retirement must explicitly retire their obsolete queue
state before a future restart; do not silently resume them against missing
caches. The current matrix learner depends on none of the proposed large
opening banks. Preserve its data/checkpoints, all compact scores, the hybrid
reference, and historical playable models. The older Showdown rotation itself
occupies another 17.13 GiB but contains valuable policies and resumable states;
there is no need to discard that whole directory to obtain substantial space.

### 22 November, 01:57 UTC — approved cleanup and 48-game collection

The user approved the recommended 55.94 GiB subtotal and increasing collection
to 48 games. Removed exactly 14 files, after matching their recorded sizes and
checking archive SHA256 hashes. Both laptop archives were freshly streamed and
hashed; their hashes match the VM copies. The migration bundle's extraction
verification was also checked. There was no recursive directory deletion.
Mean openings, metadata, model checkpoints, scores, active training data and
the additional 2v5 continuation columns remain. Two obsolete SIGSTOP evaluation
workers were retired, with explicit cache-retirement markers. The live learner
was not interrupted. Free space is now approximately **61.1 GiB**.

Exact local audit trail:

- `artifacts/pbs_cleanup_local_verification_20261122.json`
- `artifacts/pbs_storage_cleanup_receipt_20261122.json`
- `scripts/reclaim_pbs_storage_20261122.py` (explicit file allowlist)

Cycle 6 had already collected its twelve games. It will finish its current
labels, fitting and 128/seat evaluation. A detached coordinator then resumes
the resulting checkpoint **in the same run**, preserving optimizer, replay,
cycle numbering and all prior results. **Cycles 7 and 8 use 48 collection
games**; the new/refreshed label budget remains 2,048 + 2,048. Search, teacher
budgets, fitting and evaluation settings are unchanged. The finite endpoint
remains cycle 8.

The coordinator only launches after the previous worker exits normally and
the checkpoint's cycle has a completed D1 evaluation. It records the earlier
worker/recipe before the transition, checks the resumed worker and recipe at
startup, and exposes failures through the dashboard. Source files passed
Python compilation locally and remotely; this change does not alter search
or target calculations. Dashboard18813 displays the pending switch and will
show the active 48-game recipe automatically after the boundary.

### 22 November, 03:56 UTC — continue learning indefinitely

The user explicitly authorized ongoing learning overnight, removing the former
cycle-8 endpoint. The 48-game transition succeeded: cycles 7 and 8 use the larger
collection budget, and cycle 8 is currently labeling. Coordinator271594 waits
for its completed evaluation, then resumes the same run with `--cycles 0`.
This selects an unbounded cycle iterator, rather than a large finite deadline.
The existing `STOP_AFTER_CYCLE` mechanism remains available for a clean future
pause, but the current transition marker is consumed before the indefinite
worker launches.

Recipe per cycle remains 48 collection games, 4,096 new/refreshed labels,
4,000 fitting steps, and 128 own-D1 public evaluation trajectories per seat.
Model snapshots, labels, scores and the rolling model/Adam/replay checkpoint
continue to be saved. The checkpoint and evaluation are verified at the handoff;
no current-cycle work is discarded. There is about 61 GiB free following the
approved cleanup, with recent artifact growth well below 1 GiB per cycle.

Validation: four CPU scheduler tests pass, covering finite and indefinite
resumption, unchanged checkpoint bytes, rejection of missing evaluation, and
completion of a finite schedule. Python compilation passes locally and remotely.
The dashboard removes its fixed five-cycle counter and cycle-8 denominator,
and explicitly displays the queued indefinite continuation. This is a scheduling
change; the learning/search/evaluation algorithms are unchanged.

### 22 November, 12:13 UTC — sixteen cycles: improvement, then a noisy plateau

Cycle 16 has finished; cycle 17 is collecting, under the authorized indefinite
48-game recipe. The scheduler handoff succeeded. About 60.5 GiB remains free.
This review only reads logs and updates local reports: no training setting,
GPU workload, or retention rule changed. The whole-game table and linked
coherent-learning figure above now include all sixteen completed cycles.

| Checkpoint | P1 win vs own D1 | P2 win vs own D1 | D1 gap, 95% sampling CI |
|---|---:|---:|---:|
| Initial fitted model | 46.09% | 48.78% | 5.12% [3.63, 6.61] |
| Hybrid 152k, same scorer | 46.10% | 49.01% | 4.89% [3.59, 6.19] |
| Cycle 3 | 47.88% | 50.06% | 2.06% [0.59, 3.52] |
| Cycle 13, lowest point estimate | 47.99% | 50.04% | 1.97% [0.48, 3.45] |
| Cycle 16, latest | 47.46% | 48.97% | 3.57% [1.95, 5.19] |

Each learned checkpoint has 128 public trajectories per seat; initial and
hybrid have 256. All rows here use normalized actual-policy D1. This measures
an approximate attack gap, not exact exploitability or head-to-head strength.

**Interpretation.** Repeated learning produces a promising family of policies,
but a steady decrease in the attack metric has not emerged. Descriptively,
cycles 3–6 average a 3.19% gap; cycles 7–16 average 3.20%. These are averages of
different policies on reused evaluation seeds, not independent replications
or the score of a deployable average policy. The 48-game change broadens input
coverage, but these data do not establish a strength improvement from that
change. The lowest point estimate has moved only slightly since cycle 3.

Cycle 13's matched first-128 comparison gives a 2.39 percentage-point gap
reduction against hybrid, with an exploratory paired interval [0.15, 4.64].
The matched hybrid subset differs from its full 256-sample result. Because
cycle 13 was selected after inspecting many checkpoints, this is a candidate
for confirmation on fresh seeds, not a conclusive win over hybrid. The latest
cycle's corresponding reduction is 0.79 pp [-1.63, 3.21].

**The value model is still learning.** Weighted error on the same original
held-out targets falls from 0.3331 initially to 0.3073 at cycle 3 and 0.2652 at
cycle 16. That is about a 20% reduction from the start. Fresh-target held-out
error reaches 0.2382, but its inputs and teacher values change between cycles,
so that curve cannot isolate predictive improvement. Current training error
is 0.1925; replay contains 36,975 distinct inputs. These are fitted payoff
matrices, not an MLP. Fitting the saved targets more accurately is distinct
from making those bootstrapped targets more correct for the full game.

**The immediate bottleneck does not look like insufficient optimization of
the same teacher game.** Across cycles 12–16, the label-weighted mean local
BR residual is 0.00154–0.00172 in signed utility. Only 6–12% of labels require
the 256-update limit; most use 128. The largest residual is at most 0.0150 in
these cycles. This residual and per-hand prediction RMSE measure different
quantities; the small residual only establishes convergence within the current
restricted continuation game. It does not establish accurate continuation
values. It favors testing deeper/richer teacher games before multiplying the
number of updates in an unchanged tree.

The latest fitting curve also gives little reason to multiply fitting steps
first: fresh held-out RMSE is 0.23833 after 1,000 steps and 0.23821 after 4,000.
The aggregate replay-heldout error is 0.24946 and 0.24966 respectively.

**Highest-value next tests, proposed rather than launched:**

1. Freeze a candidate's matrices and enlarge its early search tree. Compare
   the current 4,096 additional growth edges with a larger budget, using the
   same resolving conventions and fresh own-D1. This separates search capacity
   from learning. Full four-ply opening coverage is a further option, subject
   to timing/memory checks; it has about one million edges, so it is not a
   small default change. P1 is the more persistent remaining score deficit,
   making early search a plausible priority, though the seat score does not
   localize the weakness by itself.
2. If that helps, use the stronger searches to refresh training targets at
   important early frontier queries. More real continuation decisions can
   address a limitation that a lower residual in the current tree cannot.
   Preserve the explicit two-player game and its consistent values.
3. Revisit zero-reach target completion before increasing uniform-hand
   supervision. The earlier audit found that the default frontier average can
   become arbitrary 50/50 at zero incoming own reach, and the loss allocates
   half its weight uniformly over hands. Do not simply discard these hands:
   counterfactual values matter. Compare a consistent relative-reach completion
   on saved inputs, then confirm any benefit by policy evaluation.
4. A cheap stability test is a convex mixture of successive continuation
   matrices, followed by a fresh solve. It remains a bounded zero-sum leaf
   game and adds no inference cost. It is not reach-weighted policy averaging
   and has no monotonic-improvement guarantee. Longer-term, allowing an
   opponent response inside the artificial continuation game would increase
   expressiveness while preserving coherence, but that is a larger change.

**Compute and coverage.** Recent 48-game collections yield about 25,000–34,000
candidate PBSs, compared with roughly 10,000–12,000 for recent 12-game cycles.
Only 2,048 new inputs are labeled per cycle; the other half of the 4,096 budget
refreshes replay. Cycle 16 spends 12.4 minutes collecting, 19.0 labeling,
0.37 fitting, and 27.6 scoring, plus evaluation-opening preparation. Evaluation
is almost half the cycle. A future schedule could concentrate confirmation
games on selected checkpoints and evaluate less often during extended
learning, but no schedule change is made here. Teacher-batch padding accounts
for roughly 9–14% of batch slots in recent cycles, an efficiency opportunity
that is too small by itself to imply another order-of-magnitude speedup.

Evidence is reproducible from the downloaded compact summary with
`scripts/review_pbs_sog_matrix_progress.py`; the resulting JSON is
`artifacts/pbs_sog_learning_lab_20261121/progress_review_20261122.json`.
