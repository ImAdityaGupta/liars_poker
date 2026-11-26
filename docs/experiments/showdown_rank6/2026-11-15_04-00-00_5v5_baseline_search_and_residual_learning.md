# 5v5: deeper deterministic search and repeated residual learning

## Status

**Overnight review:** three completed rounds and one scored policy are verified
in the laptop mirror through09:29 UTC. At the later live check, GPU B is stopped
(`exited` in Vast); the saved supervisor status is stale. See the
[full overnight analysis](2026-11-15_11-50-00_5v5_half_mixture_overnight_review.md)
for the individual scores, data-coverage problem, fitting results and runtime
breakdown. This review is local while SSH is unavailable; remote results are
not being inferred from the dashboard's last saved `learning` status.

**15 November, 04:47 UTC — repeated learning running.**
GPU B58333403 is healthy (RTX 5090, about 68 GiB free). Previous B12 learning
remains paused; GPU A remains stopped. This is a cold start with an indefinite
supervisor, stage checkpoints and automatic report/figure updates.
[Live dashboard](http://localhost:18810). Training artifacts:
`artifacts/pbs_half_learning_20261115/`.

## Motivation

The completed [CALL-depth comparison](2026-11-15_02-14-15_5v5_call_leaf_depth_comparison.md)
scored four-ply CALL search at **49.236% P1 / 49.439% P2 wins** against
hybrid152k, versus **45.860% / 50.166%** for two plies. Increasing two-ply
iterations from 512 to 2,048 previously gave no material gain. These are
fixed-opponent results, not exploitability measurements.

The hypothesis is that cheap strategic calculations can carry more of the
continuation burden, while a learned correction transfers deeper knowledge
to expensive early frontiers. Better saved-target RMSE is insufficient evidence
of better play: the half-mixture needs repeated fresh-data learning and scoring.

## Authorized plan

1. Validate and time deeper deterministic CALL search: complete tails with at
   most 12 remaining raises, budgeted deeper trees, and bounded early extensions.
   Preserve all legal actions; additional actions belong to the same CFR game.
2. Score the promising deterministic configuration with exact hand integration
   and independent cheap-policy action controls. Keep individual seat scores
   and confidence intervals prominent.
3. Start repeated learning of a correction to the fixed half-mixture baseline,
   with stronger teachers at actual queried PBSs, protected opening-frontier
   supervision and replay. Keep baseline calculations fresh as beliefs change.
4. Continue autonomously overnight, with periodic evaluation and durable logs,
   checkpoints and summaries. Target roughly 10–20% GPU time for evaluation.

## Invariants and validation

- Search uses both public likelihood vectors and deck compatibility. It never
  selects a shared tree using the actual dealt private hand.
- Preserve pre-update linear private-iterate sampling and matching average
  belief handoff. No claim of safe full-game replacement or monotone improvement.
- CALL payoffs are exact; finite CFR convergence is checked separately from
  the accuracy of truncation/learned continuation values.
- Terminal arithmetic uses highest float32 matmul precision. Compare compressed
  and explicit trees, both seats, sparse beliefs, eager/captured execution and
  scoring across block boundaries.
- Hybrid152k supplies evaluation play and variance controls only. It does not
  supply training labels, policy initialization or the expansion proposal.
- Report actual query-ply/source coverage, separate held-out histories, finite
  targets, zero-sum consistency and per-seat fitting error. Record limitations
  of long learned CFR-AVG solves; do not assume the baseline fixes them.
- Avoid duplicated resumable checkpoints and large policy traces. Preserve
  existing artifacts; no instance changes or deletions are authorized here.

## Starting reference

![Individual seat scores and value-learning diagnostics, updated after each completed round/evaluation](../../figures/pbs_baseline_learning_20261115.png)

| Policy | P1 win %, 95% CI | P2 win %, 95% CI |
|---|---:|---:|
| Four-ply CALL, 512 updates | 49.236 [48.923, 49.548] | 49.439 [48.994, 49.885] |

Reference scorer used 256 independent public trajectories per seat with exact
private-hand integration. Four-ply total runtime was 19.37 minutes, including
1.13 minutes of action controls. New policy runtimes will be measured directly.

## Work log and results

- 04:00: checked processes, GPU and disk before transferring code; no competing
  compute worker. Inspected existing collapsed CALL solver, protected query
  collection, half-mixture model and resumable learning driver.

### Implementation and first GPU timings, 04:16 UTC

Nineteen local checks pass, including complete-tail values/CFR against the
explicit tree, both roles, private iterate/average sampling, independent control
scoring, sparse beliefs, exact frontier provenance and unchanged trajectory RNG.
The full 69-claim GPU study is running; learning waits for GPU smoke/resume gates.

**Deterministic candidate:** all legal actions for four plies; selected opening
frontiers receive two extra actions in the same game. A separate 128-update
shallow opening supplies public reach scores across both hand ranges. Reserve
one eighth of candidate slots for positive-reach exploration; at most 256
prefixes and 200,000 additional edges. Main solve starts fresh with 512 updates.
Later search increases to six/eight/ten plies when its edge count fits 80,000,
and becomes complete with <=12 raises left. All choices are public.

The compressed scorer now explicitly handles branches ending before the maximum
tree depth; it must not treat child -1 as a live decision. Odd terminal tails
finish with the exact forced CALL. Historical uniform-depth tests still pass.

Warm GPU timings below include final value/gap extraction after 64 CFR updates;
they are not measured 512-update end-to-end timings. Claim numbers here are
**one-based**, unlike the zero-based keys in JSON logs.

| Latest claim | Search | Selected batch | Seconds / 64 updates | PBS/s |
|---|---|---:|---:|---:|
| 21 | Four plies | 2 | 2.71 | 0.74 |
| 41 | Four plies | 16 | 2.44 | 6.57 |
| 49 | Four plies | 32 | 1.33 | 24.04 |
| 53 | Eight plies | 4 | 1.60 | 2.51 |
| 57 | Complete, 12 raises remain | 32 | 1.40 | 22.87 |
| 61 | Complete, 8 raises remain | 256/512 | 0.66/1.31 | 388/390 |

### Repeated-learning recipe being validated

- Cold 512-wide half-mixture residual model, fixed P1/P2 heads, augmented-density
  inputs plus both half-mixture vectors; initial output correction exactly zero.
- 4,096 self-play episodes per round; 512 CFR updates. Four-ply opening shared
  across episodes. Two-ply learned search where >20 raises remain, four-ply at
  13–20, complete terminal search at <=12. **The learned run is not four plies
  everywhere**: the broad neural opening still has a substantial cost.
- Teachers use 1,024 updates: four plies at 13–28 remaining raises, two above28;
  terminal teachers use512. Thus the expensive early query teachers are stronger
  in iteration count, but not all are deeper. Report this limitation explicitly.
- Query compute is at most half collection time, capped at15 minutes/round,
  protected 50/30/20 by source (opening/other early/later), up to4,096 labels.
  Capture16 refresh points with independent uniform/reach query sampling;
  64 samples of each kind per opening half-step instead of the historical32.
- Replay200k with protected source groups, whole-history validation, 90% posterior
  +10% counterfactual hand weighting. Persistent Adam, LR1e-4, up to16k fitting
  updates with held-out selection/early stopping. No opening value label is fed
  into the leaf network, whose baseline requires an existing claim.
- Evaluate first fitted round, then after at least4x the previous evaluation's
  runtime in training (minimum1h).128 trajectories/seat,4,096-rollout controls.
  Use **predeclared unit coefficients** for ongoing learning evaluations, avoiding
  a second expensive opening for calibration. Raw and controlled scores retained.
- One rolling resumable checkpoint, compact round models, latest capture/labels,
  JSONL/status/summary; automatic per-round/evaluation append to this Markdown.

Long learned CFR-AVG numerical sensitivity is still a limitation. Tests establish
implementation identities and finite outputs, not a guarantee of stable or
monotonically improving full-game learning. The deterministic reference remains
available for comparison.

### Deterministic study complete, 04:21 UTC

| Policy | P1 wins %, 95% CI | P2 wins %, 95% CI | Trajectories/seat |
|---|---:|---:|---:|
| Prior four-ply CALL reference | 49.236 [48.923,49.548] | 49.439 [48.994,49.885] | 256 |
| Adaptive CALL, independent pilot coefficients | **49.391 [49.119,49.662]** | **49.387 [48.466,50.309]** | 128 |
| Same adaptive games, fixed unit coefficients | 49.403 [49.136,49.670] | 49.398 [48.728,50.067] | 128 |

The adaptive primary result uses32 independent calibration trajectories/seat,
then128 new confirmation trajectories/seat. Coefficients1.00981/0.80043 were
frozen before confirmation. Unit coefficients are an unbiased secondary check;
the noisier small-pilot P2 coefficient actually gives a wider interval here.
The learning run predeclares unit coefficients rather than choosing them from
each scoring pool. Do not count the two scoring methods as additional games.

Confirmation took **9.98 minutes**, including25.85s of controls. The complete
timing/proposal/pilot/confirmation worker took14.21 minutes. The initial reference
used different public trajectories, so these rows are not a paired comparison.
**There is no established playing-strength improvement.** Both results remain
near hybrid, and the P1 point estimate remains below50%.

The opening selected256 public prefixes, adding42,303 edges. Their combined
reach under the separate shallow proposal was2.383% of initial game mass, not
2.383% of surviving four-ply positions. This is a bounded selective extension,
not a full six-ply opening. The main opening was freshly solved after selection.
Later trees retained all legal actions at their chosen depth.

Artifacts: `artifacts/pbs_baseline_search_20261115/` (timings, extension masks,
pilot, confirmation, coefficients, raw/control scores, results and event log).
This establishes a usable deterministic benchmark and affordable complete tails;
it does not justify spending the rest of the night on the same fixed solver.
Proceeding to the repeated half-mixture correction experiment after smoke gates.

### GPU learning smoke and efficiency checks

The full 69-claim smoke completed collection, query labelling, fitting, controlled
whole-game scoring and checkpoint reload. It used deliberately tiny16-update
solves,32 trajectories for collection,100 fitting steps and4 evaluation
trajectories/seat: its win rates are **not** a strength result.

- Collection67.60s, protected teachers17.18s, fitting1.07s, evaluation65.62s.
- 91 total labels;83 query labels,64 from the actual ply-four opening frontier.
- Fitting error0.13188 to0.08355. Only5 held-out histories/PBS rows in this smoke;
  this confirms the data/fitting path, not generalization.
- Resume gate recovered all91 replay rows and persistent Adam state.

The shared learned opening dominates collection. Consequently production was
increased from the initial1,024 proposal to **4,096 trajectories/round** to
amortize it, and opening query capture doubled. Production starts from zero
correction and empty replay; smoke weights/data are not reused.

The initial high-side batching probe reached an out-of-memory CUDA-graph case.
It did not affect any completed scoring or checkpoints. Remaining cases now run
in isolated processes, preserving successful timings. At latest claim21,
batches4/8/16 delivered3.71/3.77/3.78 PBS/s for64 updates while using roughly
6.2/12.4/24.6GiB: batch4 is preferable. At the earliest later root, batch2 was
within5% of batch4 throughput and batch8 exceeded memory. Full production will
use the measured state-dependent caps. Graph-pool sharing showed negligible
benefit in this test and is not enabled in production.

### Final numerical gate and production configuration, 04:47 UTC

The first eager/graph check failed because its **test harness enabled autograd
during CUDA capture**; production enters search under `torch.no_grad()`.
Removing optional shared graph pools alone did not fix the discrepancy. Matching
the actual production gradient context did: policy and belief-policy differences
are exactly **zero at 1, 4, 16, 64 and 512 updates** on four captured PBSs.
No production algorithm or tolerance was changed to pass this test.

Independent batch-one versus batch-four solves at512 updates had weighted value
RMSE **0.00332 / 0.00465** by seat, with maximum per-hand differences0.0811/0.0338.
This remaining nonlinear numerical sensitivity is reported, not declared solved.
The smoke covers end-to-end collection, teachers, fitting, scoring and resume;
the numerical gate is one representative captured-root cohort, not exhaustive.
Artifacts: `numerical_gate.json`, `numerical_prefixes.json`, and gate logs.

The batch sweep reached the high side: early batches8/64 hit memory limits in
the profiling setup; four-ply late search was tested through batch64. Selected
caps are2/4/8 for two-ply searches from claims1/21/37 onward, and16/32 for
four-ply searches from claims41/49. They select the smallest tested batch within
5% of peak throughput. Four-ply claim49 improves from1.97 PBS/s at batch8 to
2.34 at32;64 gives2.41 for twice the memory. These are64-update measurements.
The initial profiling constructors also had autograd enabled, so their memory
figures are conservative setup observations, not a production allocation claim.

Production starts with **4,096 self-play episodes/round**,512 search updates,
1,024-update query teachers, protected early-frontier labels and200k replay.
The first fitted-round evaluation uses128 trajectories/seat against hybrid152k,
exact hand integration and fixed-unit action controls. Subsequent evaluations
follow at least four times the previous evaluation runtime in training, with a
one-hour minimum. The first point is provisionally expected in **1–2 hours**;
this estimate comes from the tiny smoke, not a completed production round.

Each completed round/evaluation appends here and refreshes the figure. The
supervisor resumes from the last stage checkpoint on a worker error, with at
most two retries before leaving a visible failure. A5GiB disk guard remains.
The lightweight laptop mirror copies the Markdown, figure and JSON summaries;
it does not download replay or checkpoints.

### Learning round 1 — 05:51 UTC

Cumulative training 1.07 h; replay 1,176 PBSs. Protected query labels this round: 159. Held-out weighted RMSE 0.12281 → 0.10636; selected fitting step 1000. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12096, "stratum": {"0": 4096, "1": 4800, "2": 3200}, "source_ply": {"0": 4096, "4": 4800, "6": 3143, "8": 57}, "query_ply": {"4": 4096, "6": 3323, "8": 3005, "10": 1672}, "query_kind": {"0": 6048, "1": 6048}, "query_phase": {"0": 6016, "1": 6080}}`. Detailed per-seat/source metrics are in `summary.json`.

### Round 1 evaluation — 06:28 UTC

P1 **48.417% [47.750, 49.084]**; P2 **40.264% [39.314, 41.215]** against hybrid152k, 128 trajectories/seat. Fixed unit action-control coefficient; 36.9 minutes. This is not exploitability.

### Learning round 2 — 07:39 UTC

Cumulative training 2.25 h; replay 3,319 PBSs. Protected query labels this round: 1,122. Held-out weighted RMSE 0.12677 → 0.10505; selected fitting step 600. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12096, "stratum": {"0": 4096, "1": 4800, "2": 3200}, "source_ply": {"0": 4096, "4": 4800, "6": 3137, "8": 63}, "query_ply": {"4": 4096, "6": 3393, "8": 3150, "10": 1457}, "query_kind": {"0": 6048, "1": 6048}, "query_phase": {"0": 6015, "1": 6081}}`. Detailed per-seat/source metrics are in `summary.json`.

### Learning round 3 — 08:52 UTC

Cumulative training 3.47 h; replay 4,863 PBSs. Protected query labels this round: 519. Held-out weighted RMSE 0.09917 → 0.09776; selected fitting step 200. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12096, "stratum": {"0": 4096, "1": 4800, "2": 3200}, "source_ply": {"0": 4096, "4": 4800, "6": 2998, "8": 202}, "query_ply": {"4": 4096, "6": 3390, "8": 3082, "10": 1482, "12": 46}, "query_kind": {"0": 6048, "1": 6048}, "query_phase": {"0": 6063, "1": 6033}}`. Detailed per-seat/source metrics are in `summary.json`.
