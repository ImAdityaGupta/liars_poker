# 5v5: frozen policy matrix and more precise evaluation

## Status and decision

**13 November, ~02:11 UTC: A production evaluation running; B queued.**
A finished and saved round12, passed the full-size GPU scoring gates, and
started A011 versus both hybrids with a shared4,096-update opening. B still
finishes round7 before its clean pause. Each queue takes the GPU lock, runs
the frozen panel, and automatically resumes its original learner afterward.
Production evaluation results are pending. This panel is for the
six-rank, five-cards-each, 69-claim game, with 246 rank-count hands per seat.
It is not the four-cards-each experiment which also has 69 claims.

Build a five-agent, ten-matchup panel. Freeze the actual deployed policies,
including search settings, rather than silently substituting newer network
rounds. First fill the inexpensive hybrid-facing part; then add the three
search-versus-search comparisons with independent policy state for each agent.

This measures head-to-head strength and matchup dependence. It does not
replace a best-response/exploitability evaluation. In particular, all five
agents could share a weakness absent from this panel.

## 1. Canonical policy identities

There are three different counts: hybrid training updates, search learner
rounds, and CFR updates inside one deployed local solve. They are not
interchangeable. A learner round collects/search-labels positions and fits a
new network; it is not one CFR iteration.

| Panel ID | Exact training snapshot | Deployed opening | Deployed later search |
|---|---|---|---|
| **H074** | Hybrid published at **74,000 training updates** | Saved averaged hybrid policy | Saved averaged hybrid policy; **zero online CFR updates** |
| **H152** | Hybrid published at **152,000 training updates** | Saved averaged hybrid policy | Saved averaged hybrid policy; **zero online CFR updates** |
| **L030** | Earlier fixed-seat B learner, **round 30**, 10 November | **2 plies, 4,096 CFR updates** | **2 plies, 4,096 updates** at each block |
| **A011** | Stronger-target A learner, **round 11**, 12 November run | **4 plies, 4,096 updates** | Broad adaptive depth; **4,096 / 2,048 / 512 updates** by latest claim |
| **B005** | Stronger-target B learner, **round 5**, 12 November run | **4 plies, 4,096 updates** | Complete two plies plus selected two-ply extensions; same update schedule |

H152 is **not** a 154k policy, nor the 152,517-update resumable state.
H074/H152 include their saved early tables and neural suffixes, not just the
neural weights. A/B round numbers refer to the 12 November stronger-target
runs, not the older representation or depth experiments.

For A011/B005, the update schedule uses the **zero-based latest-claim index**:
opening or index 0-22: 4,096; index 23-47: 2,048; index 48+: 512.
Forced terminal CALLs need no iterative solve. A's later depth is two plies
with more than 20 raises left, three with 9-20 left, and up to four with eight
or fewer, truncated by the actual tree. B's proposal is frozen **H152 even
when its match opponent changes**. All legal actions remain available.

All three search agents use their saved modified CFR-AVG implementation,
residual refresh interval four, and independent private linear iterate draws:

`Pr(T=t) = 2t / (U(U+1)), t=1,...,U`.

They play the sampled current strategy within its block and propagate its
matching average-policy beliefs. Preserve the actual pre-update iterate
convention in code. Do not replace this with the final iterate, a naively
averaged policy, fresh per-action draws inside a retained block, or a common
hidden draw for both agents. L030 has the earlier 1,602-input fixed-seat
CALL-residual network; A011/B005 have 2,664 inputs. This compares complete
agents, not an isolated architecture or equal-compute ablation.

### Artifacts and identity verification

Paths are relative to `/root/liars_poker` on the indicated VM.

| ID | Existing source |
|---|---|
| H074 | A: `artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i/average_policy` |
| H152 | A: same parent, `00152000i/average_policy`; B: `artifacts/reference_hybrid152k/average_policy` |
| L030 | B: `artifacts/pbs55_seat_B_20261110/round0030.pt` |
| A011 | A: `artifacts/pbs_strong_A_20261112/model_slot11.pt` |
| B005 | B: `artifacts/pbs_strong_B_20261112/model_slot05.pt` |

The compact model SHA256 values checked remotely on 13 November are:

- L030: `8257b67400c31dd2f90a13844e4623c057cbd821f1c703c5dc2b1754fa4d075a`.
- A011: `a88dc90d0f475195c3875d3bfaec12e58c20e1e29b3f97bfe01ccfb1238629ca`.
- B005: `60ef7f8eda6da8441a21cda8a3b7c6b3679f4e69366b023c3080205d161687c3`.

The seven components of each hybrid were hashed, including the compressed
prefix components; local receipts are in
`artifacts/pbs_pairwise_plan_20261113/hybrid*_hashes.txt`.
All three compact search models are now preserved under that folder's
`models/`: **54.58 MiB total**, with matching remote/local SHA256 and verified
embedded rounds and input dimensions. The VM's rotating slots therefore
cannot redefine the panel. `scripts/build_pbs_pairwise_manifest.py` writes
the checked identities, component hashes and sample budget to
`artifacts/pbs_pairwise_plan_20261113/canonical_panel.json`. Before any production
match, verify embedded round, model/config hashes, all hybrid dependencies
and solver source hashes. A later network or changed budget gets a new ID.

L030 is the earlier search reference because its 512-per-seat result is
well measured. The old representation A5 is an optional sixth policy, not
part of this initial budget: its tighter paired comparison with L030 was
only +0.047pp [-0.577,+0.671], despite a higher standalone point estimate.

## 2. What already exists, and what is missing

The table gives the **first-named agent's balanced win rate**. Both seat
orientations were scored; all intervals are nominal 95% sampling intervals.

| Matchup | Existing trajectories per seat | Existing balanced result | Planned final sample per seat | Additional sample per seat |
|---|---:|---|---:|---:|
| H074 vs H152 | None located | Missing | **1,048,576 ordinary batched games** | 1,048,576 |
| L030 vs H074 | **512** | **50.616% [50.394,50.838]** | **512**, retain | **0** |
| L030 vs H152 | None | Missing | **512 public trajectories** | **512** |
| A011 vs H074 | None | Missing | **512 public trajectories** | **512** |
| A011 vs H152 | **128** | **50.783% [50.215,51.351]** | **512 public trajectories** | **384** |
| B005 vs H074 | None | Missing | **256 public trajectories** | **256** |
| B005 vs H152 | **128** | **50.715% [50.217,51.212]** | **512 public trajectories** | **384** |
| A011 vs L030 | None | Missing | **256 public trajectories** | **256** |
| B005 vs L030 | None | Missing | **256 public trajectories** | **256** |
| A011 vs B005 | None | Missing | **256 public trajectories** | **256** |

Thus three cells already have data; **seven cells are missing**, and two
existing cells need extensions. New search-match work totals **2,816 public
trajectories per seat across the panel**, or 5,632 across both orientations,
plus the cheap hybrid-only match. These are fixed endpoints, not a rule to
keep sampling until a win becomes significant.

The hybrid-only games use the established tensor policy evaluator and deal
weights. Search matches integrate private hands and sample public trajectories;
the two sample units must be labelled differently. A million hybrid games can
give a roughly 0.07pp balanced half-width at worst-case Bernoulli variance,
assuming independent seat streams; that is a bound/projection, not a measured
runtime or result for this pair.

### Provenance of retained cells

- L030/H074: `artifacts/pbs55_rollout_controls_20261110/confirmation_000.json`
  through `confirmation_003.json` on B; fixed independent-pilot coefficients,
  512 per seat total. Local summary:
  `artifacts/pbs_rollout_control_eval_20261110/results.json`.
- A011/H152: A's `pbs_strong_A_20261112/eval_r0011/pool_000.json`, seed
  **119111426**, 128 per seat.
- B005/H152: B's `pbs_strong_B_20261112/eval_r0005/pool_000.json`, seed
  **59111312**, 128 per seat.

The latter raw pools are now saved locally in
`artifacts/pbs_pairwise_plan_20261113/{A,B}`. Their score arrays reproduce the
published summaries. Do not substitute A9/A7/B3 trajectories, pool different
networks together, or count multiple control estimators of one trajectory as
additional observations. Later learner rounds remain separate policies.

New pools use disjoint stream namespaces and stable trajectory IDs. Retained
128-per-seat pools plus new 384-per-seat pools estimate the same fixed policy,
even if they use different unbiased scoring controls. Also show a **new-data-only
confirmation** for A011 and B005: their earlier observed scores influenced the
choice to include them, so the combined historical interval does not correct
for checkpoint selection. No fresh data are needed merely to recompute a CI
from already-retained raw observations.

## 3. Matrix, interpretation and intervals

Retain the directional matrix `W[i,j] = Pr(P1_i beats P2_j)`. Display a main
balanced matrix:

`M[i,j] = (W[i,j] + 1 - W[j,i]) / 2`.

Thus `M[j,i] = 1-M[i,j]`; compute the reverse cell from the same observations.
The balanced diagonal is 50% by definition, not a measured self-play result.
Directional self-play diagonals may be left blank; a policy's P1 self-play
win rate need not be 50%.

Each cell should show win %, CI, N per seat, canonical IDs, search settings,
and runtime. Clicking it should show the two seat results, raw versus corrected
estimates, old/new pool breakdown, and precision achieved per GPU minute.
Do not label any of these values D1 exploitability. Prefer the matrix to an
Elo-only summary because nontransitive matchups may be the interesting result.

For independent seat streams:

`SE(M) = 0.5 * sqrt(s0^2/n0 + s1^2/n1)`.

The sampling unit is a full public trajectory including its search draws.
The 246-by-246 weighted hand pairs inside it are not independent samples.
If several dependent branches descend from one sampled trajectory, aggregate
them before estimating variance. If using randomized stratification, estimate
variance across independent randomized replicates, not across individual strata.

Reuse common random streams for different matchups when helpful, but report
paired differences only when trajectory IDs and coupling actually match.
Opposite seats keep independent streams initially. For a pooled score using
different fixed estimators by batch, use count weights and the independent
batch variance `sum(n_b*s_b^2)/(sum n_b)^2`. Display per-cell95% intervals;
they are not simultaneous95% coverage of all ten cells. Use an independent
confirmation or a prespecified multiple-comparison correction for a later
claim that one agent beats every other entry.

## 4. What the current variance reduction actually does

This follows the control-variate principle in
[AIVAT](https://arxiv.org/abs/1612.06915), alongside exact private-hand
integration. It is not a claim that our code implements every part of AIVAT.

The scorer maintains the actual joint posterior
`W(x,y) proportional to deal(x,y) * actual action likelihoods`.
At a decision it integrates the acting hand to obtain the true marginal
action probabilities `p(a)`. For an arbitrary baseline vector `b(a)`, add:

`C = sum_a p(a)*b(a) - b(sampled_action)`.

Conditional on the state and independent baseline randomness, `E[C]=0`.
Use the same baseline vector in both terms. Consequently a cheap or inaccurate
baseline changes variance, not the expected score. Fixed coefficients multiplying
these controls preserve that property. Never clip corrected trajectory scores
to [0,1].

Current controls use a neural prediction, exact immediate CALL, and cheap
hybrid continuations. CALL is evaluated conditional on the **actual CALL
likelihood**. Raise rollouts sample compatible hands from the actual posterior
**after that candidate raise**, then follow the cheap hybrid. Each rollout
policy only sees its own hand; both hands are available to the scorer.
Separate RNG streams prevent the auxiliary simulations from changing actual play.

All agents' public actions have known probabilities here, so both players'
actions can receive controls. Root and later private CFR-iterate draws are
still additional randomness; the present action controls do not explicitly
integrate or correct that choice.

### Proposed matrix scorer

- Retain exact deal/blocker integration and exact conditional CALL.
- Keep a fixed cheap hybrid as the scoring baseline, independent of which
  agent is the match opponent. H152 is available; H074 can retain its role in
  historical pools. A search opponent must not accidentally replace the cheap
  baseline and make every auxiliary rollout perform nested searches.
- Increase the cheap baseline to **4,096 rollouts per candidate raise** for
  new production pools, subject to parity/memory/timing checks. Retain the
  nested first1,024 samples as a secondary score on the same trajectories.
  These are cheap **scoring rollouts**, unrelated to the4,096 CFR updates
  defining a search policy; they do not change that policy's actions.
- Transfer the existing independent-pilot coefficients unchanged initially.
  Record the neural baseline identity separately from the playing policies;
  legacy L030 can supply a fixed scorer network where needed for a common
  search-versus-search interface. Its accuracy affects variance only.
- Primary new-pool estimator is declared before results: the combined4,096
  control. Existing1,024-control pools remain valid. Do not claim retroactively
  to have generated4,096 controls for old trajectories whose decision-level
  baselines were not saved.
- Preserve the131,072-row rollout work cap: at4,096 rollouts, start with32
  candidate actions per chunk, instead of128 at1,024. Sweep that auxiliary
  chunking separately from the search numerical batches.

## 5. Additional precision work completed for this plan

Script: `scripts/analyze_pbs_pairwise_precision.py`. It reads saved arrays,
uses CPU NumPy only, and writes
`artifacts/pbs_pairwise_plan_20261113/precision_analysis.json`.
Neither training run was paused. These are retrospective diagnostics, not
new matches or new confirmation evidence.

![Measured inputs and precision projections](../../figures/pbs55_pairwise_precision_plan_20261113.png)

### A. Controls remain useful; simple retuning does not add much

| Saved pool | Raw balanced CI half-width | Existing combined control | Rollout-only control | Unit rollout coefficient |
|---|---:|---:|---:|---:|
| A9,128/seat | 1.690pp | **0.439pp** | 0.451pp | 0.464pp |
| A11,128/seat | 1.708pp | **0.568pp** | 0.561pp | 0.581pp |
| B3,128/seat | 1.727pp | **0.602pp** | 0.617pp | 0.620pp |
| B5,128/seat | 1.686pp | **0.497pp** | 0.523pp | 0.527pp |

Fitting coefficients on A9 and applying them to independent A11 gives0.576pp,
slightly worse than0.568. B3-to-B5 gives0.504pp, slightly worse than0.497.
There is no evidence here to replace the existing frozen coefficients.

Under an equal-cost assumption, the best allocation between seats inferred
from these observed variances improves variance by only0.2-4.0%. For A11 the
ideal P1 share is58.7%; for B5,60.0%. This is a small lever. These are oracle
allocations estimated retrospectively, not a demonstrated prospective gain.

### B. A substantial part of residual variance is baseline simulation noise

The historical L030/H074 confirmation retained nested64/256/1,024 rollout
controls on the **same512 trajectories per seat**. For conditionally IID,
nested rollout samples:

`Var(C_m-C_1024)/(1024/m-1)`

estimates the Monte Carlo variance of the1,024-rollout control. Multiply by
the square of its fixed coefficient to express its contribution to the
combined score. The auxiliary RNG is independent of actual play, which is
essential to this interpretation.

| Seat | Estimate from64 versus1,024 | Estimate from256 versus1,024 |
|---|---:|---:|
| P1 | 47.7% of remaining variance | **45.1%** |
| P2 | 37.3% | **37.1%** |

The agreement of the two comparisons is encouraging. Using the256-based
component estimate and leaving everything else fixed projects:

| Cheap rollouts/action | Balanced half-width at512/seat | Status |
|---|---:|---|
| 1,024 | **0.222pp** | Measured |
| 4,096 | **0.185pp** | Projection: about17% narrower |
| 16,384 | **0.174pp** | Projection: diminishing return |

This estimates about1.45x less variance at4,096, not a fourfold reduction.
The historical baseline overhead was1.72% of runtime; fourfold baseline work
would imply roughly5% more total runtime if it scales linearly. Current A11
and B5 baseline work is only about20seconds per128-per-seat pool. Thus4,096
is a plausible inexpensive precision gain. It has **not yet been timed or
confirmed on new policies**. Do not extrapolate the historical noise fraction
as a guaranteed property of search-versus-search matches.

### C. Amortizing the four-ply opening is the clearest measured opportunity

Current A11:32.52minutes opening +4.00minutes remaining work at128/seat.
Current B5:31.88minutes opening +27.77minutes remaining work at128/seat.
With the same opening and linearly scaled remaining work:

| Agent / N per seat | Projected total minutes | Projected CI half-width |
|---|---:|---:|
| A11 /128 | **36.52 measured** | **0.568pp measured** |
| A11 /256 | 40.53 | 0.402pp |
| A11 /512 | **48.53** | **0.284pp** |
| A11 /1,024 | 64.54 | 0.201pp |
| B5 /128 | **59.66 measured** | **0.497pp measured** |
| B5 /256 | 87.43 | 0.352pp |
| B5 /512 | **142.97** | **0.249pp** |

These projections use the existing1,024-rollout control, not the additional
gain in B above. They assume unchanged visitation/variance and adequate batch
occupancy. They describe a fresh combined evaluation, not just the additional
cost of extending an old result. A new extension still needs an opening pass
unless the required opening material was retained.

This motivates512/seat for A and the important B/H152 comparison, while
starting B/H074 and search-versus-search cells at256. The existing multi-fixed-
opponent evaluator can share one opening across H074/H152. It needs bookkeeping
for unequal new sample counts and per-opponent progress before this plan runs.
Do not restart the opening separately for every128-trajectory reporting chunk.

## 6. Further improvements worth implementing after the basic panel works

### First: a control for the private opening iterate

During the already-required opening pass, retain an inexpensive scalar
baseline `g_t` for each iterate. For example, contract the current opening
action policy against precomputed immediate-CALL payoffs; a second candidate
can use an already-computed root backup. These are heuristic baselines, not
new policy actions or assumed exact game values.

Compute `g_bar = sum_t w_t*g_t` and, for a trajectory selecting T, add
`g_bar-g_T`. Its expectation is zero under the **canonical linear weights**.
A full4,096-entry float64 scalar trace is only32KiB per baseline: no full
strategy trace is necessary. This specifically targets randomness not covered
by the current action corrections. Whether it correlates enough with final
score must be measured; this plan makes no speedup claim.

Start with the opening, which is already swept fully. Later solves may stop
at the largest sampled iterate; their uncomputed suffix cannot simply be
included in an exact baseline average. For two searching agents, preserve
independent private draws and keep their scalar controls separate. Fit new
coefficients on independent calibration data, or predeclare a coefficient
and report its precision on fresh data. Never fit on the scored trajectories.

### Second: randomized stratification of opening draws

Stratify the inverse CDF of the linear iterate distribution, rather than
changing it to uniform-over-iterations. Use independent randomized replicates,
for example16 replicates of32 trajectories at512 total, and independent
randomizations for the two agents. Within-replicate observations are dependent;
use replicate-level intervals. Do not correlate the two players' private
iterates by giving them the same stratum or random number. Log actual draws
so this variance component can finally be measured rather than guessed.

### Third: selectively integrate terminal branches

At a decision, exact CALL peeling can replace sampling CALL/raise with
`p_call*v_call + (1-p_call)*sampled_raise_continuation`.
This preserves the fixed policy's expected score but forces continuation
even when the real trajectory would often end. Applying it everywhere can
make every trajectory very long. Test only a few early/high-value decisions,
with proper branch weights and cluster CIs. Keep this behind the cheaper
opening reuse and baseline-noise improvements; no present gain is asserted.

Adding more IID deal samples is not the first priority: the search scorer
already integrates all compatible private hands. Likewise, changing an
agent's search budget to save evaluation time changes the agent and requires
a different matrix ID.

## 7. Search-versus-search: required implementation and validation

The current evaluator has one searching agent and a history-to-policy fixed
opponent interface. A second searching agent is **not** a stateless replacement
for that interface. Maintain:

1. One actual joint scoring posterior W.
2. Agent i's own two belief factors, retained local block and private iterate.
3. Agent j's corresponding independent state.

Both controllers observe public actions. Each updates its own internal PBS
with its own prescribed average-policy likelihoods, while W uses the actual
played action likelihoods. They may reach their block boundaries at different
times. Do not feed the scorer's joint posterior or the other agent's hidden
iterate into a resolver. A two-ply legacy agent and a four-ply agent must
retain their different boundary schedules.

### Opening memory and replay

Streaming one current four-ply strategy against a cheap fixed opponent already
works. Two searching agents can request rows from different private iterates
after seeing each other's actions; storing hundreds of entire four-ply
strategies would be too large.

Use staged row extraction: stream the deterministic opening solves and retain
only the requested public-prefix/action/hand rows, matching average-belief
rows, and small trajectory states. Replay a frozen opening pass when later
public actions reveal additional row queries. Batch all panel matchups needing
that policy in the same pass. Some extra full opening passes are expected;
budget a measured gate before promising a matrix runtime. Do not replace this
with replay under a different network or a finite retained-iterate population.

Every requested draw has an exact integer ID in1..U. Reruns must return the
same action and belief rows for that ID. Preserve source/numerical settings
and validate that batching does not materially redefine the policy. Cache keys
include full policy ID, actual public history, PBS, local root actor, depth
selection and iterate; caching arbitrary later roots by latest claim alone
would be incorrect.

### Gates before production

- Embedded snapshot round, model hashes, policy dependencies and search budgets
  agree with the canonical manifest; verify all required hybrid prefix files.
- One-search/one-fixed mode reproduces the established evaluator on the same
  streams, including both seats and average-belief handoff.
- Small5v5 trajectory checks with distinct agent seeds, unequal depths, and
  terminal endings compare batched/staged evaluation with an independent
  sequential reference. Reduced-budget checks are excluded from strength scores.
- Known small terminal subtrees verify hand/blocker integration and zero-mean
  action controls by enumeration. Search RNG remains untouched by controls.
- Shared opening rows match independently replayed rows at selected iterate
  IDs; no averaging over a small fixed hidden-seed population is substituted.
- 4,096-rollout controls obey the memory cap and keep actual policy actions
  and raw trajectory scores unchanged under matched play streams. Compare the
  nested1,024 control with a1,024-only calculation using the same explicit
  auxiliary rollout tape. Merely changing the allocated rollout count can
  change the old sequential auxiliary RNG stream; corrected historical scores
  need not be bit-identical under a different auxiliary tape. Retain raw and
  corrected observations for audit.

## 8. Execution and reporting plan

**Authorized and queued on both GPUs.** Training pauses cleanly after the
current round and resumes independently when each shard finishes.

1. Finalize canonical manifests/local compact-model copies. Validate the
   enhanced fixed-opponent scorer and4,096-rollout baseline independently.
2. At authorized checkpoint boundaries, evaluate H074/H152 with the tensor
   path; L030/H152; then A011 and B005 against both hybrids using one opening
   pass per search policy where possible. Keep existing pool IDs out of new RNG
   namespaces. Save observations/progress every64 or128 trajectories.
3. Validate/timestamp staged search-versus-search and fill A011/L030,
   B005/L030, A011/B005 at the declared256-per-seat endpoints.
4. Show the complete matrix with CIs and compute costs; consider any further
   precision extension as a separately declared batch, not sign-based stopping.

For scale, the measured components project roughly60minutes for A's two
hybrid-facing new pools together,171minutes for B's, and about42minutes for
L030/H152 at512/seat, before larger-baseline overhead, loading and the cheap
hybrid match. That is about4.5GPU-hours for the known fixed-opponent work.
These use existing128 samples for the two extensions and do not include the
three unbenchmarked search-versus-search cells. A credible total elapsed-time
estimate requires measuring their staged opening passes. Two GPUs can divide
independent policy groups; ordinary learners should not contend with these
search matches on the same GPU.

No new value network or attacker training is required. No artifacts need to be
deleted. The main near-term precision recommendation is **larger, shared-opening
evaluation pools plus4,096 cheap rollout controls**, with hidden-iterate
correction as the next targeted improvement.

## 9. Implemented queue, validation and resumption

| GPU | Ordered finite evaluation work | Then |
|---|---|---|
| A / 18805 | A011 versus H074 (512/seat) and H152 (384 new/seat), sharing one opening; H074/H152 (1,048,576 ordinary games/seat); L030/H152 (512/seat); A011/L030 (256/seat); A011/B005 (256/seat) | Resume `pbs_strong_A_20261112` indefinitely |
| B / 18810 | B005 versus H074 (256/seat) and H152 (384 new/seat), sharing one opening; B005/L030 (256/seat) | Resume `pbs_strong_B_20261112` indefinitely |

The two 384-sample extensions bring A011/H152 and B005/H152 to 512/seat
including their existing independent 128-sample pools. L030/H074 already has
512/seat and is retained. Thus there are 5,632 new integrated public
trajectories plus the cheap hybrid games. Each new pool has a distinct seed
namespace. Selection of A11/B5 used historical results, so new-data-only
estimates remain the confirmation view; pooled estimates are descriptive.

The production primary scorer uses 4,096 cheap hybrid rollouts per candidate
raise, retaining nested 1,024-rollout controls on the same real trajectories.
These are scoring rollouts, not extra search updates. Coefficients remain
frozen from the independent legacy calibration. The baseline rollout policy is
H152 on both sides, even in search/search matches; B005's expansion guide also
stays H152, regardless of opponent. Report both scorer variants and raw scores.

The runner probes 16/32/64 action chunks (65,536/131,072/262,144 rollout hand
rows). It chooses the faster of the first two for production, retaining the
131,072-row memory ceiling while the large opening engine is alive. The wider
probe records possible headroom without assuming it fits alongside that engine.

Search/search evaluation retains **two separate internal belief states** plus
the evaluator's actual joint posterior. For a four-ply opening, the first pass
copies only the first two levels at each requested private iterate. After the
first two public actions, a second deterministic pass extracts the remaining
rows below the prefixes actually visited. CPU storage holds these compact
rows; no bank of complete four-ply iterates is retained. Local blocks may end
at different times for the two agents. This version shares openings across
fixed hybrid opponents, but does not yet reuse a root pass across different
search/search pairings; its extra opening cost is logged explicitly.

Validation completed before queue installation:

- All three compact model hashes/embedded rounds and all 14 hybrid component
  hashes verified on both machines; deployed solver dependencies checked.
- 13 CPU tests passed, including independent sequential-versus-batched
  two-search scoring, unequal block depths, separate private draws, distinct
  current/average profiles, two-pass opening extraction, unequal fixed-opponent
  pool sizes, and the existing deeper CFR-AVG/forest arithmetic checks.
- Actual 5v5 GPU checks passed on A: raw score difference **0.0** with scoring
  controls enabled/disabled; A/B cross-play smoke **18.58s**. B repeats these
  checks at the start of its shard. Reduced-budget gate games never enter the
  strength scores. Ten additional control-variate/blocker tests also passed
  locally (the14-test focused run includes four pairwise tests).

A's auxiliary timing panel contained528 candidate-action roots /2,162,688
cheap trajectories. Action chunks16/32/64 took0.544/0.350/0.263s respectively.
Production uses32 to retain the planned131,072-row memory ceiling alongside
the full opening engine. These are small timing-panel results, not full-match
runtime estimates. The initial full A evaluation used30,004MiB GPU memory;
no memory reduction of the canonical search recipe was needed.

Files:

- `scripts/run_pbs_pairwise_matrix.py`: finite shard, immutable identity checks,
  baseline tuning, scores and raw observations.
- `scripts/pbs_pairwise_search_eval.py`: independent hidden blocks and compact
  two-pass opening extraction.
- `scripts/queue_pbs_pairwise_matrix.py`: clean-pause wait and automatic resume.
- Remote output: `artifacts/pbs_pairwise_matrix_20261113/{A,B}/`.
- Existing dashboards: <http://localhost:18805> and <http://localhost:18810>.

The supervisor records an evaluation failure and still restarts the learner,
so an unsuccessful optional match does not leave a rented GPU idle. The error
remains visible in the dashboard and `supervisor.json`; it is not recorded as
successful evaluation. Completed task files allow a subsequent queue retry to
skip finished pairings. No policy, replay buffer or training checkpoint was
deleted; no rental was stopped.

## 10. Initial completed results — 13 November, approximately 03:36 UTC

These are completed, declared-size evaluation pools. Percentages and 95% CIs
are from the named policy's perspective. The balanced score gives equal weight
to the two seats; it is a head-to-head score, **not exploitability**.

| Policy | Opponent | New samples per seat | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---|---:|---:|---:|---:|
| A011 | H074 | 512 integrated trajectories | 51.958 [51.632, 52.284] | 49.554 [49.312, 49.795] | **50.756 [50.553, 50.959]** |
| A011 | H152 | 384 integrated trajectories | 51.936 [51.565, 52.307] | 49.467 [49.200, 49.734] | **50.701 [50.473, 50.930]** |
| H074 | H152 | 1,048,576 ordinary games | 49.816 [49.720, 49.912] | 49.642 [49.546, 49.738] | **49.729 [49.661, 49.797]** |

The A011 rows use the prespecified combined4096 scorer and frozen coefficients.
The H152 confirmation row excludes the old128/seat used when selecting A011.
Pooling old and new observations with their common combined1024 scorer gives
50.701% [50.454, 50.947], a descriptive result that agrees with confirmation.

### Interpretation

- A011's small advantage over both hybrids survives fresh evaluation. Against
  H152, the new-data balanced margin is +0.701 percentage points, with a95% CI
  of +0.473 to +0.930pp. This is stronger evidence than the earlier128-sample
  result, without suggesting a large overall advantage.
- The gain is concentrated in P1. Against the same H152 opponent, A011's P1
  score is2.120pp higher than H074's; its P2 score is0.175pp lower, with that
  smaller difference unresolved by current sampling uncertainty. A seat score
  alone being above/below50% does not establish that seat's distance from Nash.
- H152 beats H074 by a balanced0.271pp [0.203,0.339]. The extra hybrid training
  therefore produced a measurable improvement in this particular matchup.
- Historical L030/H074 scored50.616% [50.394,50.838]. A011's50.756% against H074
  is only0.140pp higher; that difference is not resolved. The queued direct
  A011/L030 match remains important. Neither beating a common opponent nor
  comparing these margins proves a transitive policy ranking.

### Precision and runtime

| A011 matchup | CI half-width, combined1024 | CI half-width, combined4096 | Variance-efficiency ratio |
|---|---:|---:|---:|
| H074 | 0.242pp | 0.203pp | 1.419x |
| H152 | 0.268pp | 0.228pp | 1.376x |

Both scorers use the same actual trajectories. The larger cheap baseline gives
15–16% narrower CIs: the1024 version would need about38–42% more trajectories
to match this precision, if the observed variances persist. Full scoring
controls reduce variance by about13–28x relative to the uncorrected,
hand-integrated trajectory scores, depending on seat and opponent. This is a
variance comparison, not a measured13–28x wall-time speedup.

A011's two hybrid matchups together took60.4minutes, including37.1minutes for
the shared opening. Cheap rollout baselines took4.84minutes within that total.
Control time is already included in solve/evaluation time and must not be
added again. L030/H152 is now running; partial scores are not used above.
Compact local result summary:
`artifacts/pbs_pairwise_plan_20261113/initial_A_summary.json`.

### Why B has not started evaluation yet

The B queue is waiting for a clean pause, not failing to launch. The learner
checks `PAUSE` only between complete rounds. At03:35UTC it was still processing
round7 query labels:2,976 completed,43.7minutes spent of a78.8minute budget,
with GPU utilization100%. Older-label refresh (up to another15.8minutes,
subject to batch completion) and fitting follow before the round is saved.
Estimated remaining wait was roughly45–60minutes, not a guaranteed deadline.
Claim indices are visited in randomized groups, so a late latest-claim index
does not itself mean that labeling is almost finished.

This is an overly coarse pause boundary for an interactive request; it explains
the delay without indicating idle hardware. The durable evaluation queue and
automatic training resumption remain installed. No running process was killed,
and no collected labels or checkpoint state were discarded during this check.

## 11. Complete overnight panel — 13 November, 13:30 UTC review

**All ten unordered matchups are now available:** nine newly evaluated cells
and the retained L030/H074 historical cell. A011 is the broad-search model at
training round11; B005 is the selective-search model at round5; L030 is the
older depth2 model at round30. H074/H152 are the hybrid74k/152k policies. These
identities and search budgets are frozen; the panel does not compare the later
A12/B7 networks. Both new branches use a4-ply4096-update opening and later
4096/2048/512 regional budgets, while L030 uses depth2 with4096 updates per
block. Consequently this compares deployed recipes, not a controlled depth
ablation or equal-time training experiment.

![Complete frozen pairwise matrix and confidence intervals](../../figures/pbs55_pairwise_matrix_20261113.png)

### Complete scores

Every percentage is from the first named policy's perspective. Balanced means
an equal mixture of playing first and second. Search rows use integrated public
trajectories, with hands marginalized; the hybrid/hybrid row uses ordinary
games. The auxiliary rollout count and the number of hand pairs are not the
sample size. All intervals below are individual95% sampling intervals, without
adjustment for inspecting multiple comparisons.

| Policy | Opponent | Samples/seat | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |
|---|---|---:|---:|---:|---:|
| L030 | H074 | 512 | 51.901 [51.586, 52.216] | 49.331 [49.018, 49.644] | 50.616 [50.394, 50.838] |
| A011 | H074 | 512 | 51.958 [51.632, 52.284] | 49.554 [49.312, 49.795] | 50.756 [50.553, 50.959] |
| A011 | H152 | 384 | 51.936 [51.565, 52.307] | 49.467 [49.200, 49.734] | 50.701 [50.473, 50.930] |
| H074 | H152 | 1,048,576 | 49.816 [49.720, 49.912] | 49.642 [49.546, 49.738] | 49.729 [49.661, 49.797] |
| L030 | H152 | 512 | 51.567 [51.252, 51.883] | 48.981 [48.733, 49.228] | 50.274 [50.074, 50.474] |
| A011 | L030 | 256 | 51.979 [51.565, 52.393] | 48.229 [47.790, 48.667] | 50.104 [49.803, 50.405] |
| A011 | B005 | 256 | 52.278 [51.750, 52.805] | 48.523 [48.079, 48.968] | 50.400 [50.055, 50.745] |
| B005 | H074 | 256 | 51.974 [51.505, 52.443] | 49.636 [49.285, 49.987] | 50.805 [50.512, 51.098] |
| B005 | H152 | 384 | 51.158 [50.713, 51.602] | 49.346 [49.000, 49.691] | 50.252 [49.970, 50.533] |
| B005 | L030 | 256 | 52.081 [51.673, 52.489] | 47.622 [47.024, 48.220] | 49.851 [49.489, 50.213] |

Primary scoring is combined4096 except the retained L030/H074 combined1024
pool. A011/H152 and B005/H152 show only new confirmation data. Descriptive
old128+new384 pools, using their common1024 baseline, give A01150.701%
[50.454,50.947] and B00550.361% [50.091,50.631]. These pooled estimates are
not independent confirmations of the checkpoint selection.

### What the matrix changes in our interpretation

1. **A011's modest hybrid advantage holds up.** It beats both hybrid policies
   in fresh samples. Against H152, the0.701pp advantage is substantially better
   supported than the earlier128-sample result. H152 also beats H074 by0.271pp
   [0.203,0.339], confirming that the stronger benchmark really differs.
2. **There is no demonstrated large improvement over the old research policy.**
   A011/L030 is50.104% [49.803,50.405]. This is consistent with a small gain,
   a small loss, or a tie. A011's larger margin against H152 does not translate
   into an equally large direct advantage over L030. Matchup dependence matters.
3. **Selective B has not earned its extra cost yet.** B005 beats H074, but its
   independent H152 confirmation interval crosses50%. A011/B005 favours A by
   0.400pp, with a nominal interval just excluding zero. Treat that as suggestive
   across a ten-cell panel, not decisive evidence of a universal ranking. B005
   versus L030 remains unresolved. Different training ages and budgets prevent
   attributing this solely to the selective-tree architecture.
4. **B005 did not deteriorate during this evaluation.** Its network was frozen.
   The initial H152 estimate was50.715%; the new confirmation is50.252%.
   Sampling variation and selecting a promising checkpoint can explain the
   discrepancy. The difference itself is not resolved at95%. It is a useful
   warning against extrapolating from128 trajectories per seat.
5. **P1 provides most of the observed hybrid-facing gain.** A011/H152 scores
   51.936% as P1 and49.467% as P2. Compare these with H074/H152's49.816% and
   49.642% respectively. However, a P2 win rate below50% alone does not mean
   that the P2 strategy is farther from equilibrium: the seats need not have
   equal game value. In research/research matches, the first player commonly
   wins about52%, so balanced scores are essential.
6. **This panel does not measure exploitability.** It is stronger evidence of
   broad fixed-opponent performance than a single benchmark, but no policy
   here is an independently optimized attacker. We have not established that
   more search depth or more training monotonically reduces exploitability.

### What continued learning achieved before the evaluation pause

The completed training states are A12 and B7. The overnight comparison used
A11/B5, so it cannot establish the strength of A12/B7. A12 has150,708 replay
positions; B7 has65,339, both below the300k capacity. Replay eviction is not
yet limiting these runs.

| Diagnostic | A | B |
|---|---:|---:|
| Latest completed training round | 12 | 7 |
| Latest round duration, excluding match evaluation | 113.2 min | 255.2 min |
| Latest round fitting time | 26.4 s | 30.8 s |
| Latest held-out weighted value RMSE, before → after fitting | 0.1243 → 0.1212 | 0.1513 → 0.1442 |
| Latest fresh-position RMSE after fitting | 0.1222 | 0.1432 |
| Selected fitting update | 3,400 | 3,300 |

A's overall diagnostic fell from0.1527 at round5 to0.1212 at round12; B's from
0.1533 at round5 to0.1442 at round7. Provided-target fitting still improves.
These are evolving replay/validation distributions with different generated
targets across arms, not a common oracle test. They do not prove accurate
equilibrium values or that A has intrinsically better representations.
Within each final fitting call the before/after comparison is more directly
interpretable: the model did improve on the held-out target set used there.

Most compute still goes into obtaining labels and search, not fitting. A12
spent84.1min collecting,22.1min on query labels,6.6min refreshing older labels,
and0.44min fitting. B7 spent157.6,81.3,15.9 and0.51min respectively. A produced
13,127 new labels in its final round; B8,320. More rounds still improve the
fit, but the panel has not established a large corresponding playing-strength
gain. Increasing the fitting-step cap alone would not address these timings;
the fitter currently selects much earlier steps using validation.

### Evaluation cost and precision

| GPU | Task | Minutes |
|---|---|---:|
| A | A011 versus both hybrids, shared opening | 60.4 |
| A | H074/H152 tensor games | 0.05 |
| A | L030/H152 | 46.1 |
| A | A011/L030 | 92.2 |
| A | A011/B005 | 192.5 |
| B | B005 versus both hybrids, shared opening | 126.6 |
| B | B005/L030 | 132.6 |

Total measured tasks consumed10.84GPU-hours, split6.52h on A and4.32h on B,
excluding gates, I/O overhead and the wait for training to pause. Search/search
matches are still expensive. A011/B005 spent128.1 of192.5minutes on opening
passes: compact storage currently trades extra deterministic opening passes
for avoiding storage of every complete four-ply iterate. Reusing those passes
across opponents is a concrete remaining efficiency opportunity.

The4096 auxiliary-rollout scorer improved measured variance efficiency by
1.19–1.51x over1024 across the new search matchups, corresponding to roughly
8–19% narrower CIs on the same real trajectories. Stronger auxiliary baselines
are worthwhile, but do not remove the cost of running the policies themselves.
Balanced interval half-widths are about0.20–0.36pp for the search policies;
hybrid/hybrid is0.068pp. These precisions are useful for moderate differences,
while some0.1–0.3pp research-policy differences remain unresolved.

### Restart failure, repair and current state

Both evaluation queues completed with return code0. Automatic resumption then
failed: `tmux has-session -t pbs_strong_A` also matches the prefix
`pbs_strong_A_dashboard` (similarly for B). The queue mistook the still-live
dashboard for a still-live learner, waited60s, and raised an exception. Its
status unfortunately remained `resuming_training` rather than exposing this
exception. Both GPUs were idle when inspected at approximately13:25UTC;
there was no additional training during that idle interval. Evaluation results
and saved learner state were intact.

Changed the queue to exact session matching (`=name`), added visible
`resume_failed` status on restart exceptions, and added a guarded `--resume-only`
recovery path. Two regression tests passed, including a dashboard-only session
and a failed launch. Synced only this supervisor file. Both saved learners were
restarted around13:30UTC and verified advancing with GPU activity: A collecting
round13, B doing its already-due round7 evaluation before continuing training.
No solver recipe, model, scoring data or checkpoint was changed or discarded.

**Recommendation:** prefer A as the current practical direction; keep L030 as
a serious benchmark. The next assessment should use the latest resumed
checkpoints against both H152 and L030, rather than interpreting a single
hybrid-facing improvement as a general breakthrough. For research, prioritize
better training signal per unit search cost and an independent attacker over
simply making B's current selective solves more expensive. Neither existing
run was stopped or reconfigured during this analysis.

Reproduction and locally retained data:

- `scripts/analyze_pbs_pairwise_overnight.py`: collect summaries, preserve
  compressed dashboard/result snapshots, and draw the matrix.
- `artifacts/pbs_pairwise_overnight_20261113/{A,B}_dashboard.json.gz`: captured
  complete input records including raw observations.
- `artifacts/pbs_pairwise_overnight_20261113/analysis.json`: extracted estimates,
  timing and training diagnostics; `scores.md`: numeric table.
- Figure: `docs/figures/pbs55_pairwise_matrix_20261113.png`.
