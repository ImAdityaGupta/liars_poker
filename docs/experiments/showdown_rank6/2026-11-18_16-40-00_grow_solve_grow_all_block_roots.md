# Grow–solve–grow at every block root, including the opening

## Question

Can a substantially deeper, jointly re-solved opening and adaptive later blocks
repair weaknesses exposed by repeated responses? The preceding comparison kept
N006's opening fixed; it did not answer this question.

## Policy

- HALF0 continuation values, no learned correction or fitting.
- Complete four-ply base at every block root, including the initial PBS.
- Three growth passes, 32 alternating CFR+ updates each. Recompute ordinary
  reach and approximate unilateral-response reach after each pass.
- Add approximately one base tree's worth of public action edges in total,
  allocated in thirds. Reserve 25% for deviation selection, 75% for ordinary
  reach. All legal actions remain at each expanded node.
- Extensions add two plies; maximum local depth eight. Small tails with at most
  twelve raises are solved to terminal instead.
- Fresh final 512-update solve on the fixed selected topology. Private iterates
  sampled with linear weights; carry each sampled strategy to its actual
  frontier. No mid-block re-solve, no averaging across growth stages.
- Opening uses all 246 hands per player. Later blocks may discard at most
  0.01% of the modeled joint deal mass, with full-hand fallback and full external
  belief vectors retained. This conditional guarantee is not global safety.

Four-ply opening: **1,024,235 action edges**, including CALL and forced terminal
CALLs. Target after growth: **2,048,470**. Full six-ply opening would instead
have 154,617,246 edges. Relative budgets shrink with each later root's tree.

The deviation pass holds the current continuation estimates fixed, computes
each player's response against the other player's average strategy, and ranks
frontiers by resulting reach. It respects private information. It is a cheap
allocation heuristic, not a new full-game best responder or an equilibrium
certificate.

## Evaluation and storage

64 independent public trajectories per seat against each of hybrid152k and
frozen D1(N006), initially 256 scores. Exact compatible-hand integration;
independent hybrid152k rollouts as action controls, fixed coefficient one.
Report raw scores, controlled scores and individual seat 95% Monte Carlo CIs.
No claim of GSG own-D1 exploitability: this attacker still models N006.

The final opening is shared across all requested private draws. Each requested
iterate plays its whole opening block while present on the GPU; save only its
resulting compact state, not a huge array of complete opening strategies.
Later blocks are resolved on demand. Save after every block/game for resume.
The finite evaluation stops when complete; it does not resume old learning.

- VM61054688, RTX5090; no new rental or instance shutdown.
- Artifacts: `artifacts/pbs_gsg_20261118`.
- Dashboard: <http://localhost:18810>.
- Code: `pbs_gsg_search.py`, `pbs_gsg_eval.py`, `run_pbs_gsg.py` in `scripts/`.

## Validation and progress

### 18 November, implementation

The prior compact comparison finished all384 scheduled records before the new
work began. Four older SIGSTOP-suspended workers were terminated under the
instruction to stop previous work, releasing8.7GiB of GPU memory. Completed
records, checkpoints and opening banks remain on disk; receipt saved.

The first opening probe exhausted memory because generic normalization arrays
included every frontier node, and CUDA graph scratch coexisted with large eager
sampling allocations. The GSG path now normalizes only acting decision nodes,
releases obsolete backups promptly, omits sampled copies during selection,
and uses eager execution for the large shared opening. Later solves retain CUDA
graphs. This is an implementation change, not a smaller tree budget.

CPU/GPU tests check edge counts, legal actions, growth budgets, streamed private
iterate/average-belief parity, and continuing past ply four inside a deeper
committed block. A float64 GPU check initially differed by2e-16 due to reduction
order; its tolerance is now1e-12. Full production budgets are timed separately
from reduced-budget gameplay smoke tests.

Results will be appended below as validation, timing and evaluation complete.

### Full-budget opening benchmark, 16:57 UTC

The revised implementation completed the full target: **2,048,468 edges**,
two below the budget because expansions are indivisible. Peak allocated GPU
memory23.41GiB. The final eight-update probe took18.84s, or2.356s/update;
512 updates project to20.1minutes before observer/scoring overhead.

| Growth pass | Edges before growth | Added cumulative | New frontier histories | Selection solve seconds |
|---|---:|---:|---:|---:|
| 1 |1,024,235|341,411|616|39.13|
| 2 |1,365,646|682,822|482|51.29|
| 3 |1,707,057|1,024,233|526|62.95|

The selected ordinary reach per pass was3.546%,1.584%,1.394%; corresponding
deviation scores18.363%,11.298%,8.963%. These use changing strategies and
frontiers, so must not be added into a single coverage claim. The number of
edges alone is not evidence of strong coverage or improved play.

### Launch, 17:14 UTC

All eight reduced-budget whole-game smoke checks passed. A separate check used
the full2,048,468-edge opening with actual hybrid controls and frozen-attacker
queries active; it completed without an allocation failure (19.14GiB peak in
that short check). Six CPU/CUDA solver/gameplay tests passed; dashboard refresh
was checked with empty and populated data, including zoom controls.

Production worker57127 is running512 final opening updates, then on-demand
later GSG blocks. The frozen opening topology is reused from the benchmark;
regrets are reset for the final solve. Its actual frontiers are at four and six
plies; the eight-ply cap does not force an eight-ply branch to be selected.
The first16 final updates took39.47s, consistent with the timing probe.

Both historical attacker-cache layers are read without modification; new
queries have their own cache. Query batching uses four particles at a time,
matching the original frozen-attacker implementation. Every completed block
and score is saved. Dashboard18810 and a small automatic MD/figure report run
separately from the GPU worker. Only this new finite comparison is scheduled;
previous learning jobs will not restart on completion.

Opening solve work alone is about20minutes. Scoring callbacks, new attacker
queries and later block solves add time; this is not a20-minute whole campaign.
Scores completed during opening processing disproportionately contain short
games, so that temporary subset must not be used to judge playing strength.

## Completed evaluation review — 19 November

All 256 scheduled trajectories completed at 03:27:25 UTC, with 64 independent
trajectories per seat and opponent. The worker exited normally; the dashboard
remains available. A subsequent read-only check found the GPU idle. No further
experiment has been launched by this review.

| Fixed opponent | GSG P1 win % [95% CI] | GSG P2 win % [95% CI] | Equal-seat mean % [95% CI] |
|---|---|---|---|
| H152 | 50.551 [49.297, 51.805] | 51.262 [50.458, 52.066] | 50.907 [50.162, 51.651] |
| D1(N006) | 49.405 [44.121, 54.688] | 49.637 [48.410, 50.864] | 49.521 [46.809, 52.232] |

The equal-seat intervals combine the independent seat standard errors. These
are nominal Monte Carlo intervals with the predeclared fixed-unit hybrid
controls; they do not describe attacker approximation error.

### Interpretation

- GSG has a modest measured advantage against H152 in the balanced matchup.
  The P2 result is clearer than P1. Existing HALF0 and A011 results against
  H152 do not establish that GSG is better than either search policy.
- Against the same frozen D1(N006), N006 previously scored 37.978% as P1 and
  48.022% as P2. GSG's point differences are +11.427 and +1.615 percentage
  points. The campaigns use independent streams, not paired games. This is
  encouraging transfer resistance, not GSG own-D1 exploitability: the attacker
  still predicts N006's behavior.
- Earlier suffix-only replacements left P1 near 39–40%. Replacing the opening
  as well is therefore a promising direction. This comparison changes leaf
  model, opening strategy, growth budget and later search together; it does
  not isolate selective opening depth as the cause.
- Do not interpret 1 minus the two D1(N006) seat scores as GSG exploitability.
  The small resulting number would conceal that neither attacker was adapted
  to GSG.

### Where the time went

Production ran from 18 November 17:14:04 to 19 November 03:27:25:
**10.22 hours**. The event log contains 2,769 completed frozen-attacker block
queries totaling **29,785 seconds / 8.27 hours**, about **81%** of production
wall time. These count completed `moment_edges` query events, not cumulative
progress timings. The remaining 1.95 hours include GSG search, controls,
serialization and other overhead; this is not a separately measured solver
time. Production growth solves account for about 16.7 minutes within that
remainder.

There were 2,713 distinct attacker seat/root pairs. Only 56 calls repeated a
previous seat/root, consuming 12.3 minutes after the first calls. Eliminating
repeated queries alone therefore cannot recover most of the time. Batching
distinct compatible workloads and making the moment-query implementation
efficient are the more important opportunities. Numerical/policy parity must
be checked when changing GPU batching.

### Proposed next work — not scheduled

Prioritize comparable own-D1 measurements for HALF0, GSG and A011. Preserve
each target's canonical search budget and private-iteration semantics; GSG
requires particle-specific variable block boundaries, while A011 requires its
historical solver and update schedule. Validate against the established hybrid
D1 control and check sensitivity to the past-hidden-state approximation before
buying narrow sampling intervals. Finish small predetermined cohorts before
reporting interim strength; do not repeat the early-ending completion bias.

A bounded separate diagnostic should compare compressed terminal solving with
continued GSG at equal time budgets on saved encountered PBSs. A terminal tree
fitting memory is not sufficient reason to select it: it must justify its
runtime and may still converge slowly. Keep this diagnostic separate from the
frozen GSG evaluation identity. Averaged-policy resolving is deferred.

<!-- live-gsg -->
## Live whole-game results

256 / 256 scores complete. Latest stage: `complete` at 2026-11-19T03:27:25Z.

| Opponent | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| D1N006 | 49.405% [44.121, 54.688]; n=64 | 49.637% [48.410, 50.864]; n=64 |
| H152 | 50.551% [49.297, 51.805]; n=64 | 51.262% [50.458, 52.066]; n=64 |

Candidate win rates. Fixed opponents, not fresh own-D1 exploitability. Interim intervals are descriptive. During opening processing, completed games are an early-ending subset and must not be interpreted as strength estimates.

![GSG individual seat scores](../../figures/pbs_gsg_20261118.png)
