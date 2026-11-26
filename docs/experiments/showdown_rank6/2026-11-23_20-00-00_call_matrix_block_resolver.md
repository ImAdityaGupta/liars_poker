# A011-style block search with explicit CALL/M leaves

23 November 2026. Implementation and finite frozen-model evaluation authorized.

## Question

Does the successful learned CALL/M continuation model also work inside A011's
uniform block-search architecture? This separates the continuation model from
the current growing-tree search and root gadget. It is not a reproduction of
ReBel, and the current study does not train a new matrix.

## Frozen recipe

- Six ranks, five cards each, 69 claims; all 246 hands and all legal actions.
- Projected cycle21 matrix: `matrix_fit_review_20261122/projected_payoff.pt`.
- Opening: full four plies, 4,096 alternating CFR+ updates, shared across games.
- Later: two plies with more than 20 raises left; three with 9–20; up to four
  with eight or fewer. Updates: 4,096 at claim indices 0–22, 2,048 at 23–47,
  512 at 48+. This matches A011's declared schedule.
- Each nonterminal frontier contains an explicit CALL/CONTINUE decision for
  the correct acting player, with its own regrets and realization average.
- M is fixed within and between these evaluation solves. Range contractions
  are recomputed each update. No neural inference or CFR-AVG finite difference.
- Independent private linear iterate draws; retain each entire sampled block
  and its matching average-belief policy. Resolve only at block boundaries.
- No root gadget, hand pruning, or selective public expansion.

## Validation and timing gates

1. Independent tiny-game terminal payoff/zero-sum checks, both seats and odd
   depths; compare even blocks with the existing explicit CALL/M engine.
2. Explicit weighted-iterate enumeration checks policy moments and frontier
   averages, including zero-own-support hands. Check checkpoint/resume parity.
3. CUDA eager/graph and batch parity. Sweep leaf chunk and practical batch
   sizes on early, middle and late roots. No CPU fallback for GPU experiments.
4. Measure full four-ply opening memory and time before launching 4,096 updates.
5. Start with fixed H152 matches, integrated compatible hands and the existing
   rollout control variate, then assess the cost of hidden-state-safe own-D1.
   Do not equate a finite-particle attacker with the deterministic SoG scorer.

Opening progress and trajectory results must be saved. Use the existing
dashboard and retain historical comparisons. The original learner stops only
after saving/evaluating its current cycle and is resumable with its original
optimizer and replay. No existing artifacts are deleted.

## Execution log

### 20:00 UTC — initial inspection

VM61054688 is healthy: RTX5090 at 100%, 19.3GiB used, approximately 59GiB disk
free. Original learner277538 is labelling human cycle30. Implementation is
isolated in `scripts/pbs_matrix_blocks.py`; no production solver is changed.

### Implementation and numerical checks

The frontier is an actual two-action information set for the player to act:
CALL has the exact payoff, CONTINUE has the frozen learned matrix payoff.
Each hand has its own frontier regrets and realization-weighted strategy sum.
Both payoff heads therefore describe the same strategy. At a real block
boundary we resolve again; the virtual continuation action is not played as
an extra real action. A four-ply block stays committed through both decisions
by each player.

Local tests passed: 14 CPU checks, with the CUDA-only check skipped locally.
The earlier 14-check GPU suite passed; the final suite additionally verifies
the direct full-hand scoring adapter and batched versus separate block play.
The final **15-check CUDA suite passed**, and the dashboard metric-separation
checks passed. Browser verification found no JavaScript errors, retained all
historical comparison rows, and confirmed mobile-width layout.
Checks include independent per-hand-pair payoff enumeration at depths 1–4,
both root actors, comparison with the existing explicit frontier solver,
zero-sum values, linear averaging at zero-own-support hands, and exact resume.

One numerical issue was caught during batching: equal-valued actions could
acquire a spurious regret of about 7e-18 in float64 and normalize to a pure
strategy. The regret tie threshold now scales with compatible opponent
counterfactual mass, rather than the potentially near-zero cancelled value.
It remains relative to the root's reach, so rare ranges are not discarded.
This change is isolated to the new engine.

### GPU optimization measurements

Measured on the existing RTX5090, with the learner temporarily suspended and
then resumed. Timings below cover 32 steady updates after graph construction.
All beliefs remain independent; only matrix products/topologies are batched.

| Root (zero-based last claim) | Batch | Original seconds | Packed seconds | Packed PBS-updates/s |
|---|---:|---:|---:|---:|
| 8, two plies | 1 | 0.503 | 0.096 | 333 |
| 8, two plies | 16 | 0.655 | 0.217 | 2,364 |
| 8, two plies | 64 | 1.18 | 0.852 | 2,404 |
| 35, two plies | 64 | — | 0.240 | 8,550 |
| 55, three plies | 64 | 0.248 | 0.190 | 10,771 |
| 62, four plies | 64 | 0.091 | 0.083 | 24,779 |

The main gain is replacing many small per-claim GEMMs with shape-bucketed
batched products, for both real terminal CALLs and frontier CALL/M values.
Leaf chunk sizes 1,024–16,384 were similar on the small roots. Packed temporary
buffers are capped at 32,768 rows for the large opening. The match scheduler
groups independent later roots by `(latest claim, actor)`, up to 64 games.
The direct full-hand policy adapter also avoids constructing unused fallback
policies intended for compressed hands.

### First comparison and operational plan

Run 256 public trajectories **per seat against Hybrid152**, integrating the
compatible private-hand joint and using 256 cheap hybrid rollouts per control
baseline. Private search iterates remain hidden and are sampled linearly once
per block. Each game has separate action and control random streams.

Historical independent A011/H152 confirmation: P1 51.936% [51.565, 52.307],
P2 49.467% [49.200, 49.734], 384 trajectories/seat. These are fixed-opponent
win rates, not exploitability. A direct comparison with the SoG own-D1 gaps
would mix different metrics and attacker definitions.

Before that panel: full-opening memory/timing checks and a 64-update,
four-trajectories-per-seat integration smoke. The smoke is not a strength
result. Opening regrets and trajectory states are saved for resumption;
the production opening checkpoints every 512 updates. Later states and scores
are saved after every completed block/game.
Live scores use consecutive trajectory-index prefixes in each seat; fast
finishing games cannot bias a provisional panel through completion order.
The final opening checkpoint retains the full linear realization sums as
well as regrets, so its averaged opening can be recovered later.

`queue_pbs_matrix_blocks.py` waits for the original learner's clean saved
cycle boundary, executes these finite stages, then resumes that learner with
its original replay, Adam state and command. Dashboard port **18813** retains
the historical own-D1 tables and adds a separate fixed-H152 panel. New-study
artifacts live under `matrix_blocks_20261123` in the existing learning lab.

### 20:45 UTC — full opening fits; finite queue starts

The full opening has **919,311 public nodes and 1,024,235 public edges**,
plus explicit virtual frontier CALL/M choices. With 246 hands per player:

| Leaf chunk | Steady seconds / update | Peak allocated GiB | 4,096-update solve estimate |
|---:|---:|---:|---:|
| 4,096 | 0.346 | 12.90 | 23.6 minutes |
| 16,384 | 0.348 | 12.83 | 23.8 minutes |

Each measurement used 16 warm/initial updates plus 16 steady updates, with
highest-precision FP32 matmul and deterministic reductions. The estimates
exclude sampled-block scoring and checkpoint writes. The selected chunk is
4,096; there is no meaningful speed difference between these two settings.

The original learner saved human cycle30 at 20:39:26. Its pending evaluation
holds only about 2.2GiB, so it is now **preserved in memory** during the finite
experiment rather than waiting for that evaluation to finish. Both opening
probes succeeded beside that allocation. No evaluation progress is lost:
the finite coordinator will send SIGCONT to the same learner afterward and
remove only this study's stop marker. The earlier clean-boundary plan above
was changed after measuring the available memory.

The first production comparison remains fixed H152, not own-D1. No strength
conclusion is available yet. The saved final opening checkpoint includes
linear realization sums for later analysis without rebuilding the average.

### 20:47 UTC — integration passed; production comparison running

The 64-update smoke finished all eight trajectories without an error and
automatically advanced to production at 20:46:28. Its tiny panel is excluded
from strength charts. Production worker289624 was verified at 64/4,096
opening updates, 22.36 seconds elapsed, 13.80GiB peak with scoring adapters.
Supervisor289555 owns this finite run. Learner277538 remains preserved at
18/128 P1 evaluation trajectories; its new cycle30 checkpoint is on disk.

The dashboard browser check passed, including mobile layout and retention of
the historical own-D1 comparisons. The new panel compares P1 and P2 wins
against H152 with A011's independent historical confirmation intervals.

## Completed results — reviewed 23:07 UTC

The production comparison finished at **21:20:58 UTC**, with 256 trajectories
per seat. The same original learner resumed automatically at 21:21 UTC.

| Policy against Hybrid152 | Trajectories / seat | P1 win %, 95% CI | P2 win %, 95% CI | Equal-seat mean win %, 95% CI |
|---|---:|---:|---:|---:|
| **A011-style CALL/M blocks** | 256 | **50.466 [49.626, 51.306]** | **50.401 [49.650, 51.152]** | **50.434 [49.870, 50.997]** |
| A011, historical independent confirmation | 384 | 51.936 [51.565, 52.307] | 49.467 [49.200, 49.734] | 50.701 [50.473, 50.930] |

The new policy is 1.470pp lower in P1 win rate and 0.934pp higher in P2 win
rate. Its equal-seat mean is 0.267pp lower; the approximate independent-panel
95% interval for that difference is [-0.875, +0.340]pp. These are not paired
games. Thus the seat tradeoff is visible, but there is no established overall
improvement over A011, and the new policy's own interval still includes a
50% equal-seat score against H152.

The useful positive result is that explicit CALL/M leaves produce competitive
fixed-opponent play in the uniform block architecture too, without a root
gadget, public-tree growth or neural leaf inference. This is not evidence
that exploitability improved: **this policy has not received an own-D1
evaluation**. M was frozen throughout; no new M-learning loop was tested here.

### Measured runtime

- Opening solve plus its sampled-block scoring/checkpoint work: **1,550.1s
  (25.83 minutes)**; 13.80GiB peak allocated GPU memory.
- Full production worker, including all 512 trajectories: **34.5 minutes**.
- Approximately nine further minutes covered later-block solves, remaining
  scoring and bookkeeping after the opening. The shared opening dominates.

Final results were retained locally in
`artifacts/matrix_blocks_review_20261123/final_result.json`; full indexed
matches, saved states and opening checkpoint remain on the VM. The dashboard
shows the completed panel separately from historical own-D1 results.

### Original learning run after resumption

Human cycle30 completed its own-D1 panel: gap **4.612pp [2.831, 6.392]**, versus
cycle28's 3.407pp [1.898, 4.916]. The intervals overlap substantially; this
does not show clear further progress. Its wall-clock evaluation time includes
the CALL/M experiment's pause. At the 23:07 check, human cycle32 was collecting
self-play, the GPU was active, and no new queue failure was reported.

## 24 November: own-D1 evaluation

The user requested the missing own-D1 measurement. This evaluates the frozen
projected cycle21 M with the same four-ply opening, later 2/3/4-ply schedule,
4,096/2,048/512 update budgets, and private linear iterate per whole block.
There is no new M fitting and no mid-block resolve.

### Attacker and scoring contract

- Integrate **all current-block iterates**, weighted linearly and by each
  hand's own realization reach. Do not substitute an arithmetic policy mean.
- Carry **eight stratified past-draw particles** to approximate the defender's
  hidden internal beliefs after block boundaries. The attacker observes public
  history only; its particles and seeds are independent of scoring draws.
- At each attacker decision, evaluate CALL and every legal raise, using the
  defender's next-response probabilities and then a CALL horizon, as in the
  existing receding D1 evaluator. The attacker plays a pure best action per hand.
- Score **128 public trajectories per seat**, integrating compatible private
  hands with exact deal weights. Primary estimator: the existing one-reply
  control variate with coefficient 1. Also retain raw and 256-rollout hybrid
  control estimates. CIs describe scoring noise, not particle approximation.
- Reuse the saved opening's full realization sums. A new opening stream is
  needed to obtain independent attacker particles and scoring prefixes: the
  H152 trajectories cannot be recycled as games against a different opponent.
- Save the opening every 512 updates, particle bank, per-block scoring states,
  and SQLite attacker cache. Prefixes stop after three plies, before descendant
  attacker queries would compete with the full opening workspace.

### Correctness and efficiency checks

The local adapter checks and all five GPU tests passed: explicit realization
moment enumeration, hand-conditioned one-reply values, no dependence on the
attacker's current private-draw sample, resumed block scoring, matching belief
transitions, and CUDA batching on a small exact fixture.

A real 246-hand FP32 check then caught an important numerical issue: changing
batch shape changed some near-tied CFR decisions after 512 updates. The largest
observed realization-moment difference was 0.03236. This is not hidden-state
leakage, but it prevents treating arbitrary batch sizes as bitwise identical
implementations of the searched policy.

The evaluation therefore standardizes later searches to **physical batch 8**,
padding unused rows and using the same shape for attacker queries and scoring.
At 512 updates on real saved PBSs, moments, sampled policies and carried belief
sums then matched **bit-for-bit**, including different occupied batch positions.
The opening keeps its original batch1 shape. The older H152 panel used variable
later batch sizes; its mathematical recipe is unchanged, but this numerical
batching detail is now fixed explicitly in the own-D1 manifest.

Before that correction, 64-update timings including setup/export were:

| Latest claim index | Batch1 seconds / PBS | Batch8 seconds / PBS | Batch32 seconds / PBS |
|---:|---:|---:|---:|
| 8 | 0.957 | 0.0687 | 0.0444 |
| 35 | 0.314 | 0.0445 | 0.0179 |
| 55 | 0.348 | 0.0461 | 0.0165 |

These short timings include graph/setup costs and are not full-budget ETA
measurements. Query blocks retain all their rows, so subsequent requests reuse
the same solve. Topologies and up to three GPU workspaces are cached; the CPU
policy-row cache is bounded. No opponent ranges are pooled across PBSs.

Artifacts: `artifacts/pbs_sog_learning_lab_20261121/matrix_block_d1_20261124`.
Dashboard **18813** gets a separate own-D1 panel alongside the H152 comparison.
The finite supervisor preserves learner277538 in memory and resumes that same
process on completion or failure. The failed numerical preflight resumed it
successfully; no learning progress or experiment artifacts were discarded.

### 01:51 UTC: own-D1 production started

The full-game integration smoke completed all four games. Six CUDA adapter
checks passed, and the real 512-update fixed-batch comparison had zero error
in all three exported arrays. A smoke logging-context collision was fixed
and given a regression test before production. The dashboard browser check
also passed, retaining historical panels and adding clearly labelled own-D1
axes and numerical P1/P2/combined results.

Coordinator293247 launched production worker293551 at **01:50:30 UTC**.
The opening was verified running at 01:50:55 with 1,024,235 edges and
13.804GiB peak allocated memory. Its 4,096-update stream should take roughly
25–30 minutes, followed by the independent scoring panel. Full scoring time
depends on how many new block-boundary attacker queries are encountered;
the short batch timings alone are not a reliable end-to-end estimate.

The first memory preflight found insufficient room alongside the learner's
temporary label workspace. The supervisor now waits for at least16GiB free
before pausing it, then rechecks headroom. At launch the preserved learner
used9.8GB, and the evaluator reserved17.8GB. Learner277538 retains all its
current cycle33 work in memory and resumes after the finite evaluation.

Disk free was32GiB before writing the production bank/checkpoint; about21GiB
is budgeted for those plus scoring/cache files. Existing artifacts were not
deleted. Production results are appended below every eight paired trajectories;
the two-game-per-seat smoke is excluded from strength claims and dashboard scores.

### 24 November 02:36 UTC — saved outcomes versus reported sample count

The opening pass saved all 128 trajectory prefixes per seat. Many had already
terminated, but only the consecutive trajectory-index prefix was entering the
score table. The dashboard previously displayed just that statistical sample
count, obscuring actual completed work. It now shows both counts and remaining
play separately. At verification: P1 54/128 outcomes saved, P2 104/128 saved,
with 15/seat included in the ordered estimates. Reporting only the fast-finished
subset as a win-rate estimate would select on game length. The evaluator and
its scoring order have not changed; no GPU work was paused. Four monitor checks
and desktop/mobile browser checks passed.

### Search directions discussed after the progress check

Code review confirms that the 256k SoG opening uses two growth passes, each
after 16 selection updates, joint reach plus a 1% exploration floor, and full
two-ply expansion units. Its deviation share is zero. Final solving then runs
on the fixed topology. This differs materially from the more frequent,
policy/value-guided growth in [Student of Games](https://arxiv.org/html/2112.03178v2).

High-priority follow-ups after the already-discussed frozen-M depth/handoff
comparisons: smaller one-decision expansion units retaining all legal actions;
growth alternating current-policy reach with unilateral-deviation coverage;
and more interleaved solve/grow stages. Expanding only selected child subtrees
requires correct leaf actor handling and retains CALL/M for every unexpanded
child. Deviation estimates from the current surrogate are selection heuristics,
not exact full-game exploiters. These changes are proposals, not launched runs.
