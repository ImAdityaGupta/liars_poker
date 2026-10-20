# 69 claims: own expansion at a maintained edge budget

**Paused on 14 October at the user's request.** All four arms completed their
60-minute O4 snapshots and evaluations. E42 had started the next block and
was checkpointed at 73.42 minutes / iteration 1,352; the others remain at
their completed 60-minute blocks. The run-root `PAUSE` marker prevents the
rotation from continuing. Rolling checkpoints and all saved policies are
retained. The original 120-minute plan below was not completed.

Updated results and all log-log allocation/work figures are in
[the natural-units explainer](../../explainers/training_work_units_roots_edges_updates_and_fitting.md).

## Question

At roughly the same number of sampled own-claim edges per CFR+ iteration,
does broader expansion with fewer independent roots produce better policies?
Use the 69-claim game directly. The historical LR-screen recipe was actually
full/2/2/...; its curves are context, not a matched control for these fresh runs.

## Arms

All four start from the same initialization seed, without a trained prefix.
CALL is always exact and additional to the claim budgets. Every first own
decision is fully expanded. At later decisions include the highest-regret
claim and sample the remaining budget uniformly without replacement, with
the existing inclusion correction. The final budget repeats.

| Arm | Successive own-claim budgets | Initial nominal K | Traversal microbatch |
| --- | --- | ---: | ---: |
| E42 | full / 4 / 2 / 2... | 8192 | 1024 |
| E82 | full / 8 / 2 / 2... | 4800 | 1024 |
| E43 | full / 4 / 3 / 3... | 5888 | 1024 |
| E20 | full / 20 / 10 / 2 / 2... | 1216 | 128 |

These initial allocations target about 10M edges using the
[fresh-network profile](2026-10-14_00-15-01_69_claim_expansion_profile.md).
Nominal K maps to rounded 0.6K/2.4K actual roots by seat; it is not K roots
per player. Use expandable CUDA allocation throughout. E20's smaller
microbatch is necessary for the measured fresh-workload memory footprint;
it changes implementation cost, not the intended sampling distribution.

## Edge controller

Target **6,000,000 sampled own-claim edges per complete two-player iteration**.
The first rotation used a 10M target. This was lowered to 6M on 14 October
after observing substantially smaller learned trees; earlier observations are
not retrospectively matched to 6M. The initial allocations above remain the
original 10M-profile estimates, not new 6M allocations.

The run-root `edge_target.json` sets the live target for all four arms. Each
arm records the change at its next training iteration, retaining its roots,
controller observations, networks and replay. Original manifests retain the
initial target for checkpoint compatibility. Training logs and checkpoints
record the target used, and the dashboard reports each arm's effective target.
Do not count CALL, unexpanded alternatives, or opponent replies in this target.
Record opponent work and actual GPU time separately: equal own edges do not
guarantee equal total computation.

After the first ten iterations, and every fifty thereafter, divide the target
by the block's mean observed edge count. Multiply nominal K by that factor,
clipped to [0.8, 1.2], and round to a multiple of 64. Each arm maintains its
own controller. Partial blocks survive checkpoint/resume; rotation does not
reset the observations or create a new warm-up period.

Limit nominal K to 32768. Predict regret rows per player from a conservative
recent rows/root estimate and cap actual roots before traversing. E42/E82/E43
use at most 80% of the 8M-row capacity in this projection. E20 uses 50%
because its successful profile was close to the GPU memory limit. The actual
regret buffers refuse overwrite. These estimates are safety checks, not
worst-case proofs; if a limit prevents reaching 6M edges, display the achieved
budget and limiting reason. Never discard regret rows or describe a constrained
window as matched. Save sampled edge totals separately for each player.

## Common learning recipe

- Cumulative conditional aggregate-then-clip neural CFR+, plain MSE; no `/t`.
- Regret networks 2048x2048, strategy networks 1024x1024.
- Fixed regret LR `1e-4`; 24 regret and six online strategy steps per iteration.
- Regret batch 4096, 8M regret and strategy capacities per player, CPU strategy
  replay with skip-ahead insertion.
- Recursive Q256 and one sampled opponent reply, using the existing readiness
  gate and 200-step Q fits after the initial 30 seconds and every five measured
  minutes thereafter.
- Warm O4 refits every 15 measured minutes, 5000 steps per player at batch 16384.

The controller changes roots, hence data quantity, Q's labels and iterations
completed. This is a comparison of training recipes, not a pure clipping or
variance experiment. Same seed does not imply identical trajectories after
expansion choices diverge.

## Rotation and evaluation

Train E42, E82, E43, E20 for 15 measured minutes each, then repeat through
30, 45, 60, 75, 90, 105 and **120 minutes per arm**: 32 blocks and eight
measured GPU-training hours total. O4 refits, Q fitting, serialization, loading
and switching add wall time. Report these separately where recorded.

At every switch retain a single atomic rolling checkpoint with neural weights,
optimizers, replay, Q, controller observations and RNG state. Reconstructing
temporary inference networks does not advance the experiment's Torch RNG.
Checkpoint before the O4 stage as well, so an interrupted refit resumes the
same policy point instead of repeating a whole training block. The scheduler
does not skip a block merely because a pre-fit summary has reached its minute
target: it also requires a completed/paused status and a ready O4 policy.
Save current, online and O4 policies at every scheduled snapshot. The large
frozen O4 input is deleted after its fit. Release unused CUDA cache before
the O4 subprocess to avoid starving it of memory retained by the trainer.

Publish only completed O4 policy snapshots and small progress JSON to the
existing evaluator. Its CPU J/S panel queue and GPU depth-one CALL queue
discover them automatically. The dashboard at **18782** separates edge arms,
historical LR arms and the combined view. It shows:
- win probabilities with intervals versus minutes, iterations and cumulative edges;
- depth-one discovered exploitability and its relationship to panel win rate;
- nominal K, actual roots, achieved edges/iteration, controller mean and safety limits;
- current rotation arm, block target, training status and O4 time.

Lower discovered exploitability and higher panel win probability are desirable,
but neither a narrow opponent panel nor a limited responder establishes true
exploitability. Do not reject an arm from its first snapshot. Examine the
30-minute results for major failures and compare the full 120-minute trajectories.

## Expected interpretations

- Wider arms winning at comparable accumulated edges supports spending work
  on more actions within fewer deals.
- Narrower arms winning supports more independent roots and less within-tree
  branching at this budget.
- A win per iteration but not per GPU time indicates that edge counts miss
  consequential implementation costs. Do not call that a compute-efficiency win.
- If achieved budgets differ substantially because of safety limits, compare
  actual cumulative edges rather than nominally matched iterations.

## Operations and storage

Trainer root: `artifacts/cfr69_edge_allocation_20261014` on instance 55757575.
Runner extends `scripts/run_cfr_plus_69_sparse_adaptive.py`; controller logic
is in `scripts/cfr_plus_69_edge_budget.py`. The rotation queue is
`scripts/queue_cfr_plus_69_edge_allocation.py`. Launcher:
`scripts/start_cfr_plus_69_edge_allocation.sh RUN_ROOT EVAL_HOST EVAL_PORT SSH_KEY EVAL_ROOT`.

Pause the entire rotation with `touch RUN_ROOT/PAUSE`. The scheduler asks the
active trainer to finish gracefully and checkpoint; remove the marker and
rerun the launcher to resume unfinished blocks. Individual policies remain
on disk; do not delete a checkpoint required by the rotation.

Before launch, the trainer had about 79 GB free. Four full rolling checkpoints
use about 42 GB; one atomic rewrite or frozen O4 input adds about 11 GB.
Those stages are sequential, not four concurrent writes. Allow additional
space for retained policy snapshots and logs; the existing LR checkpoints
are preserved. No new rental is required.

## Validation and results

Controller tests cover bounded adjustments, partial-window resume, record
guards and the eight-round/four-arm plan. Existing root and LR tests remain
applicable. Eighteen local tests passed, including dashboard JavaScript syntax.
The real GPU E20 smoke completed online fitting, Q fitting, O4 serialization,
checkpoint save and resume. A separate two-iteration continuous-versus-resumed
GPU check produced exactly equal regret and strategy weights (maximum
difference 0), equal CPU/CUDA Torch RNG states, and equal edge-controller
state. Per-player edge totals agreed with the existing combined counter.

Launched on 14 October at 00:19 UTC. The initial E42 block is advancing;
at iteration five it had 64.6 measured training seconds and 42.99M cumulative
own-claim edges. The local dashboard returned HTTP 200 with the active arm,
120-minute target, root counts and controller observations. Both existing
evaluation queues remain active. Results will be filled in after the new
snapshots have been evaluated.

An operational pause/resume preserved E42's first 105 iterations and its
partially accumulated controller window. The full rolling checkpoint was
about 10 GB, consistent with the disk estimate, and training resumed from it.
Early E42 tree sizes are shrinking faster than the bounded controller can
correct: at that read its latest iteration had 5.11M edges and nominal K had
risen to 11584. Thus the target is not yet achieved consistently. The
dashboard reports achieved percentages explicitly; do not treat early
iterations as exactly edge-matched. This is controller lag, not a capacity
limit in that read. The agreed 10/50-iteration update windows and 20% step
bound remain unchanged.
