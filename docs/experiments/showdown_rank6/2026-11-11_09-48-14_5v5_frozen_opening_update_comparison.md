# 5v5: frozen-network opening update comparison

## Question

The cold deeper-search runs use512 CFR+ updates in the four-ply opening,
whereas the successful earlier B30 deployment used4096 updates in its two-ply
local games. Their comparison changes both depth and solving effort. Test
whether increasing opening effort improves the current policy without changing
its network or later search recipe.

## Fixed comparison

- GPU A only; GPU B continues its selective-depth training unchanged.
- Request a safe pause after A's current round, then freeze that round's compact
  network export. Preserve its SHA256, configuration and source hashes.
- Opening budgets:512,2048,4096; complete four-ply tree in all cases.
- Later search unchanged: A's adaptive depth2/3/4,1024 shallow updates,
  512 deeper updates, residual refresh4 with fresh exact CALL/mass/projection.
- Same frozen hybrid74k opponent,256 public trajectories per seat per budget.
  Private hands are integrated. Retain raw observations and controls.
- Reuse independent-pilot control coefficients and1024 cheap hybrid rollout
  controls. Do not recalibrate on these test trajectories.
- Report absolute win rates and paired differences with95% trajectory-level
  CIs. These are fixed-opponent matches, not exploitability.

## Sharing computation correctly

The network stays frozen, but neural values still refresh at the current
beliefs during search. The root CFR trajectory does not depend on the final
stopping update when query capture/training is disabled. Therefore run the
opening once through4096 updates and consume each comparison's samples as the
appropriate iterates appear.

For each budget T, draw t with probability2t/[T(T+1)], using a common uniform
quantile across budgets. Play the selected **current** iterate and retain its
matching average-belief handoff. Do not give the512 comparison an iterate or
belief from beyond512. Do not substitute the4096 final average for any draw.
Action uniforms are paired by trajectory, seat and public ply. Auxiliary
rollout-control randomness is separate from actual play.

Only sampled paths and their boundary states are retained. The entire sequence
of huge opening strategies is not stored. At128 trajectories per seat, the
three budgets would total768 trajectories; this test uses1536 at256 per seat,
adding about0.6GiB of joint-state storage relative to the usual256-total pool.

Based on the measured~265seconds per512 opening updates, the shared4096 opening
is about35minutes, versus~58minutes for separate512+2048+4096 solves. Allow
roughly40-45minutes for the full comparison, after the current training round
finishes. This is an estimate, not a completed timing.

## Validation

Two focused CPU checks pass:

1.Shared-budget evaluation reproduces independently stopped evaluations on a
  small game with blockers, nonzero belief-dependent neural residuals, current
  iterate sampling, average-belief handoff and later resolves.
2.Requested opening budgets cannot silently be capped by the search object.

The six existing broad-solver tests passed alongside the initial test pass;
an initial new-test fixture failed because it supplied the wrong small-model
interface to the specialized later solver. The fixture now uses the compatible
general engine; the corrected two focused checks pass. No production policy
bug was inferred from that fixture mismatch.

Before the real test, the queued driver runs a full5v5 GPU parity gate using
the frozen production network: shared8/16-update openings versus independent
evaluations. Production starts only if maximum score differences are below
2e-5. The gate result is saved as `gpu_gate.json`.

The updated dashboard passed the real-browser checks: no JavaScript errors,
and plot zoom changes the axis range. Production results are initially pending.

## Execution and recovery

- Output:`artifacts/pbs_opening_budget_20261111` on GPU A55757575.
- tmux:`pbs_opening_budget`.
- Driver:`scripts/run_pbs_opening_budget_eval.py`.
- [Existing dashboard, diagnostic panel](http://localhost:18805).
- A's pause marker is set; the driver waits on the shared GPU lock while the
  current learner finishes its round, saves and exits normally.
- `manifest.json` identifies the frozen round; `shared_pool.json` stores all
  trajectory observations; `results.json` includes absolute/paired intervals.
- After success or a caught diagnostic error, the driver removes its temporary
  pause marker and starts the unchanged resumable learner. `resume.json`
  records that launch. A process kill/power loss would require manual recovery.
- Old production code was archived before syncing this small code bundle.
  No experiment artifacts are deleted and no new machine is rented.

At09:48UTC the diagnostic process is durably queued, waiting for A's current
round checkpoint. This is not yet a completed diagnostic or a new training
recipe. Scores will populate the existing dashboard when the shared evaluation
finishes.

### Launch confirmed

A completed and saved round20, then released the GPU lock normally. The full
5v5 GPU check passed with **zero score difference** for both8- and16-update
shared versus separate opening evaluations. The production comparison started
on that frozen round20 network. At the launch check it had reached128/4096
opening updates in63.6seconds, with81%GPU utilization and28,258MiB resident.
The shared opening is progressing at the expected rate. Scores remain pending;
GPU B continues training, and automatic A training resume remains queued in
the diagnostic driver's cleanup path.

## Queued extension: 4,096 updates throughout

The user authorized a further evaluation after confirming that the earlier
B30/A5/A9 deployments used4096 updates at **later** two-ply solves as well.
The original opening-only comparison therefore does not restore their full
search effort.

Queue order is now:

1.Finish the active shared512/2048/4096-opening comparison.
2.Evaluate **the same frozen A round20 network** with4096 updates at the
  opening and every subsequent local solve, including deeper blocks.
3.Resume A's original indefinite training recipe. GPU B remains untouched.

The follow-up retains the same depth schedule, refresh4, hybrid74k opponent,
pilot coefficients,256 trajectories per seat and paired actual-play uniforms.
It reports paired differences against each preceding opening-only variant;
the4096-opening-only comparison isolates the effect of increasing later search.
Network weights remain fixed. Changing test-time effort does not by itself test
stronger training targets.

The active evaluator does not persist opening boundary states, so the follow-up
recomputes its4096 opening. Budget roughly another45-60minutes, depending on
how many later searches the changed policy reaches; no new timing has yet been
measured. A partial fixed128-trajectory-per-seat score is published before the
full256 endpoint. Final inference uses the prespecified256 endpoint.

Output:`artifacts/pbs_all_nodes_budget_20261111`.
Driver:`scripts/run_pbs_all_nodes_budget_eval.py`.
Queue token:`pbs_depth_A_20261111/queued_all_nodes_evaluation.json`.
The opening job's existing automatic-resume launcher consumes this token and
runs the finite follow-up before starting the learner. Thus the opening job
itself was not restarted or interrupted. Its `resume.json` now records the
continuation launcher, not immediate training commencement. The follow-up
records its exit in `queue_exit.json`; training resumes after success or a
reported diagnostic failure.

Three focused tests pass: the budget check detects a silent deep-solve cap,
and queue-order tests verify evaluation-before-training on both success and
failure. The source upload hash was verified, previous launcher/monitor code
was archived, and the pending token was read back on the VM. The existing18805
dashboard includes the follow-up's queue/progress, absolute scores and paired
differences. No artifacts were deleted and no production learning settings changed.

## Completed results — reviewed 2026-11-12

Both diagnostics completed successfully on the frozen **A round 20** network.
Each row uses 256 public trajectories per seat, integrating private hands,
with the independent-pilot rollout controls described above. All scores are
win percentages against hybrid74k; these are not exploitability measurements.
Balanced means the arithmetic mean of the two seat win rates. Intervals are
95% confidence intervals for trajectory sampling.

| Opening updates | Later solves | P1 wins | P2 wins | Balanced wins [95% CI] |
|---:|---|---:|---:|---:|
| 512 | Original schedule | 50.666% | 47.429% | 49.047% [48.706, 49.388] |
| 2,048 | Original schedule | 52.157% | 49.146% | **50.651% [50.305, 50.997]** |
| 4,096 | Original schedule | 52.053% | 49.069% | 50.561% [50.238, 50.884] |
| 4,096 | 4,096 at every solve | 51.218% | 49.358% | 50.288% [49.903, 50.674] |

The original later schedule is 1,024 updates for shallow solves and 512 for
deeper solves. Depth, network weights, refresh interval and opponent are held
fixed throughout this comparison.

### Paired comparisons

| Change | Balanced difference, percentage points [95% CI] |
|---|---:|
| Opening 512 → 2,048 | **+1.604 [1.130, 2.078]** |
| Opening 512 → 4,096 | +1.514 [1.080, 1.948] |
| Opening 2,048 → 4,096 | −0.090 [−0.549, +0.369] |
| 4,096 opening only → 4,096 throughout | −0.273 [−0.657, +0.112] |

The last comparison isolates increasing later search effort. Its P1 change
is **−0.835 pp [−1.458, −0.212]**; P2 changes by +0.289 pp
[−0.161, +0.739]. Thus there is a measured P1 regression and no demonstrated
balanced benefit from the extra later updates. The experiment does not identify
whether imperfect leaf values, the local objective, or another mechanism causes
this response to additional search.

The evidence supports a substantial opening-budget bottleneck at 512 updates.
It does not establish a further improvement at 4,096 over 2,048. A sensible next
candidate is 2,048 opening updates with the original later budgets, but this
diagnostic has **not changed the training recipe**, nor tested stronger training
targets. The earlier B30 result used a different network and search structure;
similar absolute scores here are not an isolated comparison against B30.

### Runtime and recovery

- Shared three-opening-budget comparison: **39.56 minutes**, including
  **34.26 minutes** for the shared opening solve.
- 4,096-throughout evaluation: **49.33 minutes**, including **32.83 minutes**
  for its opening and **16.51 minutes** for subsequent work.
- Full-game shared-versus-independent GPU parity check: zero score difference.
- Both result files and the frozen network are retained in the artifact
  directories above. The frozen model SHA256 is
  `e6664b8c680708bbef433791fa3f59f0e2e1c91888016d957dd9a6d6e43283b7`.
- A resumed its original training automatically after the follow-up. B trained
  throughout. Neither machine is waiting on these diagnostics.

### Concurrent learning status at this review

A has completed round 52 with 522,104 cumulative labelled positions and 18.62
measured training hours; B has completed round 48 with 328,035 labels and 19.21
training hours. Both are working on their next round. Their routine evaluations
still use the original 512-update opening, so they must not be conflated with
the stronger frozen-round-20 diagnostic above.

| Latest routine evaluation | P1 wins | P2 wins | Balanced wins [95% CI] |
|---|---:|---:|---:|
| A round 52 | 50.614% | 47.138% | 48.876% [48.404, 49.348] |
| B round 46 | 50.672% | 47.639% | 49.156% [48.716, 49.596] |

The latest replay-validation RMSE is 0.1040 for A and 0.1076 for B. These are
errors against generated search targets on each run's changing data, not
ground-truth equilibrium values or a fixed comparison dataset. Training is
continuing, but routine playing strength has not shown a clear improvement.
