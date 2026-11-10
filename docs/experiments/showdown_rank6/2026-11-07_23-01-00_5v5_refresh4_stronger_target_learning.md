# 5v5: refresh4 learning with stronger search targets

Started **7 November 2026, 23:01 UTC** on research VM58333403.
[Dashboard18810](http://localhost:18810).

## Question

Can cheaper neural refresh let us improve the **training targets**, then learn
a better value network and improve playing strength at a fixed deployment
search budget? This is a roughly three-hour learning branch. The frozen
74k hybrid is used only for evaluation; no targets or opponent training data
are collected against it.

The [frozen round49 refresh comparison](2026-11-07_18-46-00_5v5_round49_neural_leaf_refresh.md)
found refresh4 approximately1.42x faster than refresh1 in production matches.
At4096 updates its balanced win estimate was **48.694% [48.131,49.258]**.
That comparison did not establish a general strength improvement. Here we
spend the saved compute on stronger self-play searches and further learning.

## Starting state

- Exact network weights from `pbs55_weighted_overnight_20261107/round0049.pt`.
- Replay from `targets0042.pt` through `targets0049.pt` in that run.
- Persistent Adam moments warm-started from its rolling **round50** checkpoint.
  The old round49 export contains only network weights; an exact round49
  optimizer state was not retained. **This is a documented branch, not an
  exact round49 resume.**
- The old research run remains paused at50. New round50 and later files live
  in a separate folder. The original hybrid5v5 training continues separately.

New output: `artifacts/pbs55_refresh4_learning_20261107`.
Starting model SHA256:
`e6aae3816cda4a021e48e729055b3b49792f5a94847de743151a5512c4e32200`.

## Recipe

| Component | Configuration |
|---|---|
| Ordinary local search | Depth2, alternating CFR+,2048 updates |
| Strong local search |6144 updates at opening and a rotating quarter of public claim/actor buckets |
| Neural refresh | Every4 updates, separately cached for each alternating half-step |
| Fresh work every half-step | Reach weights, compatible opponent mass, exact calls, bounded zero-sum correction |
| Target average | Linear iterate weights; final value backup uses fresh neural predictions |
| Deployment | Original private linear iterate sampling within each block |
| Collection |512 initial episodes; adapt in multiples of32 toward6min collection, bounded128–1536 |
| GPU batches | Adaptive occupancy, caps16/32/64 for early/middle/late states |
| Exploration | Existing0.25 exploratory component in self-play collection |
| Deeper teacher | Existing bounded depth3/4 and late exact teachers; max32 roots,1024 updates; up to150s or25% of collection time |
| Teacher refresh exception | Deeper teachers still refresh every update; only the specialised depth2 engine uses refresh4 |
| Value fitting | Compact616-input bounded network, persistent Adam, Huber, LR3e-5, batch1024 |
| Fitting weights |90% own-hand posterior,10% counterfactual coverage; existing fresh/replay and opening weighting |
| Replay | Latest8 rounds |
| Fit budget | Up to3000 updates; existing validation early stopping; restore selected model **and** optimizer together |
| Rejected-fit fallback | After two rejected rounds:4000 fitting updates with halved LR |

The stronger search budgets are training targets, not an increase to the
evaluation budget. No hybrid policy initialization is used.

## Evaluation and runtime

All comparisons use **4096 search updates / refresh4**, batch8, and the same
frozen hybrid74k in both seats.

| Check | Timing | Public trajectories per seat |
|---|---|---:|
| Starting round49 | Reuse completed reference |512|
| Quick1 | After45min accumulated training |128|
| Quick2 | After90min accumulated training |128|
| Final | After approximately145min training |512|

The private hands are integrated within each sampled public trajectory. CIs
measure trajectory-sampling uncertainty, not uncertainty about exploitability.
The dashboard shows both absolute seat/balanced scores and **paired changes
from the starting policy**, using only matching completed pools. Partial final
results appear after each128-per-seat pool.

Existing four reference seeds and independently fitted control coefficients
are reused. Pool increments differ from seat offsets, so their streams do not
collide. Checks share streams across policies; quick checks overlap the final
evaluation and must not be treated as independent confirmation or used to
select a winner without acknowledging that selection.

Expected total evaluation is roughly33min from the existing production
timings. The runner aims for145min training, stops starting rounds after about
156min elapsed, then performs its final check. It finishes the current round,
so total runtime is approximately3h, not a hard deadline. At completion it
saves and stops this job, leaving the VM running.

## Correctness and operational checks

-42 CPU checks passed across the relevant solver, value fitting, sampling,
  and scheduling suites after correcting a missing dashboard count field.
- On CUDA with all246 hands and both actor orientations: refresh1 target
  values/traces match the original specialised engine bitwise; refresh4 graph
  execution matches eager target values/traces bitwise.
- Linear target weighting and the fresh final backup were checked separately.
- End-to-end collection/fitting smoke passed. Its temporary model and Adam
  changes were restored before production collection.
- Dashboard render checks passed, including live partial scores, CIs and
  paired improvements. Local18810 endpoint verified.
- First production opening completed6144 updates in4.29s; collection then
  advanced through public states with GPU100%. This is an opening timing,
  **not** an estimate of a whole learning round.
- Approximately94GiB free at launch. Every completed round now saves its own
  model, Adam state and replay, plus the rolling restart checkpoint. This
  avoids the missing historical optimizer state encountered above.
- Owner lock, per-pool evaluation saves, atomic checkpoints and a three-attempt
  restart wrapper protect unattended execution. An output-folder `PAUSE` marker
  is checked at round boundaries.

## Results

Production learning began23:01:04UTC and finished8November02:05:32UTC.
The final saved policy is round68. Nineteen rounds produced11,648 new PBS
targets in150.76 training minutes, including199 deeper teacher labels.
Eighteen fits selected an updated model. All policies, optimizer states and
replay are retained; this finite job finished normally.

| Policy | Trajectories/seat | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] |
|---|---:|---:|---:|---:|
| Starting round49 |512|50.744% [49.871,51.617]|46.645% [45.933,47.356]|48.694% [48.131,49.258]|
| Round55 |128|49.553% [47.539,51.567]|46.011% [44.632,47.390]|47.782% [46.562,49.003]|
| Round61 |128|49.646% [47.741,51.551]|46.159% [44.689,47.630]|47.903% [46.700,49.106]|
| Final round68 |512|50.029% [49.066,50.992]|43.474% [42.499,44.449]|46.751% [46.066,47.437]|

Final paired change against round49: **-1.943pp [-2.772,-1.114]** balanced;
P1 -0.715pp [-1.937,+0.507], P2 **-3.171pp [-4.291,-2.050]**.
This is regression against the fixed hybrid, not a measured exploitability change.

Collection took6,934s, deeper teachers1,866s, fitting245s. The eight-round
replay shrank from9,260 to4,763 total rows as stronger searches reduced data
collection. Newest-round data received half the fitting sampling mass.
Validation selected the best fitting checkpoint on changing approximate
targets; accepted fits are not independent evidence of policy improvement.
Bootstrap drift, replay coverage/forgetting, and search exploiting leaf errors
are hypotheses. This comparison does not isolate any one cause or prove that
network capacity is insufficient.

The next authorized experiment starts from a fresh model and empty replay,
collects broader data, and learns from internal search queries:
[fresh data and query learning](2026-11-08_02-55-00_5v5_fresh_data_and_query_learning.md).

Review: improvement in fixed-budget matches, paired CIs, whether fitting is
accepted, and collection/teacher/fitting time per round. Bootstrap validation
RMSE compares changing targets; it is not a fixed-ground-truth learning curve.

## Code and artifacts

- Runner: `scripts/run_pbs55_refresh_learning.py`.
- Scheduling and paired summaries: `scripts/pbs55_refresh_learning_support.py`.
- Solver: `scripts/pbs_leaf_refresh.py` and `scripts/pbs_two_action.py`.
- Dashboard: `scripts/monitor_pbs55_weighted.py`.
- VM tmux: `pbs55_refresh4_learning`; monitor: `pbs55_monitor`.
- Output: `artifacts/pbs55_refresh4_learning_20261107` contains config,
  initialization provenance, GPU gates, events, targets, resumable round
  snapshots, raw evaluation pools and summary JSON.
