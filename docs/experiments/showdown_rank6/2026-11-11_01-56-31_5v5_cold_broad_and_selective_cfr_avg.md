# 5v5: cold broad and selective CFR-AVG

## Question

Can deeper local search produce a better learned value function and policy than
the two-ply runs? Compare broad coverage (A) with selective extensions (B),
starting both from new weights, empty replay and new Adam state. This is a
practical search comparison; different trees have different collection costs.

Both retain the previous A representation: 2,664 inputs, fixed P1/P2 outputs,
exact immediate-CALL values plus a learned signed residual, bounded zero-sum
projection, no square roots. Hybrid74k supplies no training rewards or value
labels. On B it supplies a proposal for allocating depth.

## Search and play

| Setting | A: broad | B: selective |
|---|---|---|
| Opening | Shared complete four-ply solve | Same, independently solved on B |
| Later, >20 raises | Two plies | Complete two plies plus selected two-ply extensions |
| Later, 9–20 raises | Three plies | Same selective rule |
| Later, <=8 raises | Up to four plies | Complete four plies, terminal-truncated |
| Opening/deep updates | 512 | 512 |
| A shallow updates | 1,024 | — |
| Residual refresh | Every four updates | Every four updates |

All legal actions remain. A selected B frontier is expanded with **all** its
legal two-ply continuations. Other frontiers retain neural values. CALL is exact;
a maximum claim gets its forced CALL even at the nominal search boundary.

```mermaid
flowchart LR
    R[Current PBS and history] --> T[All actions for two plies]
    T --> F[Frontier positions]
    F --> S[Selected: all actions for two more plies]
    F --> V[Other frontier: neural values]
    S --> V
```

B queries hybrid in batches across all hands at the root and after each possible
first raise. Selection combines estimated two-action reach (75%) and
within-hand reply mixing (25%). Mixing is only an uncertainty proxy. A
deterministic coverage allocation gets 20% of the extension-node budget.
The budget is max(256, number of two-raise histories) additional public nodes
per root. The selection is fixed before CFR and uses only public history and
the PBS. Each root is selected independently; other roots in its batch do not
change its tree.

Actual histories are retained as two integer fields, including claims above
bit 62. Latest claim alone cannot reproduce hybrid's history-dependent query.
The value network input is unchanged. A finite-depth proposal can make the
approximation history dependent even though the underlying continuation game
is determined by the PBS and latest claim.

Modified CFR-AVG uses separate alternating-half-step histories. Deeper policy
averages accumulate `iteration * own reach * action probability`. Play draws a
private current iterate with linear weights and hands off its matching
average-policy beliefs at a block boundary. B may hand off after two or four
plies. A's three-ply blocks also require correct actor changes.

## Data and fitting

- Start with 2,048 self-play episodes; adapt subsequent collection size toward
  15 minutes, within 2,048–8,192 episodes.
- Sample actual neural-query beliefs at up to 16 refresh iterations per solve.
  Use both uniform frontier coverage and joint-reach sampling.
- Independently solve sampled queries for up to 50% of self-play collection
  time. Predictions are not reused as their own labels.
- Refresh older labels with another 10% budget.
- Replay: at most 100,000 PBS positions, including 25,000 recent positions.
- Persistent Adam, learning rate 1e-4, batch 1,024, up to 16,000 fitting updates.
  Existing held-out early stopping and best-fit/Adam restoration remain.
- Belief-weighted Huber fitting retains the 10% counterfactual coverage floor.

The cold A timing pilot produced only 60 block-root labels from 512 episodes.
Its 247-second opening was shared, and total collection took 299 seconds. This
motivates larger episode batches and internal-query supervision; it does not
establish full-round throughput on trained policies.

## Evaluation and monitoring

Evaluate after the first fitted round, then after at least 60 further training
minutes and at least four times the previous evaluation duration. This targets
roughly <=20% steady-state evaluation time; the first evaluation can temporarily
exceed that share. Each publication uses 128 independent trajectories per seat,
integrating private hands along public trajectories. Search is 512 updates for
opening/deep blocks and 1,024 for A's shallow blocks, matching training budgets.

Use hybrid74k matches and the previously calibrated neural/CALL/1,024-hybrid-
rollout controls. Coefficients are frozen from B30's independent pilot. Report
both seats, balanced wins and 95% trajectory-level CIs. These are **not
exploitability estimates**. Both runs use the same evaluation seed schedule.

- [GPU A dashboard](http://localhost:18805): broad search.
- [GPU B dashboard](http://localhost:18810): selective extensions.

Dashboards show labelled axes, zoom/pan, uncertainty, fitting before/after,
collection/query/fitting time and fresh labels. They serve small JSON records;
Plotly is served locally. Old representation-screen and evaluation-research
panels are omitted. VM A's clock differs from the laptop by about 16 minutes.

## Validation and efficiency

Nine CPU tests cover terminal backups, the CFR-AVG difference identity,
reach-aware averaging, sampled current/average profile matching, odd-depth
handoff, opening streaming, independent forest solves, and equivalence of a
fully extended forest to the uniform four-ply tree.

A's actual 5v5 tests check sparse beliefs, both actors, nonzero residuals,
fresh targets and deterministic eager/CUDA-graph agreement. Its end-to-end
smoke completed collection, query labelling, fitting, matches and checkpoint
reload. At reduced smoke budgets it generated 1,491 labels; the 200-update fit
reduced held-out error from 0.517 to 0.329. This checks the learning path, not
competitive playing strength.

B packs different selected trees into one forest. GPU updates operate over the
whole forest, while root ranges, sampled iterates, histories and policy rows
remain independent. Guide queries happen once per local tree construction.

Measured B steady-state 32-update timings at last index 20:

| Roots per forest | Seconds | Roots/second | Peak allocated GiB |
|---:|---:|---:|---:|
| 1 | 0.560 | 1.78 | 1.20 |
| 8 | 0.778 | 10.29 | 2.06 |
| 32 | 1.445 | 22.15 | 3.67 |
| 64 | 2.542 | 25.18 | 5.61 |
| 128 | 4.575 | 27.98 | 9.76 |

These are short solver measurements, not full 512-update production rates.
The additional high sweep stopped after the 128-root result without a saved
traceback; no larger early-tree result is claimed. Production caps forest work
at about 300,000 estimated public nodes, rounds batch caps down to powers of
two, and caps small-tree batches at 512. This selects 128 at index 20 rather
than relying on the incomplete larger test.

## Storage, recovery and locations

| | GPU A | GPU B |
|---|---|---|
| Vast instance | 55757575 | 58333403 |
| Output | `artifacts/pbs_depth_A_20261111` | `artifacts/pbs_depth_B_20261111` |
| Dashboard | 18805 | 18810 |

`checkpoint.pt` contains model, persistent Adam, replay, pending collection,
completed evaluations and round state. Saving is atomic. Compact policy exports
use 64 rotating model slots; each contains its actual round and configuration.
This bounds new storage without deleting old experiment artifacts. There is a
3-GiB free-space guard. The durable supervisor retries failures at most four
times, and a `PAUSE` marker is authoritative. No wall-clock deadline is set.

Code: `run_pbs_depth_learning.py`, `pbs_broad_avg.py`, `pbs_selective_search.py`,
`pbs_broad_collection.py`, `pbs_broad_eval.py`, `monitor_pbs_depth_learning.py`.
Finite evidence: `pbs55_broad_validation_20261111`,
`pbs_depth_B_validation_20261111`, and the two `pbs_depth_*_smoke_20261111`
directories. Initial entry records A launched and B's final integration smoke
in progress; completion evidence is appended below.

## Launch confirmation

Both long learners are launched, with no deadline. Both previous learners stay
paused. Both end-to-end smokes and checkpoint reloads completed successfully.
B's smoke collected 588 labels (567 from internal queries), completed fitting
and whole-game evaluation. These reduced-budget smoke scores are not evidence
of playing strength and are excluded from the production dashboards.

A's first production learning round completed in **533.3 seconds**, adding
**2,813 labels** (2,625 query labels and 188 self-play labels), and moved
automatically into its first evaluation. This is a cold first round, not a
forecast of every later round.

The first A fit selected update3,600 (stopped after4,400 attempts): held-out
belief-weighted RMSE fell from0.4431 to0.2254 in30.7s. Training-set per-seat
RMSE was about0.06 afterward, so substantial generalization error remains.
This is evidence that fitting and model updates work; it is not yet evidence
of stronger play. Launch receipts confirmed A at99%GPU during evaluation and
B at81%GPU during its first512-update opening, with about9.0/77.0GiB free.

The final logged B sweep also reached 512 roots on smaller trees:

| Last index | Roots | Steady seconds /32 updates | Peak allocated GiB |
|---:|---:|---:|---:|
| 40 | 128 | 1.570 | 4.12 |
| 40 | 256 | 2.908 | 6.71 |
| 40 | 512 | 5.544 | 12.18 |
| 55 | 128 | 0.616 | 2.65 |
| 55 | 256 | 1.172 | 3.84 |
| 55 | 512 | 2.309 | 5.85 |

At index40 the selected work cap uses256: doubling again only adds about5%
throughput while nearly doubling memory and increasing tree construction time.
At index55 it permits512. Actual occupancy is used, with no large dummy batches.

Both dashboards use the focused new monitor and the existing interactive plot
controls. A real-browser check found no JavaScript errors and verified zoom
changes the visible axis range. Snapshots from the old runs remain intact.

## Overnight review: 11 November, approximately 09:30 UTC

Read-only review; both learners remain running with their existing recipes.
A completed round19 (6.91 measured training hours, 180,027 new labels); B
completed round16 (6.59 hours, 113,611 labels). Their next evaluations were in
progress when these summaries were captured. Both GPUs reported94% utilization;
free disk was8.51GiB on A and76.52GiB on B, above the3GiB run guard.

![Overnight match, learning and data curves](../../figures/pbs55_depth_progress_20261111.png)

### Playing strength

Latest **completed evaluations** in the captured summaries, against hybrid74k:

| Run / evaluated round | Training hours at evaluation | P1 wins, 95% CI | P2 wins, 95% CI | Balanced wins, 95% CI |
|---|---:|---:|---:|---:|
| A broad /16 |5.81|50.685% [49.845,51.525]|47.754% [46.898,48.609]|49.219% [48.620,49.819]|
| B selective /13 |5.41|51.121% [50.550,51.692]|47.997% [47.391,48.604]|49.559% [49.143,49.976]|
| Earlier B30 reference |Different training history|51.901% [51.586,52.216]|49.331% [49.018,49.644]|50.616% [50.394,50.838]|

The earlier B30 deployed4096-update two-ply search. The new policies use512
updates for the four-ply opening/deep trees, and A uses1024 for shallow later
trees. Consequently this is **not an isolated depth ablation**. Cold starts,
data generation and stopping boundaries also differ. B30 is a useful achieved
strength reference, not a matched experimental control.

| Evaluation round | A balanced wins | B balanced wins |
|---:|---:|---:|
|1|49.423%|48.950%|
|4|49.749%|49.615%|
|7|49.724%|49.671%|
|10|49.459%|49.124%|
|13|49.380%|49.559%|
|16|49.219%|Pending|

There is no demonstrated rising playing-strength trend. A's decline from its
early high is suggestive, but smaller than the uncertainty of that difference;
B fluctuates around a similar level after its first round. Neither has
demonstrated a balanced win rate above50%. The latest individual intervals lie
below50%, although B's upper endpoint is very close to50%.

Do not compare individual seats against50% as though the game had no first-seat
advantage. Balanced wins provide the equal-seat comparison. Relative to the
old B30 scores, both seats are lower, with the larger point-estimate shortfall
in P2. These are fixed-opponent scores, not exploitability estimates.

### Learning and compute

A's held-out belief-weighted target RMSE fell from0.225 after round1 to0.120
after round19. B's fell from0.156 at round4 to0.109 at round16. B's very first
split had no early-position bucket, making its initial aggregate particularly
unrepresentative. Replay contents and bootstrap targets change between rounds
and between arms; these curves are not accuracy on one fixed oracle dataset.

At the latest fit, held-out error by output seat was:

| Run | P1 target RMSE | P2 target RMSE | Training diagnostic P1 / P2 |
|---|---:|---:|---:|
| A |0.0927|0.1466|0.0616 /0.0791|
| B |0.0819|0.1476|0.0498 /0.0639|

The P2 generalization gap is a concrete diagnostic priority. It does not prove
that those errors cause the match deficit: the targets are approximate and the
validation distribution differs from deployment. Lower aggregate target error
has clearly not been sufficient for stronger play in these runs.

Mean component times over the latest five completed rounds:

| Component | A broad | B selective |
|---|---:|---:|
| Self-play collection |13.56min|14.45min|
| Internal-query labels |6.75min|7.32min|
| Refresh older labels |1.39min|1.53min|
| Network fitting |0.27min|0.45min|
| Total of these components |21.96min|23.75min|

A has generated about26,061 labels per measured training hour; B17,232. A's
latest collection used8192 episodes, B's2560. This is a real cost of the
selective trees under the current time-adaptive collection recipe. The labels
do not have equal information value, so label count alone does not rank methods.

Evaluations take about5.7-5.9min on A and8.2-9.3min on B. Completed evaluation
time is7.7%/10.1% of accounted training-plus-evaluation time, respectively.
The shared opening costs roughly4.3-4.4min in each evaluation. Controls reduce
latest per-seat trajectory variance by approximately9-14x relative to the
uncontrolled range scorer. Thus the current uncertainty is usable despite only
128 trajectories per seat; it still does not resolve small differences between
the arms or successive snapshots.

### Interpretation and next discriminating check

The expensive search/label pipeline is operating; fitting is a small fraction
of runtime and is selecting improving checkpoints. The unresolved issue is
whether the local games and their learned boundary values yield better actual
policies. More fitting or more rounds alone is not yet supported as the fix.

Three plausible explanations deserve separation:

1.512 updates may be insufficient for the larger opening game. It now controls
  the first four actions; all later depth changes leave that shared choice intact.
2.Deeper search still optimizes approximate, changing boundary values. Better
  fit to those values need not improve their strategic accuracy, especially P2.
3.Selective search spends more per trajectory and collects fewer labels per
  hour, without an established strength gain over broad search.

The most informative small follow-up would freeze a current network and vary
only opening updates (512 versus2048 or4096), retaining normal belief-dependent
leaf refreshes and using paired evaluation trajectories. This would distinguish
insufficient inner solving from some of the learning problems. It is a proposal,
not launched by this review. A later depth comparison should also control the
search budget or explicitly compare at equal wall time.

Evidence saved locally: `artifacts/pbs_depth_review_20261111/A_summary.json`,
`B_summary.json`, and the plotting script `analyze.py`. No GPU jobs were paused,
reconfigured or added for this analysis.
