# Gadget regularization and range-conditioned M

**26 November 01:00 UTC: attacker evaluations paused at the user's request.**
G50 completed 64 trajectories per seat/prefix; the owner and the next scorer
are retained in memory. The active GPU work is now the
[fixed-policy matchup matrix](2026-11-26_01-00-00_frozen_policy_matchup_matrices.md).
Completed results below are preserved. G100 there is the refitted-M 4,096-update
policy; original-M historical 8,192 remains a separate reference.

## Question

Does preserving the previous search's opponent range improve the committed
policy's later handoffs, particularly against minimum-raise-prefix attackers?
The latest refit changes opening behavior substantially without establishing a
strength improvement. The root gadget and continuation model should be studied
as separate sources of error: an inaccurate model can create unrealistic
inherited bounds, while an unregularized gadget can discard useful reference
range information even with the same model.

## Frozen comparison: G50 versus the existing refitted policy

| Component | Setting |
|---|---|
| Opening | Reuse exactly `matrix_refit_20261125/refit/opening_4096` |
| Opening tree | 3,121,385 edges; uniform four ply plus saved selective expansion |
| M | Exactly the same frozen `refitted_M.pt` |
| Execution | Commit to the saved frontier, including all covered later decisions |
| Later solving | 65,536 extra edges, four growth stages of 16 selection updates, 1,024 final CFR+ updates |
| Changed component | 50% original gadget-enter reach + 50% saved opponent reference reach |
| Comparison | Existing unregularized refitted policy, labelled G100 |
| Attackers | Own D1; minimum raise on first one/two attacker turns, then own D1 |
| Evaluation | Both defender seats; 16, 64, 128, 256 public trajectories per seat/panel |
| Precision | Integrate compatible private hands; hybrid152k action controls; exact-opening/CALL-residual estimator for ordinary D1 at checkpoints |
| Storage | Link the verified opening/M; no new multi-GiB opening or resume checkpoint |

This is a new complete policy, because later action rows change. It does not
need a new opening solve: the initial solve has no resolving gadget. Reusing
the exact opening isolates the handoff intervention and saves time and disk.
The original 4k/8k and refit policies/results remain intact. No matched M control
is reinstated. Existing refit scoring is paused in memory, preserving completed
games and its in-flight work.

## Exact gadget change

Let x be the protected player's own reach factor at the handoff anchor, u the
full-support uniform opponent factor, r the normalized opponent realization
factor reconstructed from the previous **played average**, and g(y) the current
gadget ENTER probability for opponent hand y. The new entering factor is

$$
z(y)=\alpha u(y)g(y)+(1-\alpha)r(y),\qquad \alpha=0.5.
$$

The compatible entering deal mass remains proportional to D(x,y)x(x)z(y).
The 50/50 coefficient refers to range factors: conditioning on deck
compatibility and gadget entry can change the realized mixture mass.
**Do not normalize z to sum to one.** The missing gadget-enter mass is genuine
EXIT probability and determines its tradeoff with the inherited exit payoff.

The extra reference component is forced to enter, sharing the same downstream
information sets/action rows as the ordinary gadget component. There is no
observable branch label on which the opponent can condition its subgame play.
The opponent can still choose its subgame actions freely; this is not a frozen
opponent continuation policy and does not expose either actual private hand.
The gadget's own regret update is unchanged up to a positive constant scale.

The protected player's regret updates, opponent action averages, explicit
CALL/M leaf averages, inspection, growth selection and exported reaches all
use the combined entering reach. Adjusting only the regret backup while
averaging using the old gadget-enter probability would be inconsistent.

At a handoff we reconstruct r from the previous plan's root opponent factor
and its average action probabilities along the public path, **before the last
opponent reply**. Thus all sibling reply queries reuse the same new solve.
If this reference path has exactly zero mass, use a uniform factor and report
that fallback. We do not substitute the actual attacker's private hand/range.

The current code's inherited bounds are BR values in the approximate CALL/M
game, not certified full-game bounds. Regularization is an empirical policy
change, not a claim of monotonic exploitability improvement. Student of Games
describes blending the gadget range with the previous opponent range, using
alpha=0.5: [Modified continual re-solving](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/).

## Validation gates

- Alpha=1 reproduces the original gadget; alpha=0 reproduces the corresponding
  ordinary fixed-range subgame on supported hands. Zero-reach averages are
  arbitrary and are compared only where they affect the played policy.
- Combined reach and action-average weights agree algebraically; absent enter
  mass is not normalized away.
- Exported reference ranges are reconstructed from the played average, while
  inherited bounds remain the original opponent-BR summaries.
- Both actor/protected-seat orientations agree between the simple reference
  implementation, fused CUDA kernels and CUDA graphs within small float32
  tolerances. Value inspection remains zero-sum.
- Full 246-hand 64k/1,024-update later solves are timed in both seats, with
  alpha=1 and alpha=0.5; repeated queries reuse the same saved plan.
- Whole-game scoring uses the actual changed policy for D1's hypothetical
  reply queries. Scores and caches are isolated under a new frozen identity.

## Multiple M matrices: next design, not part of G50

The user prefers updating the effective matrix during CFR as beliefs change.
This is the intended next direction. The **learned parameters stay frozen
within a search**; the mixture weights are recomputed at the supplied PBS.

### A jointly trained structured model

Start with K=2 bounded expert matrices per claim, a shared base, and a small
public-range gate:

$$
M_c(\beta)=\sum_{k=1}^{K}\alpha_k(\beta,c)M_{c,k},\quad
\alpha(\beta,c)=\operatorname{softmax}(g_\theta(\beta,c)).
$$

Input both normalized reach vectors, actor/seat orientation and latest claim;
these determine blocker-corrected probabilities through D. Additional rank
features can be deterministic inputs, but should not replace the full vectors
before showing that the compression is harmless. The gate sees a public PBS,
never the sampled actual hand. Use the same mixture for both value heads.

Initialize experts near the existing M with small distinct perturbations. Fit
the gate and all experts **jointly** through the same CALL/M leaf calculation,
using both compatible per-hand target vectors. Do not independently cluster
each head or train one expert per handful of hand-pair observations. A label
supplies 492 conditional values, not a 246-by-246 realized payoff matrix.

Retain bounded entries and shrink experts toward the shared M; report gate
utilization, expert separation, and held-out errors. A gate can collapse to one
expert, and extra capacity can fit noisy teacher targets. Neither is evidence
of successful range adaptation by itself. The matrix decomposition is not
uniquely identifiable; value/policy quality matters more than interpreting each
expert as a particular strategic type.

### Training data and validation

The existing internal and true-frontier teacher datasets are useful for a
first fit, but insufficient to establish robustness to changing ranges. At a
small set of recurring public histories, generate several plausible range
variants from actual CFR iterations, gadget entries and unilateral deviation
paths, then re-solve each variant for its own targets. Reusing the old target
after changing its input ranges is invalid.

Keep all variants of the same history in the same train/validation partition.
Report errors separately on ordinary reach, gadget-enter and deviation-driven
PBSs, and on hands for which CONTINUE is selected. Joint per-hand zero-sum
consistency and CALL-floor behavior should be checked alongside RMSE.

Keep unconstrained PBS-value targets separate from values produced by a
particular inherited-bound-constrained policy. The latter also depends on the
bound vector/reference context; a range-only gate should not be silently asked
to predict both different problems.

### Dynamic use inside CFR

At each chosen leaf refresh, construct the PBS from the current realization
factors, including the resolving gadget where present. Recompute the common
gate and contract each expert against the opponent range. Keep the exact CALL
option explicit. Do not materialize one dense matrix per frontier: perform K
grouped contractions plus small mixtures. K=2 should retain batching by claim.

The solver must have an explicit convention for current versus average PBSs,
alternating player updates, value scaling and final policy averaging. Dynamic
gating changes the continuation game during solving: bounded coherent matrices
alone do not supply a convergence proof. Validate first against small exact
range-dependent oracles, then measure fixed-budget policy quality. We should
not silently mix the older modified CFR-AVG convention with current-PBS gates.

## Execution log

### 23:31 UTC — dashboard restored and implementation isolated

The old remote dashboard was live; its local SSH tunnel had stopped. Restored
the hidden reconnecting tunnel on localhost18113 and verified its JSON endpoint.
The refit scorer was progressing (222/256 near this check), with approximately
12 GiB free disk. New solver code is isolated in `pbs_regularized_gadget.py`;
the existing production solver files/manifests are not modified.

### 23:35 UTC — previous evaluation preserved; CUDA checks started

Paused the refit owner and scorer in memory before GPU validation. The pause
receipt records exact process identities and prior progress. The new bundle
was SHA-256 checked after upload. No experiment artifacts were deleted.
CPU endpoint/reference tests and CUDA graph/parity tests are running before
any G50 production scores are accepted.

### 23:42 UTC — full-size gates passed; production queue launched

All 16 CPU/CUDA cases passed. Four real 246-hand handoff probes also passed:
G100/G50 took 21.54/19.52 seconds in the P1 example and 19.83/21.03 seconds
in P2 (individual timings, not a speedup claim). Peak allocated worker memory
was 2.42 GiB. Opening loading plus all probes took 226 seconds. No new large
policy export was required. The new own-D1/N1/N2 queue is launched at 16 per
seat/panel, followed automatically by 64/128/256 and precision passes.

The inherited `guard_entry_mean` diagnostic is an entering compatible-mass
ratio to the old uniform-base mass, **not** a probability once the reference
mixture changes that base mass; it can exceed one. This telemetry is not used
as a solver input or claimed as a safety certificate.

Dashboard rendering and both interactive Plotly charts were checked in a real
browser, with numerical result tables, labeled axes and working zoom. A local
lightweight mirror updates the following results section every 45 seconds.

## 26 November: normalization, expert collapse and comparisons

### Why z is not normalized in the solver

It is valid to normalize z to describe the opponent's hand distribution
**conditional on entering**. It is not valid to discard the corresponding
entry mass in the counterfactual value calculation. That would change the
weight of ENTER relative to the gadget's EXIT payoff.

For a two-hand example without blockers, let u=r=(0.5,0.5), g=(0,1), and
alpha=0.5. Then z=(0.25,0.5): 0.75 enters and 0.25 exits. The conditional
entering distribution is (1/3,2/3). Using that distribution is equivalent
only if the entering value retains its 0.75 weight. Simply replacing z by
its normalized version inflates that branch's contribution by 4/3. With
blockers, the joint conditional distribution is proportional to D(x,y)x(x)z(y);
normalizing this joint for inspection is different from removing its mass
from regret backups. Keeping unnormalized reaches is the simpler implementation.

### Two experts need useful specialization, not an arbitrary distance

Collapse is possible. Exactly equal experts and a symmetric gate can remain
symmetric, which is why their initialization should differ slightly. A gate
that always selects one expert is another failure mode. Monitor both gate
usage and the experts' **predicted hand values on the same held-out PBSs**.

A reward for large raw matrix distance is a poor first remedy. Different
matrices can give almost identical range-contracted values; unsupported hand
pairs and weakly identified directions can absorb the penalty without helping
play. Conversely, if two experts genuinely need similar entries, forcing them
apart adds error. Start with distinct initializations, a shared base and joint
training. Mild gate load balancing can be tested if an expert receives no
training, but neither equal usage nor different entries is the objective.
Retain a single expert if the extra capacity does not improve held-out values
and policy strength.

One PBS per full history does not imply one example per M: many histories
share the same latest claim and therefore train the same experts. That is a
reasonable starting dataset. However, it poorly tests how values change when
the *same* history has different ranges. The targeted addition is several
plausible PBS variants at selected recurring histories, each with its own
fresh teacher solve. Keep related histories/variants together when splitting
training and validation. Do not change ranges while retaining the old label.

### Dashboard and archived findings

The new dashboard initially showed only G50/G100. Historical 8192 was omitted
from that view, not deleted. It is now restored to both charts and the numeric
table. All nine policy/attacker rows display tail counts for the same sample
pool as the displayed score. A topology-only CPU replay reproduces the existing
ordinary-D1 precision tail counts exactly (refit 80/9; historical 8192 194/24)
and supplies the analogous counts for N=1/2, without new games or GPU work.
Actual played paths leaving the opening are reported separately. Historical
scores and precision updates are retained in the [large-opening report](2026-11-25_07-30-00_large_opening_overnight.md)
and [M-refit report](2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md).

At this review G50 has only about 20-25 trajectories per seat/panel. Its
intervals are still too wide to establish a regularization improvement.
Original-M 8192 has an ordinary-D1 gap of 0.023pp [-0.490,0.536], but N=1
exposes 1.868pp [0.679,3.058]. Thus near-zero ordinary D1 does not mean the
policy is unexploitable. The refit improves its held-out teacher fit but has
not established better whole-game strength; historical/refit comparisons also
differ in opening warm-start and iteration history. G50/G100 is the cleaner
comparison because the opening and M are exactly shared.

The current [pairwise matrix](2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md)
contains H074/H152, L030/A011/B005, CALL4/HALF0/N006. It predates C1-C5 and
the latest large openings. A focused extension is proposed there; no new
matches are launched as part of this dashboard/documentation update.

<!-- LIVE_GADGET_RESULTS -->
## Live results

Updated 2026-11-26T19:16:52Z. Stage: **loading_cached_opening**.

| Policy | Attacker prefix N | Games P1/P2 | Tail P1/P2 | Played beyond P1/P2 | P1 win [95% CI] | P2 win [95% CI] | Gap [95% CI], pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| G50: 50/50 gadget / exact opening | 0 | 64/64 | 43/5 | 17/3 | 48.698% [47.434, 49.962] | 50.301% [49.740, 50.861] | 1.001 [-0.382, 2.384] |
| G50: 50/50 gadget / action controls | 1 | 64/64 | 58/35 | 33/16 | 50.758% [49.019, 52.497] | 49.931% [48.716, 51.146] | -0.689 [-2.810, 1.433] |
| G50: 50/50 gadget / action controls | 2 | 64/64 | 51/49 | 46/39 | 51.741% [49.739, 53.743] | 47.120% [44.820, 49.420] | 1.140 [-1.910, 4.189] |
| G100: existing refit / exact opening | 0 | 128/128 | 80/9 | 36/5 | 49.236% [48.350, 50.122] | 50.197% [49.822, 50.572] | 0.567 [-0.395, 1.529] |
| G100: existing refit / action controls | 1 | 228/228 | 212/130 | 128/70 | 49.390% [48.272, 50.508] | 48.968% [48.063, 49.873] | 1.643 [0.204, 3.081] |
| G100: existing refit / action controls | 2 | 228/228 | 193/173 | 175/133 | 52.834% [51.806, 53.861] | 46.888% [45.615, 48.161] | 0.278 [-1.358, 1.914] |
| Historical 8192: original M / exact opening | 0 | 320/320 | 194/24 | 90/1 | 49.892% [49.390, 50.393] | 50.086% [49.976, 50.196] | 0.023 [-0.490, 0.536] |
| Historical 8192: original M / action controls | 1 | 320/320 | 305/159 | 255/69 | 49.261% [48.368, 50.154] | 48.870% [48.084, 49.657] | 1.868 [0.679, 3.058] |
| Historical 8192: original M / action controls | 2 | 320/320 | 285/212 | 263/142 | 51.541% [50.545, 52.537] | 47.823% [46.902, 48.744] | 0.636 [-0.721, 1.993] |

N=0 is ordinary own-D1. N=1/2 forces minimum raises on the first one/two attacker turns. The opening and M are identical between G50 and G100; only subsequent resolving changes. Historical 8192 uses original M and more opening updates, so it is not an isolated gadget ablation. Tail counts include trajectories requiring D1 hypothetical queries outside the opening; played-beyond counts only actual defender paths. Both count the displayed score pool, which can lag the newest raw games until precision refreshes. N=1/2 scores have not changed estimator. Gap intervals combine independent seat variances. No full-game equilibrium certificate is implied.

Correctness gates: **passed**, 16 cases.

### Full-size handoff timing

| Defender | Gadget alpha | History | Seconds | Extra solves |
|---|---:|---:|---:|---:|
| P1 | 1.0 | 15 | 21.54 | 1 |
| P1 | 0.5 | 15 | 19.52 | 1 |
| P2 | 1.0 | 31 | 19.83 | 1 |
| P2 | 0.5 | 31 | 21.03 | 1 |

Timings include plan construction/export and are individual solves, not batched throughput.
