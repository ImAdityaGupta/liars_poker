# Iterative range-conditioned continuation values

**23 November, 17:27 UTC: scoring paused at the user's request.** Its saved
opening and completed trajectories are retained. The GPU moved to the
[matched CALL/M mechanism study](2026-11-23_17-23-00_matrix_call_hypotheses.md).
The partial panel below is not a completed 128-trajectory-per-seat experiment.

## Question

Can a more carefully solved, range-conditioned compact continuation game
provide better leaves than the single backward improvement pass?

The previous independent-range candidate scored **17.107 pp own-D1 gap**
at 128 public trajectories per seat (95% CI 13.646–20.568). It used exact
payoffs for a policy obtained by one greedy backward pass at frozen reference
beliefs. Those beliefs were no longer consistent with the updated policy.

## New experiment

Each outer frontier retains its **own** incoming P1/P2 reach factors. We form
the joint distribution with the compatible-deal matrix once, then repeatedly:

1. Evaluate the current pair of compact continuation policies to terminal CALL.
2. Propagate their joint occupancy from that frontier's supplied ranges.
3. Update mixed actions using regret matching, with refreshed conditional values.
4. Accumulate an occupancy-weighted linear average.

The final continuation matrix is the exact per-hand-pair terminal payoff of
that averaged compact policy. The outer CALL-versus-continuation resolver
starts with fresh regrets after these matrices have been installed.

Distinct frontier beliefs are never pooled. The compact policies still only
observe their own hand, acting seat and latest claim. Consequently this is
an optimizer in a restricted policy class with forgotten history, **not a
guaranteed perfect-recall CFR equilibrium solver**.

We keep the outer search comparable to the previous range experiment:
4,096 opening updates, 512 later updates, 4,096 growth edges, the same frozen
projected learned pilot, and the same root gadget / handoff rules. Each M is
fixed during the final outer solve. Refreshing the *outer* frontier beliefs
again is a separate possible extension.

## Checks and measurements

- Exact terminal values, joint occupancy and action derivatives are checked
  against the original serial/state-loop implementation.
- Batch members have independent policy/regret/average buffers.
- Zero ranges, seat signs, blocker weighting, and workspace resets are checked.
- Time and local deviation residual are measured at increasing inner budgets.
- Whole-game strength uses the actual deployed policy's own normalized D1
  attacker, full compatible-hand integration and the existing hybrid rollout
  control variate. Saved openings and indexed public trajectories are retained.

The compact-game diagnostic is the best change at one public node, over all
own hands at that node. It is **not** a full best response. The whole-game D1
gap is also an approximation to exploitability. We report them separately;
a small inner residual alone does not establish whole-game safety or Nash play.

## Evaluation speed audit, 23 November 14:47–15:02 UTC

The expensive part is constructing the defender at new public anchors, not
sampling its actions or calculating D1 choices after its rows are available.
The first six scored trajectories took 1,184.08 seconds, of which 1,182.01
seconds were new resolver calls: **99.8%**. Six new anchors were solved. A
trajectory using only cached positions took 0.041 seconds. The opening remains
saved, and each seat already has a 256-block CPU cache shared across the D1
attacker's sibling queries.

A representative later anchor spent 136.91 seconds producing 3,584 M matrices
and 147.78 seconds total, including the outer solve. The opening spent 449.92
seconds on 5,641 matrices and 531.29 seconds total. This is much more work
than the previous one-pass continuation construction; the 128 inner updates
are repeated independently for every frontier. They are not the outer 512
later-position updates or the 4,096 opening updates.

### What was measured

The scorer was briefly suspended **in memory** for bounded GPU probes, then
the same process resumed automatically in `finally`. Its opening, CPU caches
and completed scores were not discarded. The separate original learner stayed
paused. A first profiling attempt tried an unsupported nested CUDA graph
capture; that isolated probe exited and resumed the scorer after eight seconds.
The probe was corrected to capture operators directly and completed normally.

At an early continuation state, one batch-of-four inner update takes about
12.06 ms: 5.13 ms backward values, 5.06 ms forward occupancy, 1.33 ms action
derivatives, and the remainder regret/average updates. Thus approximately
84% is the two private-hand-pair dynamic programs. GPU utilization was 100%.
This is not primarily Python launch overhead.

| Candidate execution improvement | Measured outcome | Decision |
|---|---|---|
| Capture eight updates in one CUDA graph | Essentially unchanged time; exact same M | No benefit to adopt |
| Narrow each state/action array to the exact starting claim | 1.3–3.1x faster in tested cases, but changed some off-range M entries significantly | Do not mix into the current policy |
| GPU thread layouts: 1, 2, 4, 8, 16 warps | No large consistent improvement; changed reduction order and some resulting M entries | Retain current layout |
| Skip unreachable prefix DP iterations, retaining the original padded axes and reduction layout | 1.02–1.23x throughput; all 80 tested matrices identical bit for bit | Implemented for future service instances |
| Exact duplicate beliefs / exactly-zero hand support | All 2,278 saved-panel inputs distinct after scale normalization; all 246 hands positive in both ranges | No saving demonstrated on this panel |

The larger differences in the cropped/thread-layout tests are not being
dismissed because their belief-weighted errors are small. The outer solver
can query hand pairs which had negligible pilot probability. Maintaining
those entries matters too. These tests expose numerical sensitivity of the
finite inner optimizer, not evidence that a faster variant is equally strong.

The accepted kernel change omits only public states before the supplied
starting claim. It retains all hands, all legal future actions, 128 updates,
the same regularization and averaging, and the same FP32 reduction dimensions.
Both actors and mixed starting-state batches passed full-matrix exact equality.
Five existing local derivative/continuation tests also passed.

The live scorer was **not restarted** to adopt this modest gain: that would
discard its already-expensive in-memory anchor caches. The optimized service
is available to subsequent launches. The deployed evaluation's algorithm,
sample prefix, solve budgets and accuracy remain unchanged. This audit does
not establish a quality-preserving order-of-magnitude speedup. Larger savings
would require a more substantial exact DP implementation, or a separately
validated change to how many continuation problems we solve.

### What the candidate does, in plain terms

1. Grow an explicit two-ply tree with up to 4,096 extra edges. The frozen
   projected learned matrix provides the growth/pilot estimates.
2. At each nonterminal frontier, take that frontier's own pilot hand-reach
   factors. Apply the compatible-deal matrix to form its joint belief.
3. Optimize a compact continuation policy for 128 updates. This policy sees
   own hand, acting player and latest claim. Refresh its conditional beliefs
   each update and form its linear occupancy-weighted average.
4. Evaluate that fixed averaged policy to terminal CALL for every hand pair.
   These exact policy payoffs form M. There is no rollout sampling or learned
   value prediction inside this final M calculation.
5. Freeze these M matrices, reset the outer regrets/averages, and solve the
   explicit CALL-versus-M game for 4,096 opening or 512 later updates. The
   outer frontier ranges are not refreshed again in this experiment.
6. Deploy the existing SoG resolving/handoff rule and root gadget. Each
   anchor solve covers all opponent sibling replies. Score the resulting
   policy against its own normalized D1 attacker, integrating compatible
   private hands and using the existing hybrid rollout control variate.

The word “exact” applies to payoffs **of the resulting compact policy**.
Neither its last-claim restriction nor 128 optimizer updates makes it an exact
equilibrium of the full-history game.

Evidence: `artifacts/range_iterative_20261123/speed_audit_{live,benchmark,kernels,prefix}.json`.
Probe: `scripts/audit_pbs_range_eval_speed.py`; accepted kernel:
`scripts/pbs_last_claim_live_suffix.py`.

## Execution log

### 14:05 UTC — learner preserved; GPU validation started

The original indefinite learner PID 277538 was paused in memory. Its replay,
optimizer and partial cycle are retained. A scoped recovery watchdog restores
it after the finite study. No artifacts were deleted.

The straightforward iterative implementation costs about 0.97 seconds per
early PBS for 128 updates, versus roughly 6 milliseconds for the earlier
single pass. That would make broad whole-game scoring too costly. A new exact
GPU path fuses backward values and forward occupancy over private hand pairs
and forms all action derivatives using batched matrix products.

CPU derivative/optimizer parity passed. Initial GPU arithmetic parity passed,
but repeated optimization exposed floating-point sensitivity in nearly tied
rows: rounding-scale positive regret could become an arbitrary pure action.
The new inner solver ignores advantages within 2e-6 conditional utility and
adds 1e-3 times the frozen reference row before normalizing positive regrets.
This prior becomes negligible as substantial regrets accumulate. This is an
explicit small algorithmic stabilization, not a claim of bit-identical policy
trajectories. It does not alter the existing learner or prior experiment scores.

Budget, timing, convergence and whole-game results will be appended below.

### 14:22 UTC — finite whole-game test launched

All seven local checks passed. GPU fixed-policy arithmetic agrees with the
original implementation within 8e-7 utility. Reusing a workspace after a
different PBS and opposite actor reproduces the original output bit for bit.
The suffix-compacted game also matches exact full-state payoff evaluation.

The GPU sweep tried batches 1, 4, 16 and 32 and pair tiles 16, 32 and 64.
Batch 4 / tile 32 is used: larger batches did not improve throughput; batch
32 exceeded available memory while retaining the paused learner. No learner
state was lost. The matched early-state test improved from about 0.97 to
0.224 seconds/PBS for 128 updates, approximately **4.3x**. Suffix compaction
further removes unreachable state/action axes, especially useful later.

| Starting bucket (claim index + 1) | Time/PBS, 128 updates | Mean largest single-node gain, P1 / P2 (win pp) |
|---|---:|---:|
| 1 | 387 ms | 0.523 / 0.171 |
| 16 | 194 ms | 0.955 / 0.137 |
| 32 | 113 ms | 0.718 / 0.181 |
| 48 | 40 ms | 0.191 / 0.077 |
| 64 | 5.8 ms | 0.00030 / below 0.000001 |

These are four sampled opening-frontier PBSs per bucket, not a representative
whole-game equilibrium test. At 256 updates the early/middle residuals fall
further, but the first whole-game candidate uses 128 to keep cost bounded.

![Convergence and GPU cost of the iterative range solver](../../figures/pbs_iterative_ranges_20261123.png)

Floating-point caveat: after eight independent update trajectories, nearly
unreachable rows can still differ across reduction orders. The largest raw
probability difference in the early validation panel was 0.056, while the
supplied-range pair-payoff RMSE was 0.00000463. The individual value/occupancy
and conditional-action calculations pass stricter parity tests. We are not
claiming identical optimizer trajectories or a uniquely determined
off-range policy; the frozen prior regularizes those ambiguous rows.

Production has 5,641 independent continuation matrices at the opening, then
the same deployed resolving rule at later decisions. Scoring alternates
eight-trajectory seat panels toward **128 per seat**, with the existing
control variate and exact compatible-hand integration. It retains the opening
and every completed score. Supervisor 283681 / worker 283780; dashboard
18813. A six-hour safety ceiling restores the original learner on failure or
timeout; normal completion also restores it. This is a finite experiment,
not a change to the indefinite learning recipe.

### 14:27 UTC — opening continuation phase complete

The 5,641 independently solved continuation matrices took roughly 7.5 minutes;
the 4,096-update outer solve follows. This is substantially costlier than the
previous 10.9-second single-pass matrix phase, despite the speedups versus a
naive iterative implementation. The comparison buys repeated policy/belief
updates, rather than another greedy pass. Later solves will dominate scoring
cost; the first trajectories will provide an end-to-end estimate.

The dashboard's live-study display, historical comparison rows, confidence
interval rendering, zoom and refresh were checked in a browser with no errors.
A lightweight laptop report mirror updates the live results section every
two minutes; it does not control GPU work. Large matrices are temporary GPU
workspaces; saved openings, indexed scores and logs retain the experiment.

The full opening was saved at 14:27 UTC: **531.29 seconds (8.85 minutes)**,
of which 449.92 seconds constructed M. The final outer leaf-game residual
was 0.0000918 centered utility; whole-game scoring is now running. There
were 93 zero-joint pilot frontier inputs, which use the compatible chance
prior fallback. All other frontiers retain their separate conditioned ranges.

The preceding one-pass score needed 129 distinct later anchor solves across
256 public trajectories. With the new cost per anchor, this scoring job is
expected to take hours rather than the previous 22 minutes; the actual rate
depends on the new policy's histories and cache reuse. The six-hour cap
preserves partial scores and restores learning if the fixed panel is unfinished.

Validation evidence was downloaded and SHA-256 checked:
`e45e2125e31838dff4b9027f1b1f5bb28ccd0819476dab0c9e77d1eeff4effc7`.
The production source bundle SHA-256 was
`c55b4950d22d2c82d5576891571afe08e7f3162e6390d0946f0baf49507ad080`.


<!-- iterative-live:start -->

## Live whole-game test

Updated 2026-11-23 19:01 UTC.

Each policy faces its own D1 attacker. Individual seat wins and the combined gap include 95% sampling intervals. A partial panel is provisional.

| Policy | N per seat (P1 / P2) | P1 win [95% CI] | P2 win [95% CI] | D1 gap, pp [95% CI] |
|---|---:|---:|---:|---:|
| Projected fit · 4k opening expansion | 256 / 256 | 46.539% [45.252, 47.827] | 48.515% [47.691, 49.339] | 4.946 [3.417, 6.475] |
| Projected fit · 64k opening expansion | 512 / 512 | 48.508% [47.804, 49.212] | 48.854% [48.268, 49.440] | 2.637 [1.721, 3.553] |
| Projected fit · 256k opening expansion | 512 / 512 | 48.854% [48.167, 49.541] | 49.262% [48.725, 49.799] | 1.884 [1.012, 2.756] |
| November 10 exact continuation · 4k expansion | 128 / 128 | 42.500% [41.132, 43.867] | 49.841% [47.662, 52.019] | 7.660 [5.088, 10.232] |
| Individual PBS · one backward pass · 4k expansion | 128 / 128 | 41.943% [39.537, 44.349] | 40.950% [38.462, 43.438] | 17.107 [13.646, 20.568] |
| Individual PBS · 128 refreshed-belief updates · 4k expansion | 88 / 88 | 41.930% [38.537, 45.324] | 46.798% [44.302, 49.294] | 11.272 [7.059, 15.484] |

[Live dashboard](http://localhost:18813). Range scoring is paused. The dashboard retains these partial scores alongside the later CALL/M mechanism tests.

<!-- iterative-live:end -->
