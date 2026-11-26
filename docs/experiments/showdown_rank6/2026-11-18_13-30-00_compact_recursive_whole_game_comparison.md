# Compact recursive HALF0: whole-game comparison

## Question

Do compressed selective 2/4/6 or 4/6 suffixes improve whole-game play after the
same frozen N006 opening? This follows the
[implementation and timing study](2026-11-18_11-00-00_compact_recursive_half_search.md).

## Fixed comparison

- **CG246:** two-ply base, selective extensions to four and six plies.
- **CG46:** four-ply base, selective extensions to six plies.
- Both: HALF0 leaves without a network correction; 512 canonical final updates;
  three selection passes of 16 updates; 16,000 added public edges; 25% of the
  selection budget reserved for approximate deviation reach; 0.01% maximum
  discarded blocker-corrected joint mass. Complete tails at at most 12 remaining
  raises. Every legal action is retained at expanded nodes.
- Preserve the entire selected block and private linearly sampled iterate.
  Full beliefs survive between blocks; compression applies only inside a solve.
- Frozen **D1(N006)** in the opposing seat: exact fresh-block iterate integration,
  eight particles for past hidden block states. No scoring hands or private
  scoring iterate are exposed to it. This is not a fresh own-D1 evaluation.
- N006's opening and its first four public decisions are unchanged. Saved
  three-ply prefixes contain the fourth decision's required rows and RNG state;
  they are resumed exactly, including games already finished before handoff.

## Sampling and estimation

64 public trajectories per seat, indices 0–63 from the existing confirmation
streams. Both candidates use matching streams. Existing N006/HALF2/HALF4 scores
are reused only with matching opponent identity and stream index. Missing N006
records are calculated; historical HALF2/HALF4 rows can have smaller N.

Cards are integrated using the exact compatible-hand joint distribution.
The deterministic one-reply action control has fixed coefficient one, chosen
by the preceding pilot. The unused hybrid-control coefficient is zero. Show
individual P1/P2 scores and equal-seat mean with 95% Monte Carlo intervals;
show paired differences as additional evidence. Do not condition the main
score on reaching a suffix solve. Report that coverage separately.

This is an **exploratory matched screen**: earlier positions and streams helped
guide the implementation. Interim intervals are descriptive, and they exclude
attacker approximation error. There is no optional stopping based on the scores.

## Execution and storage

Run on VM61054688's RTX 5090. Original comparison and precision workers remain
suspended. Read their attacker cache without modifying it; save new rows in an
isolated overlay. Do not duplicate the opening bank or continuation artifacts.
Save each trajectory atomically, plus small visited PBS records and source
hashes. A restart skips completed records and rejects changed configurations.
Stop at 64 trajectories per seat; no automatic learning or old-job resume.

Artifacts: `artifacts/pbs_recursive_matches_20261118`.
Dashboard: <http://localhost:18810>. Results and figures update every four
matched stream indices, with live JSON/dashboard updates after each trajectory.

## 18 November: score validation interruption

At 13:47 UTC the comparison stopped with 25 trajectories per seat for each
compact variant (100 new scores saved). Replay of P1 stream 25 returned a raw
score of `1.0000000000000002`: float64 reduction roundoff triggered the runner's
strict `score <= 1` assertion. This is a validation bug, not an observed change
in policy or scoring semantics. The correction permits only 1e-12 boundary
roundoff, retains the original score without clipping, and still rejects
nonfinite scores/controls or material probability violations. The source
revision preserves the original manifest and verifies that solver, attacker,
scoring calculation, seeds and completed records are unchanged.

At 25 matched streams, P1 changes versus N006 were -0.078 pp
[-0.783, +0.628] for CG246 and +0.190 pp [-0.466, +0.847] for CG46.
CG46 exceeded CG246 by +0.268 pp [+0.065, +0.471]. This does not establish an
improvement over N006 or over uniform four-ply HALF0. Intervals remain
exploratory, and the attacker is frozen D1(N006).

<!-- live-results -->
## Live results

384 / 384 scheduled arm/seat/trajectory records complete, including reused N006 records.

**Individual defender win rates**, with fixed unit reply control and descriptive 95% Monte Carlo intervals. HALF2/HALF4 rows reuse older scores and may contain fewer trajectories. Paired comparisons below use only matched indices.

| Suffix after the shared opening | P1 wins [95% CI] | P2 wins [95% CI] | Equal-seat mean [95% CI] |
|---|---|---|---|
| N006 | 37.978% [33.780, 42.176] (n=64) | 48.022% [47.559, 48.486] (n=64) | 43.000% [40.888, 45.112] |
| HALF0 2 ply | 39.483% [35.545, 43.420] (n=55) | 48.041% [47.554, 48.528] (n=55) | 43.762% [41.778, 45.746] |
| HALF0 4 ply | 39.140% [35.256, 43.023] (n=55) | 48.026% [47.537, 48.515] (n=55) | 43.583% [41.626, 45.540] |
| Compact 2/4/6 | 39.582% [36.140, 43.024] (n=64) | 48.090% [47.660, 48.519] (n=64) | 43.836% [42.101, 45.570] |
| Compact 4/6 | 39.133% [35.458, 42.809] (n=64) | 48.093% [47.664, 48.523] (n=64) | 43.613% [41.763, 45.463] |

![Individual scores and matched differences](../../figures/pbs_recursive_matches_20261118.png)

### Paired differences

These differences are in **percentage points**. They supplement the individual scores above.

| Candidate minus reference | Seat | Matched N | Change [95% CI], pp |
|---|---|---|---|
| CG246 - N006 | P1 | 64 | +1.604 [-0.383, +3.591] |
| CG46 - N006 | P1 | 64 | +1.155 [-1.171, +3.481] |
| CG246 - HALF2 | P1 | 55 | -0.477 [-1.371, +0.417] |
| CG46 - HALF2 | P1 | 55 | -0.313 [-1.322, +0.696] |
| CG246 - HALF4 | P1 | 55 | -0.134 [-0.754, +0.486] |
| CG46 - HALF4 | P1 | 55 | +0.030 [-0.035, +0.096] |
| CG46 - CG246 | P1 | 64 | -0.449 [-1.731, +0.834] |
| CG246 - N006 | P2 | 64 | +0.067 [-0.065, +0.200] |
| CG46 - N006 | P2 | 64 | +0.071 [-0.068, +0.211] |
| CG246 - HALF2 | P2 | 55 | -0.020 [-0.060, +0.020] |
| CG46 - HALF2 | P2 | 55 | -0.016 [-0.047, +0.015] |
| CG246 - HALF4 | P2 | 55 | -0.005 [-0.016, +0.005] |
| CG46 - HALF4 | P2 | 55 | -0.001 [-0.003, +0.001] |
| CG46 - CG246 | P2 | 64 | +0.004 [-0.004, +0.011] |

### Coverage and computation

| Variant | Seat | N | Streams reaching a suffix solve | New wall seconds |
|---|---|---|---|---|
| N006 | P1 | 64 | 45 | 4512.1 |
| HALF2 | P1 | 55 | 38 | 0.0 |
| HALF4 | P1 | 55 | 38 | 0.0 |
| CG246 | P1 | 64 | 45 | 972.6 |
| CG46 | P1 | 64 | 45 | 1573.4 |
| N006 | P2 | 64 | 10 | 11.3 |
| HALF2 | P2 | 55 | 8 | 0.0 |
| HALF4 | P2 | 55 | 8 | 0.0 |
| CG246 | P2 | 64 | 10 | 56.6 |
| CG46 | P2 | 64 | 10 | 104.4 |

The scoring joint over both hands is used only by the evaluator and its variance-reduction baseline. It is never passed to either policy or the attacker. The attacker remains D1(N006), so these scores do not establish own-D1 exploitability.
