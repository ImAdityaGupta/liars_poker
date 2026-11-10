# 5v5: reusing neural predictions within local CFR+ solves

## Question

Can less frequent neural inference buy substantially more CFR+ updates at similar
GPU cost, while retaining useful playing strength? This changes the approximate
solver: it is not an algebraically identical optimisation for refresh intervals
greater than one.

The previous search-budget experiment now has 512 trajectories per seat at
each of 128–4096 updates. Balanced wins versus frozen hybrid74k were 46.607%
at 1024 updates and 47.970% at 4096. More search helped on this frozen network,
but incurred approximately proportional cost. See the
[search-budget report](2026-11-07_16-09-00_5v5_round49_search_budget_comparison.md).

## Fixed inputs

- Research VM58333403; dashboard [18810](http://localhost:18810).
- Network: `artifacts/pbs55_weighted_overnight_20261107/round0049.pt`.
- SHA256: `e6aae3816cda4a021e48e729055b3b49792f5a94847de743151a5512c4e32200`.
- Frozen hybrid74000 opponent, used only for evaluation.
- Depth2, alternating CFR+, numerical batch8 (opening batch1).
- Linear private-iterate sampling over **all** updates; both actions of each
  block use the selected iterate as before. No iterate rounding or quantisation.
- Research training remains paused at50. Separate hybrid training is unchanged.

## What is cached

Refresh intervals are1,4,8 full alternating updates. Refresh happens at updates
1,1+R,1+2R,…, separately at each player's normal half-step. The cached arrays
contain the network's two raw conditional-value heads for every nonterminal
leaf and possible hand. They are reset whenever a different PBS batch is solved.

Every half-step still recomputes current ranges, compatible opponent hand
masses, exact call values, and the cheap bounded zero-sum projection. It then
multiplies predictions by **current** counterfactual reach. Caching already
weighted values would be incorrect when reach changes. Reapplying the projection
also prevents stale outputs from losing their zero-sum/bounded property under
the new ranges. The expensive network trunk and feature construction run only
on refresh steps.

This preserves structural consistency, not accuracy: the network sees slightly
stale beliefs. In particular, additional CFR+ iterations are not guaranteed to
repair that approximation. Playing-strength measurements decide whether the
tradeoff is useful.

## Experiment and stopping rule

1. CPU tests and actual246-hand CUDA checks: refresh1 equivalence; eager/graph
   agreement; resets; separate alternating caches; exact calls; changing,
   zero and tiny reaches; linear sampled-iterate selection.
2. Three timed256-update repetitions at opening, early, middle and late roots,
   for refresh1/4/8. Record graph setup separately and measure GPU memory.
3. 4096-update refresh4 and refresh8 matches, four128-trajectory pools per seat.
   Reuse the completed512/seat refresh1 baseline; no new baseline matches.
4. Optional exploratory8192-update follow-up: require early/middle benchmark
   speedup at least1.7x and a fixed-budget balanced point loss no larger than1pp.
   Among qualifying intervals choose the smallest loss. Complete all four pools
   for that follow-up too. Actual match time, including changed game paths,
   determines whether cost is comparable.

Each arm uses the same saved four seed streams and independently calibrated,
fixed control coefficients. Absolute estimates use all completed pools; paired
differences use only pools completed for both arms. Report both seats, balanced
win rate, 95% sampling CIs and minutes. These are head-to-head measurements,
not exploitability. The selected follow-up is exploratory and does not constitute
an independent confirmation of a tuned winner.

## State and artifacts

Implementation and25 CPU checks passed before launch. CUDA gates and timings
precede production matches automatically; a failed gate stops the experiment.
The runner resumes completed pools, has an exclusive GPU-owner lock and a
three-attempt restart wrapper. No automatic self-play resume.

- Output: `artifacts/pbs55_leaf_refresh_round49_20261107/` on research VM.
- `config.json`, `benchmark.json`, `summary.json`, `status.json`, `events.jsonl`.
- `refreshR_updatesT/pool_NNN.json`: raw scores, controls, seeds and timings.
- Dashboard18810 has a dedicated panel above the previous budget comparison.
- Implementation: `scripts/pbs_leaf_refresh.py`; runner
  `scripts/run_pbs55_leaf_refresh.py`; tests `tests/test_pbs_leaf_refresh.py`.

Results will be recorded below when completed; the live dashboard contains
partial results with explicit trajectory counts.

### Initial GPU checks and timings

Launched18:51 UTC. Both actor orientations pass bitwise refresh1 parity against
the previous CUDA implementation, bitwise eager-versus-graph checks at4/8,
and repeated-query reset checks. All25 CPU tests also passed on the VM.

Median seconds for256 full alternating updates, three repeats, setup excluded:

| Latest claim index | Batch | Refresh1 | Refresh4 | Refresh8 | Speedup4 / 8 |
|---:|---:|---:|---:|---:|---:|
| Opening (−1) | 1 | 0.1897 | 0.1544 | 0.1471 | 1.23× / 1.29× |
| 8 | 8 | 0.6275 | 0.4259 | 0.3915 | 1.47× / 1.60× |
| 35 | 8 | 0.2543 | 0.1946 | 0.1846 | 1.31× / 1.38× |
| 55 | 8 | 0.1430 | 0.1226 | 0.1191 | 1.17× / 1.20× |

These are local-solve timings, not full-match speedups. The combined early/middle
speedups are1.42× and1.53×, below the1.7× eligibility threshold for doubling to8192.
Therefore the current queue will complete the two4096 comparisons and finish
without that follow-up unless the experiment is explicitly revised. Expect
roughly40–50min for both comparisons if whole-game timing follows the local
measurements; actual timing depends on changed game paths.

Initial evidence: [benchmark and live status snapshot](../../data/pbs55_leaf_refresh_round49_20261107.json).

### Completed results, 19:34:30 UTC

All arms have512 trajectories per seat,4096 updates, the same frozen round49
network and hybrid74k opponent. Total new match time was42.63min. Refresh1
reuses the previous completed evaluation.

| Neural refresh interval | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] | Match minutes | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 49.742% [48.906,50.578] | 46.198% [45.386,47.010] | 47.970% [47.387,48.553] | 31.62 | 1.00× |
| 4 | 50.744% [49.871,51.617] | 46.645% [45.933,47.356] | 48.694% [48.131,49.258] | 22.28 | 1.42× |
| 8 | 50.018% [49.122,50.914] | 44.605% [43.835,45.375] | 47.312% [46.721,47.903] | 20.35 | 1.55× |

Paired differences versus refresh1, in percentage points:

| Interval | P1 change [95% CI] | P2 change [95% CI] | Balanced change [95% CI] |
|---:|---:|---:|---:|
| 4 | +1.002 [−0.055,+2.060] | +0.446 [−0.546,+1.438] | +0.724 [−0.001,+1.449] |
| 8 | +0.276 [−0.906,+1.458] | −1.593 [−2.654,−0.531] | −0.658 [−1.453,+0.136] |

**Refresh4 is the promising choice:**29.55% less total evaluation time, with
higher point estimates in both seats. Its balanced strength improvement is
borderline and the nominal paired interval still includes zero. We have not
established a general strength improvement. Refresh8 saves only another1.92min
while showing a P2 loss against the baseline. These remain exploratory results
for one network/opponent, not exploitability measurements or training results.

Neither interval reached the predeclared1.7× local-speed threshold, so the
automatic8192-update follow-up was **not** launched. Research training remains
paused and the finite experiment is complete. A useful next comparison would
be refresh4 at approximately5800–6000 updates, close to the original4096
wall-time cost; this is a proposal, not a queued job.

Evidence: [completed summary and paired intervals](../../data/pbs55_leaf_refresh_round49_20261107.json).
