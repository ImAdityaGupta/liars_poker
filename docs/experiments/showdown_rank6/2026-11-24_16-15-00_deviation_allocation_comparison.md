# 256k opening allocation: ordinary reach versus unilateral responses

## Question and matched candidates

Does spending opening expansion edges on unilateral-response paths improve
the policy, compared with ordinary self-play reach? Frozen M is unchanged.

| Candidate | Allocation | Cost ranking |
|---|---|---|
| C5 (saved control) | Ordinary reach | None |
| Deviation | 50% ordinary / 25% P1 response / 25% P2 response | None |
| Deviation + cost | Same 50/25/25 edge quotas | Reach divided by square root of added edges |

All start with the full two-ply tree and add at most 262,144 edges, in 16
growth stages with 16 selection updates each. Each expansion adds two full
plies, up to total depth eight. Existing action regrets transfer across growth;
averaging restarts. Final solve: 4,096 CFR+ updates. Later play is unchanged:
512 updates, 4,096 extra edges, commitment through covered decisions, then the
existing reference-policy root gadget. This study changes **opening allocation
only**. Full private-hand support and exact CALL/M leaf choices are retained.

C5 is not rebuilt. Its historical intermediate policies were not recorded by
the original runner; display its saved final opening as a point, not a fabricated
convergence curve. Its existing own-D1 samples are reused.

## Unilateral-response selection

Compute three frontier probability distributions: current average pair,
P1 best response against fixed average P2, and fixed average P1 against P2
best response. Responses integrate opponent hidden hands before maximizing.
Exactly tied maximizing actions are split for selection coverage. They are
best responses inside the current approximate game, not whole-game attackers.
When the responding player acts at a leaf, it also maximizes between CALL and
M. The nonresponding player's leaf policy remains its accumulated average.

Quotas refer to **added edges**, not numbers of positions. Positions selected
by an earlier quota are excluded from later ones; unused quotas are pooled and
filled by the 50/25/25 weighted score. Positive-cost eligibility prevents division
by zero. The uniform additive 1% floor is omitted in the new candidates. It
did not change positive-score rankings in C5, although it could fill leftover
budget with zero-reach positions; this is a small remaining control difference.

## Opening behavior during the solve

At updates **0, 128, 256, ..., 4,096** on the final fixed tree, retain:

- All 69 claim probabilities, integrated over the physical private-hand deal
  distribution; category totals for high card, pair, two pair, trips, full house
  and quads.
- Conditional action entropy averaged over private hands.
- Both the **linear realization-weighted average policy** (the played policy)
  and the instantaneous current strategy, clearly separated.
- Compressed per-hand root rows, enabling later rank-specific analysis without
  repeating search or sampling games.

Log growth-stage root rows separately after each 16-update selection solve.
Do not join those resetting averages to the final fixed-tree curve. Update zero
has an empty average accumulator and its documented uniform fallback; the
current strategy at that point can already reflect transferred regrets.

These opening percentages are exact weighted summaries, not sampled win rates,
and need no confidence intervals. Telemetry reads only the small root rows;
it does not export a full policy or run games at each checkpoint.

## Evaluation and scheduling

The user cancelled the remaining C4/C2 optimized-opening attacker evaluation.
Its completed scores remain saved, and it will not be resumed. The older
C4/hybrid152k and five-candidate evaluations stay paused in memory during this
study. Run correctness tests and two full-budget topology smoke
checks (eight final updates), then:

1. Build Deviation, score 64 trajectories per seat against its own D1.
2. Build Deviation + cost, score 64 per seat.
3. Revisit both at 128 and then 192 per seat, reusing saved plans and all samples.
4. Resume the previous evaluation queue.

Scoring uses the original five-candidate scorer, control variates and seed
schedule. Each public trajectory integrates compatible hand pairs. Report both
seat win rates and `100 - P1 win% - P2 win%` with sampling 95% CIs. Candidate
differences can use paired records; selecting a winner still needs uncertainty
to be considered. No intermediate behavior snapshot triggers costly evaluation.

## Correctness and efficiency gates

- Independent scalar hand-aware recursion checks each unilateral response's
  counterfactual values for both seats and both frontier actors.
- Verify opponent strategy remains frozen, reach mass is normalized, selection
  reads do not mutate regrets/averages, quotas deduplicate and honor edge budgets.
- Verify root-only telemetry matches the full average, uses physical hand
  weights, and leaves solver tensors unchanged.
- Run CPU/CUDA checks and existing commitment/checkpoint/serialization gates.
- Full-size smokes build both 16-stage 256k topologies and verify saved strategy
  arrays reload identically. Record selection time, final solve rate and storage.
- Frozen old solver files are not edited; new runner imports their arithmetic.
  Rolling construction checkpoints and atomic score records allow resumption.

Dashboard: **http://localhost:18813**, new allocation section above the attacker
panel. Historical results remain visible. Category selector, current-iterate
overlay, entropy plot, exact final-update x axes, and numerical own-D1 CIs.

## Files

- `scripts/pbs_deviation_allocation.py`: response reach, quota selection, root summaries.
- `scripts/run_pbs_deviation_allocation.py`: construction, telemetry and evaluation.
- `scripts/queue_pbs_deviation_allocation.py`: completion gate and preserved-job resume.
- `tests/test_pbs_deviation_allocation.py`: independent response and instrumentation checks.
- Artifacts: `pbs_sog_learning_lab_20261121/deviation_allocation_20261124`.
- [C4 allocation audit](2026-11-24_15-56-00_c4_edge_allocation_audit.md).

## Results and execution log

16:24 UTC: cancelled C2/C4 owner and its final worker. Preserved 512 scored
continuations each for C4/P1, C4/P2, C2/P1, and 322 for C2/P2. No artifacts
deleted. Local allocation checks: five CPU tests passed; two CUDA tests await
the GPU. Full-size smokes and production launch follow those checks.

16:31 UTC: **production launched** on VM61054688 (RTX5090). Owner309360,
worker309646; first candidate's growth is advancing. All **24 CPU/CUDA tests
passed**. The independently recomputed GPU average allows float64 rounding
at `rtol=1e-13, atol=1e-14`; solver-state mutation checks remain bitwise.

| Full-budget smoke | Final edges | Grow + eight final updates | Allocation calculations across 16 stages | Exact strategy save/reload |
|---|---:|---:|---:|---|
| Deviation | 264,696 | 85.46 s | 9.54 s | Passed |
| Deviation + square-root cost | 264,696 | 84.17 s | 9.47 s | Passed |

These timings exclude final policy export; they are not timings for the full
4,096-update solves. Both trees have frontier depths 2, 4, 6 and 8. No playing
strength conclusion follows from these eight-update smoke policies.

The browser check passed: new category/current-iterate controls, axis labels,
zoom, three comparison rows and all nine historical result rows. GPU utilization
was 99% during construction. About 44 GiB remained free before the small new
artifacts. Old C4/hybrid and original five-policy evaluators remain suspended
in memory; the cancelled optimized attacker is never resumed. The finite new
study restores the older evaluations after reaching 192 trajectories per seat
for each new candidate.
