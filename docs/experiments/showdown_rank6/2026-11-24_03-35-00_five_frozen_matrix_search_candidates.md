# Five frozen-M search candidates

[Latest results and opening behaviour](#first-results-and-exact-opening-behaviour--24-november-1105-utc).

## Question

Can commitment, broader search, stronger later search, or more frequent tree
growth improve the projected-M policy? We freeze the continuation model and
measure each candidate against its own D1 attacker. There is no new value
learning and no two-level leaf experiment in this queue.

Dashboard: **http://localhost:18813**. Artifacts:
`artifacts/pbs_sog_learning_lab_20261121/five_search_20261124`.

## Candidates

| ID | Opening | Growth passes | Final opening CFR+ updates | Later extra edges |
|---|---|---:|---:|---:|
| C1 | Full 2 ply + 262,144 extra edges | 2 | 4,096 | 4,096 |
| C2 | Uniform full 4 ply | 0 | 4,096 | 4,096 |
| C3 | Same opening as C1; shared saved plan | 2 | 4,096 | 65,536 |
| C4 | Uniform full 4 ply + 1,048,576 extra edges | 2 | 4,096 | 4,096 |
| C5 | Full 2 ply + 262,144 extra edges | 16 | 4,096 | 4,096 |

The extra-edge numbers are budget caps; expansion units can leave small unused
remainders. Every growth pass follows 16 selection updates. C5 gets roughly
16,384 additional edges per stage, carrying unused budget forward. Reach plus
the existing 1% exploration floor selects branches; deviation-guided selection
is a future separate change. Expansions remain two ply for this comparison.

All final openings retain real-action regrets from growth, matching the
existing 256k construction. Averaging restarts when topology changes; only the
final fixed-tree phase contributes to the played opening average. Frontier
CALL/M regrets are initialized afresh at each expansion, as in the reference.
Thus C5 changes the allocation schedule and receives 256 selection updates
instead of 32, while keeping the same final 4,096-update budget.

Later solves retain the existing recipe: 512 CFR+ updates, two growth passes,
and full terminal solving when at most ten higher claims remain. No hand
compression is introduced.

## Execution and root gadget

Every candidate plays the deterministic, realization-weighted average rows of
its saved local tree until it needs a decision outside that tree. It does not
re-solve its second decision if that decision is already covered.

At the first uncovered decision, the new solve is anchored immediately after
our preceding action, before the opponent's observed reply. The previous plan
supplies our hand weights and the opponent's per-hand counterfactual BR bound.
This retains the existing gadget and sibling-reply reuse. The new tree then
also remains in force until its frontier. The gadget bounds refer to the
frozen surrogate game; this is not a full-game exploitability guarantee.

This differs from the interrupted CALL/M block experiment, which sampled
private CFR iterates and had no gadget. It also differs from the historical
256k SoG policy, which re-solved at each subsequent own decision. C1 is the
matched commitment test against that historical policy.

## Frozen continuation

Source: `matrix_fit_review_20261122/projected_payoff.pt`: the cycle-21 matrix
after 4,000 projected fitting updates. Leaves explicitly choose exact CALL or
the bounded learned M payoff. The matrix is frozen; range contractions and
leaf action regrets update during CFR+. Neither player's actual hidden hand
nor a scoring posterior is supplied to search.

## Evaluation schedule

1. Build and verify the opening, then score **64 fresh public trajectories per
   seat** for C1 through C5 in order.
2. Revisit C1 through C5 at 128 per seat, then 192, 256, and so on indefinitely.
3. Retain all previous samples. Each new trajectory has a deterministic unique
   seed. Report each seat's win rate and `100% - P1 win% - P2 win%`, with 95% CIs.

The D1 attacker queries the actual deterministic average policy, including
committed later rows. It considers CALL and all legal raises, the target's
next response, and the usual call horizon. There is no hidden-iterate particle
approximation in this experiment. This remains a restricted D1 attacker, not
an exact full-game best response.

Scoring integrates the compatible private-hand joint distribution exactly
and samples public actions. Existing 256-rollout hybrid control variates use
a fixed coefficient of one. Hybrid supplies only the control, not search
values or attacker actions. CIs concern sampling error; successive dashboard
looks are nominal intervals, not anytime-valid stopping guarantees.

## Efficiency and persistence

- Opening plans retain all played rows and only the guard summaries required
  at possible handoffs. Float32 arrays are compressed losslessly and checked
  against SHA256 and a tensor-equality round trip.
- C1 and C3 share one opening. Completed opening plans are loaded on restart;
  top-up evaluations do not recompute openings.
- One compressed rolling construction checkpoint saves progress every 1,024
  final updates. Final plans have separate durable caches.
- The process retains later solve and attacker caches across evaluation passes.
- Growth selection computes average reach only: previous code also computed
  two value and BR backups which it discarded.
- Regret transfer uses bulk CPU topology indexing and bounded GPU copies,
  avoiding millions of individual GPU scalar reads during growth.
- Export frees training regrets before backing up each BR head separately.
  This reduces peak memory for the two-million-edge candidate.
- Records/results are atomic and indexed; a restart extends completed samples.
  No existing experiment artifacts are deleted by this task.

## Handoff and validation log

### 24 November 03:35–03:39 UTC

The previous own-D1 evaluator and its supervisor were retired at the user's
request. Its opening checkpoint, particle bank, trajectory states and scores
remain intact. The preserved learner was allowed to finish its in-progress
cycle and atomically save its model, replay and optimizer. Its new 418 MB
resumable checkpoint was verified by the boundary watcher, then the process
was stopped. GPU memory returned to 1 MiB used. Disk free was approximately
12 GiB; the new plans use compressed storage instead of deleting old results.

Initial local checks passed for compact-plan parity, commitment, gadget
handoff, regret-transfer parity, lossless round trips, and exact construction
checkpoint resume. GPU recipe tests and real-size memory/storage checks are
recorded below when completed.

### 24 November: numerical tolerance and disk review

The first real-size smoke passed C1-C3 but C4 exceeded GPU memory. A
lower-memory implementation was added; its first GPU validation stopped on
bitwise comparisons with differences around 1e-15. At the user's request,
solver numerical parity now permits rtol=1e-12, atol=1e-12 for float64
and rtol=1e-6, atol=1e-7 for float32. Storage round trips and exact-copy
checks remain bitwise. All 16 tests in test_pbs_five_search.py then passed
on the VM. This does not yet establish that the revised full-size C4 fits.

Read-only disk inspection found 9.4 GiB free. Potential savings, not deleted:

| Artifact group | GiB | Consequence |
| --- | ---: | --- |
| Two old matrix-block D1 smoke folders | 17.26 | Lose test-only openings and particle caches |
| Old matrix-block fixed-opponent smoke folder | 4.87 | Lose test-only opening |
| Current five-candidate smoke plans | 1.71 | Rebuild these validation-only plans |
| Old 2v5 meta continuation columns | 7.89 | Cannot resume those solves without rebuilding columns; preserve playable exports |
| Three Nov 8-9 neural resumable checkpoints | 2.36 | Lose exact training resume for these older runs; preserve their policy exports/results |

The 21 GiB production CALL/M own-D1 folder includes expensive opening work,
eight particles and trajectory states; retain it for now. No artifacts were
deleted, and no production or size-test queue was launched during this review.

### Authorized cleanup completed

User approved the 23.8 GiB smoke-cache subtotal and disposal of the abandoned
CALL/M evaluation's expensive opening. Removed those caches plus its opening
checkpoint and eight particle files: 43.72 GiB reclaimed, 53.11 GiB free.
All 352 retained files were SHA256-verified before and after deletion.
The 84 scored records and 183 terminal outcomes overlap; the latter include
opening-only completed games. All trajectory states remain, and a compact
JSON export of terminal outcomes was added. These selectively completed games
must not be pooled into an unconditional win-rate estimate.
Results were also copied to the laptop as
`artifacts/call_m_results_retained_20261124.tar.gz` (40,230 bytes).
SHA256: `74bc40a8e3b9569884acf7c9d9f5cd4638e49741bf9eae2ff2c05dc7e82b1538`.

### Full-size smoke checks (24 November 04:18 onward)

C5 passed its actual 16-stage growth schedule, eight final CFR+ updates,
finite-policy check and bitwise compressed save/reload. Final tree: 264,695
edges. Construction through final updates took 72.4 seconds; solve peak GPU
allocation was 4.465 GiB. Saved array payload was 284,299,758 bytes (metadata
additional). Export/verification finished at 04:21:25 UTC. This is a resource
and execution check, not a playing-strength evaluation.

C4's revised engine passed enlarged-tree CFR updates but then exhausted memory
in reach-based growth selection while CUDA graph temporary pools remained
allocated. The runner now closes the finished graph before selection and
stages the old large tree's regret arrays on CPU while constructing the next
tree. Search budgets, formulas and retained regret values are unchanged.
A fresh correctness suite and full-size C4 retry follow this fix.

The retry passed all 16 correctness tests and cleared growth selection, but
C4 still failed at its final enlarged tree during frontier regret arithmetic:
`advantage = delta - (delta * choice_p).sum(...)`. CUDA needed another
1.55 GiB with only 1.36 GiB free (28.41 GiB allocated, about 30 GiB total
process use). Thus C4 is NOT validated or production-ready; its saved-plan
round trip was not reached. A likely next memory optimization is chunking the
pointwise frontier regret calculations while preserving full-tree backups.
No edge budget or precision was reduced. C5 passed; no production queue was
started, and the GPU is idle after these finite smoke checks.

### C4 memory fix and successful full-size test (04:38 UTC)

Frontier averaging/regret matching and internal averaging/advantage/clipping
now operate in 8,192-row chunks. The original full sum reductions are retained;
per-parent maximum reductions may be chunked without changing their result.
Tiny chunk boundaries are explicitly exercised in numerical parity tests.
All 16 existing tests passed after these changes.

CUDA graph capture still needed too much additional private-pool memory on
the largest tree, so trees with at least two million edges use eager CUDA.
Smaller trees retain CUDA graphs. This changes execution, not the search
budget, precision or CFR+ formulas. A direct graph/eager parity test was added.

C4 then PASSED: 2,072,809 edges, 1,048,574 added edges, both growth stages,
eight final updates, finite policy and bitwise lossless save/reload. Solve peak
allocated memory: 28.293 GiB. Final updates: 0.592/second; extrapolating gives
about 115 minutes for 4,096 updates, excluding checkpoint/export overhead.
Construction through eight updates took 94.7 seconds; export and verified
save added about 44 seconds. Array payload: 1,493,689,972 bytes (metadata extra).
The smoke cache was removed by the test after verification. Production has
not been launched. Log: `five_search_20261124/c4_large_eager_smoke.log`.

Final validation: all **17 tests passed**, including graph/eager numerical
agreement and chunk-boundary checks.

### Overnight launch — 24 November 05:16 UTC

Supervisor 298944 launched production worker 299034 after the final validation
suite passed. C1 reached 1,024/4,096 opening updates at roughly 14 updates/s,
and wrote its rolling construction checkpoint (761 MiB). All five full-size
smoke checks have passed. Queue order and sample budgets are as above, with
no deadline; each new pass adds 64 public trajectories per seat per candidate.

Dashboard http://localhost:18813 now highlights the active candidate, shows
opening growth/CFR updates, current edge count, measured update throughput
and estimated minutes of remaining opening updates. It shows all five result
rows even before scores arrive, with separate P1/P2 curves and numeric 95%
intervals. Curves measure increasing evaluation precision, not learning.
Historical diagnostic tables remain. Browser checks passed for desktop/mobile,
five rows, labeled axes, zoom operations and absence of JavaScript errors.
Evidence: `artifacts/five_search_dashboard_check/result.json` on laptop.

## First results and exact opening behaviour — 24 November 11:05 UTC

The queue remains running. This read-only analysis used cached opening strategies and completed score records; it did not run new games or pause evaluation. The strongest descriptive pattern is the low own-D1 gaps of C2 and C4. **The paired comparisons still include zero**, so their advantage and the value of C4's additional million edges are not yet settled.

![Opening choices, claim probabilities, matched scores, and earlier edge budgets](../../figures/pbs_five_search_20261124.png)

### Scores on equal-sized samples

For an equal-sample comparison, every row below uses the same first **128 public trajectories per seat**. All compatible hand pairs are integrated within each trajectory. These are scores against each policy's own D1, not head-to-head matches. Brackets are nominal 95% CIs.

| Candidate | P1 win against own D1 | P2 win against own D1 | D1 gap (pp) |
|---|---:|---:|---:|
| C1 | 49.233% [48.119, 50.347] | 48.803% [47.884, 49.722] | 1.964 [0.520, 3.408] |
| C2 | 50.126% [49.017, 51.236] | 49.644% [48.745, 50.543] | 0.230 [-1.199, 1.658] |
| C3 | 48.617% [47.473, 49.760] | 49.145% [48.208, 50.081] | 2.239 [0.760, 3.717] |
| C4 | 50.269% [49.053, 51.485] | 49.786% [48.946, 50.625] | -0.054 [-1.532, 1.423] |
| C5 | 48.707% [47.165, 50.249] | 48.697% [47.702, 49.693] | 2.596 [0.760, 4.431] |

Gap is `100 - P1 win% - P2 win%`. A negative estimate does not demonstrate equilibrium or negative exploitability: D1 is restricted and these scores have sampling uncertainty. The displayed CIs do not bound the gap to an exact best response.

### Paired differences

We pair each seat and trajectory index using the shared random seeds, and estimate uncertainty from the per-trajectory differences. Actions can diverge between candidates, so shared seeds only partly reduce variance. Positive values below mean a smaller D1 gap. These are exploratory, pointwise intervals across several comparisons.

| Change | Estimated gap reduction (pp) | 95% CI |
|---|---:|---:|
| C2 minus C1 | +1.734 | [-0.262, 3.730] |
| C4 minus C2 | +0.284 | [-1.495, 2.063] |
| C3 minus C1 | -0.275 | [-1.530, 0.981] |
| C5 minus C1 | -0.632 | [-2.833, 1.569] |

- **C2 versus C1:** broader opening coverage is the leading useful change, with an estimated 1.73 pp reduction. More precision is needed; its paired interval crosses zero.
- **C4 versus C2:** no clear extra strength yet from another million edges. Both currently look promising; C4 is not established as better.
- **C3 versus C1:** sixteen times the later expansion budget has not produced a clear gain. It took 49.5 versus 22.6 minutes to score the matched 128/seat batch, excluding the shared opening. More late compute alone is not yet paying off.
- **C5 versus C1:** more frequent growth is not an established improvement. It changes the selected tree substantially, but the current scores do not favor it.
- **Commitment:** C1 is not clearly better than the historical re-solving 256k policy (1.884 pp [1.012, 2.756], 512/seat). The old and new sample sets differ, so this is not a paired estimate.

### Exact opening probabilities

These are **P1's first-move probabilities**, integrating all 246 rank-count hands with `product(comb(4, count)) / comb(24, 5)`. They use the saved realization-weighted average policy, not the last CFR iterate and not sampled games. No sampling CIs are needed. C1 and C3 were verified identical, element by element.

| Candidate | High card | Pair | Two pair | Trips | Full house | Quads |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 53.0600% | 46.7725% | 0.0025% | 0.0016% | 0.0000% | 0.1634% |
| C2 | 51.2919% | 48.5492% | 0.0153% | 0.0023% | 0.0003% | 0.1410% |
| C3 | 53.0600% | 46.7725% | 0.0025% | 0.0016% | 0.0000% | 0.1634% |
| C4 | 69.1563% | 30.6941% | 0.0053% | 0.0005% | 0.0000% | 0.1437% |
| C5 | 52.7188% | 47.1295% | 0.0012% | 0.0002% | 0.0000% | 0.1503% |

**The category percentages conceal large changes within categories.** C1 and C5 have almost identical high-card shares, but C5 opens `4 high` 25.78% of the time versus 6.36% for C1. C2 opens `6 high` 40.70% versus C1's 27.28%. C4 shifts another 17.86 pp from pairs into high cards relative to C2, including **13.00% `1 high`** (C2: 1.95%).

| Candidate | Six high | Pair of sixes | Conditional action entropy (bits) |
|---|---:|---:|---:|
| C1 | 27.277% | 14.439% | 2.763 |
| C2 | 40.704% | 18.806% | 2.275 |
| C3 | 27.277% | 14.439% | 2.763 |
| C4 | 44.892% | 23.919% | 2.030 |
| C5 | 20.703% | 17.922% | 2.475 |

Entropy is averaged over private hands. Lower entropy here means more concentrated decisions; it does not establish a better or more converged policy.

Deal-weighted total variation between opening action distributions, computed separately for each hand:

| Comparison | Action probability mass moved |
|---|---:|
| C1 vs C3 | 0.00% |
| C1 vs C2 | 21.13% |
| C2 vs C4 | 27.98% |
| C1 vs C5 | 26.52% |

### Are the openings converging with more edges?

**Not demonstrably.** Earlier projected-M openings used high cards 0.31% at 4k added edges, 89.45% at 64k, and 53.06% at 256k. The full-four-ply opening uses 51.29%, but adding another million edges moves it to 69.16%. C2 and C4 still differ by 27.98% in hand-conditional action mass. All five final opening averages use 4,096 updates; these differences come from different trees and growth schedules, not simply extra updates to the same game.

Our earlier impression that fewer high-card openings necessarily signalled progress is not supported here. A plausible explanation is that deeper trees change the value of staying in a lower claim versus jumping directly to a pair. That is a hypothesis, not a causal conclusion from this comparison. Equilibrium policies can also differ in behaviour, so opening instability alone does not prove distance from equilibrium.

### Latest scores at the analysis snapshot

The live queue is topping up candidates in sequence; unequal sample counts explain small differences from the matched table above. This snapshot is read across files while the queue runs, so adjacent seats may differ by one completed record.

| Candidate | N P1 / P2 | P1 win | P2 win | D1 gap (pp), 95% CI |
|---|---:|---:|---:|---:|
| C1 | 192 / 192 | 49.104% [48.171, 50.036] | 48.318% [47.569, 49.067] | 2.578 [1.382, 3.774] |
| C2 | 192 / 192 | 49.980% [49.058, 50.901] | 49.661% [48.895, 50.426] | 0.359 [-0.839, 1.557] |
| C3 | 192 / 191 | 48.497% [47.550, 49.445] | 48.702% [47.865, 49.539] | 2.801 [1.537, 4.065] |
| C4 | 129 / 129 | 50.389% [49.160, 51.619] | 49.796% [48.963, 50.630] | -0.186 [-1.671, 1.299] |
| C5 | 128 / 128 | 48.707% [47.165, 50.249] | 48.697% [47.702, 49.693] | 2.596 [0.760, 4.431] |

Next useful evidence is more of the already-running evaluation, particularly C2 versus C4 and C1 versus C2. There is no reason to rebuild openings or begin another large training run to obtain this. Lower D1 gaps here do not by themselves establish superiority to hybrid under a stronger attacker.

Reproducibility: `scripts/analyze_pbs_five_search.py` reads only CPU metadata, the small compressed prefix containing root policies, historical saved summaries, and completed score records. `scripts/report_pbs_five_search.py` generates this report and figure. Compact data: [analysis JSON](../../data/pbs_five_search_20261124.json). Full per-hand opening rows remain cached on the VM; neither solver nor scorer code changed.

## Opening evolution, C4 versus hybrid, and stronger attacks — 24 November

### What opening history was actually retained?

The five current production builds recorded update counts and speed, but **not intermediate opening action probabilities**. Rolling construction checkpoints were superseded by verified final policies. The final policy cannot reconstruct its intermediate averages. In particular, we have no genuine C2/C4/C5 behaviour-over-updates curves; rebuilding C4 merely to obtain one would repeat about two hours of search.

The earlier opening study did retain exact deal-weighted averages at 128, 256, 1,024 and 4,096 updates. Its 256k recipe's final opening matches C1's extracted marginal. These historical traces are informative, but are not new recordings of the current five builds.

![Historical opening behaviour over CFR+ updates](../../figures/pbs_saved_opening_curves_20261124.png)

| Final-tree updates | Earlier 4k: high card | Earlier 64k: high card | Earlier 256k: high card | Earlier 256k: six high alone |
|---:|---:|---:|---:|---:|
| 128 | 19.95% | 47.73% | 51.50% | 12.07% |
| 256 | 16.80% | 52.24% | 53.76% | 12.58% |
| 1,024 | 5.00% | 73.31% | 55.89% | 14.67% |
| 4,096 | 0.31% | 89.45% | 53.06% | 27.28% |

The 256k category totals look fairly stable while the choice of rank changes substantially. A future build should record the 69 marginal action probabilities, category totals and preferably all 246 opening hand rows at regular updates. Those rows are only about 66 KiB per checkpoint in float32. Logging them does not require a full-policy checkpoint or new evaluation games. The running frozen five-policy experiment is not modified to retrofit these missing traces.

### Requested C4 versus hybrid152k matches

Runner: `scripts/run_pbs_c4_hybrid.py`. Output: `five_search_20261124/c4_vs_hybrid152/`.

- Opponent is the published **152,000-update hybrid average policy**, the canonical latest hybrid reference in the pairwise panel. It is not a 154k policy or the separate 152,517-update resumable state. File hashes are saved in the match manifest.
- C4 uses its existing 4,096-update, 2,072,809-edge opening; no opening is rebuilt. It retains the same commitment rule, frozen projected M and 512-update / 4k-expansion later solves used in own-D1 scoring.
- Target: **512 public trajectories per seat**, alternating seats and saving each completed score atomically. All compatible private hands are integrated; public actions are sampled. H152 rollout controls use 256 rollouts and a fixed coefficient of one. Raw and controlled scores are both retained.
- Report C4's win rate separately as P1 and P2, with 95% CIs, plus their equal-seat average. A 50% equal-seat average is the balanced head-to-head reference. This is not an exploitability estimate.
- The existing D1 worker is temporarily suspended in memory, preserving its openings and caches. A finite owner resumes it automatically on completion or scorer failure. This avoids running both evaluations competitively on the GPU.
- The dashboard has a separate fixed-opponent panel; these results are not mixed into the own-D1 table.

Launch check at 11:36 UTC: owner303093/scorer303094 produced the first saved trajectory in both seats. The first loader was progressing at only a few MB/s through Python zstandard. A native `zstd -dc` path in the new match runner loaded all arrays with their original SHA256 checks (about 58 seconds including the first-process overhead), preserving every float and leaving the frozen five-search modules unchanged. The initial loading attempt was retired, and its owner correctly restored the original D1 worker before the replacement match owner suspended it. No policy or scored progress was deleted. Fixed-match scores are still too preliminary to interpret at this launch check.

### Proposed stronger attacker: optimize the opening, then follow D1

This is a useful next test, not yet launched. Freeze the actual C4 policy. At every attacker information set inside the opening, choose the action with greatest expected value after integrating the defender's compatible hand distribution. The resulting attacker can be pure: one action per own hand and public history. It must not condition that action on the defender's private hand. At the chosen frontier, switch to a frozen D1(C4) policy.

Because the defender is fixed, the opening optimization is a **backward best-response pass**, not another two-player CFR solve. C4's played average is deterministic, so there is no hidden-iterate sampling ambiguity here. Retain the ordinary D1 early strategy as an available baseline; with exact actual-continuation values, optimization over a class containing it cannot do worse against the target. Sampling noise and incomplete search remove that practical guarantee, so score both attackers on independent games.

The expensive part is the frontier. C4's stored M values describe its surrogate CALL/M leaf game. They are **not** the values of playing D1 against C4's actual later resolving policy. Reusing M gives a cheap candidate attacker and can expose weaknesses, but is not an exact optimized-opening-plus-D1 measurement. Accurate frontier estimates require actual-continuation evaluation, caching, and likely concentrating initial work on reached branches. Those estimates are reusable for repeated optimization against this same frozen target, but not automatically for another candidate.

Recommended progression: first optimize the attacker's two opening decisions against C4, retain the frozen D1 suffix, and evaluate the resulting attacker separately from plain D1. Start with a finite, measured frontier budget rather than immediately rebuilding a complete million-history continuation table. Any branch selection and noisy action selection must be separated from the held-out score stream. H152 and head-to-head matches remain useful controls; beating H152 and resisting its own D1 answer different questions.

### 24 November: updated 192-trajectory comparison and attacker investigation

See [the cached-opening attacker report](2026-11-24_12-00-00_cached_opening_attacker.md) for the refreshed matched192/seat results, exact restricted BR, GPU timings, actual-D1-tail pilot, and an exact-opening control variate. C2 over C1 now gives a paired gap reduction of **2.219 pp [0.608, 3.830]**; C4 over C2 remains inconclusive at **0.987 pp [-0.462, 2.436]**. C4's signed own-D1 gap is **-0.628 pp [-1.783, 0.527]**, which is not a certificate of equilibrium.

C4/H152 was temporarily paused at100 trajectories per seat for this requested investigation. Its equal-seat mean was **50.312% [49.306%, 51.318%]**. Every opening and scored game was retained. The new GPU restricted-opening backward pass takes about **0.2 seconds per attacking seat**, excluding reusable loading/indexing. Actual continuation values remain the substantive cost. The32-trajectory D1-tail pilot is inconclusive; it does not establish a stronger attacker.
