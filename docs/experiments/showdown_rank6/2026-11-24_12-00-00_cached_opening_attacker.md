# Attacking the frozen opening: cheap backward passes, expensive continuation values

## Purpose and current state

The user requested a stronger attacker, an efficiency review, and an interpretation of the five overnight candidates. C4/H152 scoring was paused at 11:53 UTC, retaining both processes, every cached opening, and all scores. The own-D1 top-up queue remains suspended in memory too. No learning or new continuation-table campaign is running.

**12:27 UTC update:** the finite checks below are complete. C4/H152 was resumed in the same process; its owner will restore the own-D1 queue afterward. The original policy caches were retained throughout. Walltime for a trajectory spanning the pause includes that pause and should not be used as a compute-throughput measurement.

C4/H152 had completed **100 public trajectories per seat**. C4 won **50.965% [49.586%, 52.344%]** as P1 and **49.659% [48.194%, 51.124%]** as P2. Its equal-seat mean was **50.312% [49.306%, 51.318%]**. This does not establish a head-to-head advantage over hybrid152k.

## What the overnight comparisons now support

The following uses the same first **192 public trajectories per seat** for every candidate. Hands are integrated exactly; public actions are sampled, with the existing hybrid rollout control variate. Intervals are nominal 95% sampling intervals, not bounds on the strength of the attacker.

| Candidate | Opening / later expansion budget | P1 wins vs own D1 | P2 wins vs own D1 | D1 gap, pp [95% CI] |
|---|---|---:|---:|---:|
| C1 | 256k / 4k | 49.104% | 48.318% | 2.578 [1.382, 3.774] |
| C2 | Full four ply / 4k | 49.980% | 49.661% | 0.359 [-0.839, 1.557] |
| C3 | 256k / 64k | 48.497% | 48.712% | 2.791 [1.530, 4.053] |
| C4 | Full four ply + 1M edges / 4k | 50.908% | 49.720% | -0.628 [-1.783, 0.527] |
| C5 | 256k, 16 growth stages / 4k | 49.014% | 48.844% | 2.142 [0.602, 3.682] |

Gap is `100% - P1 win rate - P2 win rate`. Negative estimates can arise from a limited attacker and sampling noise; they are not negative true exploitability.

Paired comparisons, positive meaning a smaller gap:

| Change | Estimated gap reduction, pp [95% CI] |
|---|---:|
| C2 over C1: full opening coverage | **2.219 [0.608, 3.830]** |
| C4 over C2: extra million edges | 0.987 [-0.462, 2.436] |
| C3 over C1: more later edges | -0.213 [-1.396, 0.969] |
| C5 over C1: more growth stages | 0.436 [-1.392, 2.264] |

Interpretation:

1. **Complete four-ply opening coverage is the clearest improvement.** This comparison is more persuasive now than the earlier 128-trajectory snapshot. It is still an exploratory comparison among several candidates.
2. C4 is promising, but its extra million edges are not yet demonstrably better than C2. C2 is an important cost/strength reference.
3. C3 has not justified its larger later solves. Those solves also do not update the already-frozen opening's leaf estimates: more suffix work alone does not repair inaccurate opening planning.
4. C5 does not establish that frequent growth is useless. It tests 16 stages with this reach-based selection rule and fixed total edge budget, not a different selection criterion. These candidates use ordinary reach plus a floor, **not deviation-driven growth**.
5. There is no simple convergence toward fewer high-card openings: C1 53.06%, C2 51.29%, C4 69.16%, C5 52.72%. These are exact deal-weighted category probabilities. Strength and category frequency should be assessed separately.

Source: [compact refreshed results](../../data/pbs_five_search_attacker_review_20261124.json). The original experiment and figures remain in [the five-candidate report](2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md).

## The attacker we actually want

Freeze the complete defender, including its committed opening, M, later resolver, and handoff rule. Then:

1. Optimize the attacker's early decisions jointly against that fixed defender.
2. At the chosen frontier, follow a fixed continuation attacker, initially actual receding D1 against the same defender.
3. Score the resulting complete attacker against the real defender on independent evaluation randomness.

This is a **single-player best-response problem**. At attacker information sets, maximize over actions after integrating the defender's hidden hand. At defender information sets, average using its fixed action probabilities. No CFR iterations are needed for the attacker itself.

The maximization must never see the defender's actual cards. The implementation keeps a separate value for each attacker hand and sums out the defender hand **before** the maximum.

### A crucial storage reduction

For fixed defender policy, its realization weight at public history `h` is `r(h,y)` for defender hand `y`. For attacker hand `x`, its opponent posterior is proportional to `deal(x,y) * r(h,y)`.

Earlier attacker action probabilities cancel when conditioning on its own hand and observed history. Therefore, changing the attacker's early strategy does not require changing this posterior or re-estimating a fixed continuation's value at that information set.

We can store a **246-entry counterfactual value vector per frontier**, rather than a 246-by-246 payoff matrix. Each entry sums over defender hands with blockers and defender reach included. One million such float32 vectors is about **0.92 GiB**, versus about **225 GiB** for hand-pair matrices. This saves storage and repeated contractions; obtaining accurate actual-play continuation values remains the difficult work.

### Three different meanings of a leaf value

| Leaf | What it computes | Limitation |
|---|---|---|
| Forced CALL | Exact showdown expectation from the actual posterior | Can forbid useful longer attacks; useful as an exact restricted baseline |
| D1 action-value estimate | Best immediate action, actual defender reply, then assume CALL | It is a shallow estimate, **not** the eventual value of playing receding D1 |
| Actual D1 continuation | Play D1 repeatedly against the actual committed/resolving defender to termination | Requires continuation evaluation; outside the saved opening, target queries can trigger solves |

Using C4's learned M at those leaves would create a surrogate attacker. M is not the payoff of actual D1 versus C4. We should not label such a calculation optimized-start-plus-D1 without actual continuation evaluation.

## First implemented diagnostic: exact attack restricted to the saved opening

This extends the earlier known-opening attack with a GPU implementation for the current deterministic committed policies.

- The attacker may CALL or raise into a saved defender decision.
- Raising into an unknown defender decision is disallowed for this diagnostic.
- If the defender raises to an uncovered attacker decision, the attacker CALLs.
- All covered opening decisions are optimized jointly, including selectively grown branches.

This defines a legal complete attacker. Its exact win rate is a lower bound on what a full best responder could achieve. It deliberately cannot expose weaknesses that require entering unknown defender continuations.

### Efficiency and validation

Implementation: `scripts/pbs_cached_opening_attack.py`.

- Propagate defender hand reach once through the tree.
- Group terminal calculations by latest claim and use matrix multiplications.
- Process public edges in large GPU chunks; sum at defender nodes and maximize at attacker nodes.
- Store pure actions as bytes. No Monte Carlo rollouts, defender re-solves, neural calls, or CFR loops occur in this pass.
- Independent recursive enumeration tests cover both seats, non-symmetric deal/terminal matrices, uniform/grown trees, float32/float64, and histories beyond bit 63. **17 CPU/CUDA tests passed.**

Measured on the existing RTX5090, after loading and indexing C4's **2,072,809 edges / 1,880,771 nodes**:

| Edge chunk | Attack C4 P1 | Attack C4 P2 |
|---:|---:|---:|
| 1,024 | 1.459 s | 1.289 s |
| 4,096 | 0.440 s | 0.500 s |
| 16,384 | 0.234 s | 0.257 s |
| 65,536 | **0.184 s** | **0.197 s** |

Scores agreed across chunk sizes to much better than 0.00001 percentage points. Peak allocated GPU memory was at most 6.33 GiB for this diagnostic. CPU topology preparation was approximately 21 seconds per seat in that run; it is reusable.

A separate startup bottleneck was also found: consuming decompressed policy bytes through Python pipes was slow on this host. Direct native decompression to a scratch file followed by memory mapping loaded and hash-verified both policy arrays plus metadata in **7.17 seconds**, including 0.34 s for P1's array and 4.14 s for P2's array. The existing compressed opening remains unchanged. The scratch arrays use approximately 1.90 GiB.

### Exact restricted scores

| Target | Target win rate against restricted opening BR |
|---|---:|
| C4 P1 | **51.2793%** |
| C4 P2 | **49.7092%** |

There is no sampling CI for this calculation. It is exact for this restricted attacker class, up to floating-point arithmetic. The combined signed proxy is -0.9885 pp, demonstrating that a cheap restricted attack can be too weak to measure exploitability even when its optimization is exact.

## Next bounded check, not a full continuation campaign

After a full-size float64 cross-check, test the optimized opening as **P1 attacker versus C4 P2**, then switch to actual D1 at the frontier, on 32 public trajectories with exact hand integration and the same control variate. This direction can leave the saved opening on an attacker turn, so adding D1 requires no exhaustive table of new defender roots.

This attack's opening was optimized for CALL leaves, not D1 values. Its held-out whole-game score measures the real changed policy; it does not magically make the optimization exact for D1 continuations. The reverse seat is harder: an attacker raise can exit the table on the defender's turn, requiring actual new defender decisions. A cheap CALL shortcut there would hide the main cost.

## Recommended next design

Use the fast backward pass as the inner optimizer. Keep actual receding D1 as the leaf policy, but **do not eagerly fill every possible frontier**. Start with a modest set of reached frontiers and plausible attacking alternatives; collect value vectors there using the real defender, refine the attack, and score it independently. Include both the original D1 and the newly proposed attacker in the comparison so an inaccurate continuation estimate cannot silently replace a stronger existing control.

The next technical measurement is time per *new actual frontier*, separating defender solves, D1 queries, public rollout sampling, and cache reuse. Optimize that service before committing to a large table. Use M or CALL only to prioritize computation or as control-variate baselines, clearly distinguishing estimated priorities from measured continuation payoffs.

No stronger-than-D1 claim follows from the current restricted calculation. What is established is that joint opening optimization itself can be extremely cheap; the remaining question is how much real continuation evaluation is needed to make that optimization useful.

## Completed checks and pilot, 12:24 UTC

The full-size float64 cross-check passed. Against C4 P2, float32 and float64 differed by **0.00000703 percentage points**. Both batch size and precision changes leave the substantive result unchanged.

The finite P1-attacker / C4-P2 pilot completed **32 public trajectories in 84.69 seconds**, excluding initialization. It caused **nine new C4 solves**. Only **eight trajectories** reached the point where D1 replaced the restricted attacker's forced CALL. The opening was optimized for CALL values, then actually played with D1 onward; no new continuation table was built.

The ordinary hybrid-controlled score was **48.001% [44.316%, 51.686%] C4 P2 wins**. Plain D1 on the same first32 public seeds had **50.527% [48.810%, 52.244%]**; the paired estimated improvement in attacker wins was **2.525 pp [-1.680, 6.731]**. This is inconclusive and should not be advertised as a stronger attacker.

### Reusing the exact opening as a variance-reduction baseline

The known restricted attack has C4 P2 winning **49.7092% exactly**. The new attack is identical until its first uncovered attacker decision. Therefore estimate:

`new target win = exact restricted target win + E[reached frontier * (actual suffix target payoff - forced-CALL target payoff)]`.

All games ending before the frontier contribute zero to the difference. This uses the exact expectation of the reference policy; it is not selecting only fast-finishing games or treating unresolved games as zero payoff.

Replayed the **same32 saved trajectories**, without generating any new C4 decisions:

| Estimator | C4 P2 win rate [95% CI] | CI half-width | Additional replay time |
|---|---:|---:|---:|
| Existing whole-game hybrid controls | 48.001% [44.316, 51.686] | 3.685 pp | Already scored |
| Exact opening baseline + hybrid controls in suffix | 47.784% [44.781, 50.786] | 3.002 pp | 188.99 s |
| **Exact opening baseline, no hybrid rollout controls** | **48.718% [46.512, 50.924]** | **2.206 pp** | **6.66 s** |

Every replayed pre-frontier terminal score matched its original record exactly. The best pilot variance was about **2.79 times lower** than the original estimator's, from the same games. Here the auxiliary hybrid suffix controls did not help. Different unbiased estimators have different finite-sample point estimates; this is not a policy change. Eight frontier observations remain too few for a strong conclusion, and choosing the estimator after inspecting this pilot requires independent confirmation.

The next evaluation path should integrate the known opening and its reference value exactly, sample actual D1 continuation differences at the frontier, and avoid spending hybrid-rollout work on the already-known prefix. For a larger follow-up, sample directly from the exact frontier distribution and multiply by its total reach probability; this needs explicit weighting and validation, not unweighted oversampling of interesting roots.

### What has and has not been built

- Built and checked: fast exact restricted-opening BR; native/mapped loading; a finite actual-D1-tail policy test; exact-prefix control replay.
- Not built: a complete opening optimized using accurate actual-D1 continuation values at every frontier.
- Not tested yet: whether the new estimator gives a similarly useful saving on an independent larger sample, or on the reverse attacking seat.
- Preserved: every original opening, all original evaluation scores, and both suspended evaluation processes. Only new scratch files and compact diagnostic artifacts were added.

Reproducibility: `benchmark_pbs_cached_opening_attack.py`, `check_pbs_opening_d1_tail.py`, `replay_pbs_opening_control.py`, and `tests/test_pbs_cached_opening_attack.py`. Compact laptop backup: `artifacts/cached_attacker_results_20261124.tar.gz`.
