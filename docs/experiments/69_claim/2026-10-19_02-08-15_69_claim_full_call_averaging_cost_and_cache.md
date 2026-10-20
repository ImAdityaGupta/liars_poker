# 69 claims: cost of exact CALL averaging with a shallow cache

**Status: frozen-checkpoint cost pilot completed, 19 October 2026.** The active trainer was paused at a resumable checkpoint; no policy was trained for this study. The question is whether we can average CALL over **all compatible opponent hand types at every traverser CALL decision**, while caching only shallow policy likelihoods. A later matched training fork would be needed to establish policy benefit.

## What is being averaged

At a traverser's information set, CALL ends the game. Its conditional value is the terminal payoff averaged over the opponent's possible hands, with weights proportional to the blocker-adjusted deal prior times the current regret policy's likelihood of the opponent actions already observed in the public history. There are 126 rank-multiset hand types in this game. We must include every compatible type for the **exact** version. The current sampled-hand CALL payoff is already exact conditional on the dealt opponent hand; the new computation removes variance from *which hand was dealt*. The Q opponent-action baseline already handles CALL exactly conditional on that hand, so this is an incremental variance-reduction test, not a missing-terminal-payoff fix.

“Full” here means all traverser CALL opportunities, not only the first. A second, distinct proposal would analytically integrate the opponent's probability-weighted CALL branch instead of sampling whether they call. Do not combine that change with this test: it changes the opponent-node estimator and could obscure the cost and benefit of hand averaging. Preserve the existing opponent-action sampling and Q correction. Measure both players separately because their first traverser CALL decisions occur at different public depths.

## What the existing implementation tells us

`liars_poker/algo/neural_cfr_plus_gpu.py` already has `call_averaging`: it carries a 126-hand posterior through traversal, scores all hands under the current regret network after observed opponent actions, and replaces traverser CALL payoff with the posterior expectation. It is a correctness reference, **not** a suitable 69-claim production path as written: it rejects `traversal_streaming` (although the active S8X2 run uses nonstreamed traversal); `_opponent_action_likelihoods` chunks by 4,096 *frontier rows* before expanding each row over all hand types; and it recomputes the posterior along many repeated histories. One such chunk could create 516,096 network input rows. Existing 30-claim full averaging took roughly 18 s rather than 0.9 s per 512-root iteration with only 35 hand types. That is a warning, not a 69-claim runtime prediction.

The regret network returns the whole 70-action vector **for one hand and one public history**. The O4 strategy network also returns an action vector, but it is the *average* policy, not the current policy generating these traversals; substituting it would change the posterior. A cached network call can retain just the action probabilities needed to update likelihoods; storing full vectors is useful only when several different observed actions share the same shallow history.

## Minimal cache design

1. **Static across iterations:** the 126 hand types, blocker-adjusted prior indexed by traverser hand, and CALL truth/payoff lookup indexed by both hands and last claim. No neural inference is involved.
2. **Current policy, shallow public histories only:** a bounded cache of regret-matched opponent action probabilities indexed by player and public history. Freeze and invalidate it with each current-policy update. Its entries are independent of the traverser's private hand; blocker adjustment is applied separately per root. A complete two-claim table would have at most 2,346 public histories times 126 hands. At 70 FP32 action probabilities per entry, that is roughly 83 MB before indexing overhead, but building every entry needlessly may be expensive. Populate on demand and cap memory.
3. **Deeper histories:** no persistent policy cache initially. Within each traversal chunk, group duplicate public histories and batch their hand-conditioned inference. If hits are rare, discard the results after the chunk. Retain each active root's posterior or likelihood state only as long as its path needs it; account for its 126-float footprint and any copying on own-action expansion. Deep histories with identical public claims but different traverser hands can reuse policy likelihoods, **not** posterior weights.

This is deliberately not a cache of all game states, all opponent hands at all depths, or an O4-policy cache. It can still be expensive: minimal caching saves repeated inference but does not eliminate the all-hand work at distinct deep histories.

## Batching and feasibility measurements

Run on a frozen 69-claim checkpoint on the **same 5090** as the current trainer, after pausing training. Do not transfer a multi-GB checkpoint to a second VM merely to time kernels. Start with a small fixed set of root deals and random seeds; use paired roots for all modes. Include both traverser seats. Stop at the first reproducible OOM rather than letting a benchmark retry blindly.

Compare:

| Mode | Purpose |
| --- | --- |
| Current sampled CALL | Runtime and target baseline |
| Exact first traverser CALL only | Maintain posterior through the first opponent continuation, average at the traverser's first CALL, then revert to sampled hands; leave opponent CALL terminal values conditional on the dealt hand |
| Exact every traverser CALL, shallow cache | Main feasibility candidate |
| Exact every traverser CALL, no policy cache | Quantify what caching actually saves on the same roots |

For the exact modes, cap batches by **expanded network-input rows**, not frontier rows. Sweep safe caps such as 4,096, 8,192, and 16,384 input rows, with larger caps only if peak memory allows. Combine hand queries from several histories into a batch and measure throughput; do not assume that either 126 isolated queries or a 516k-row tensor uses the GPU well. Measure whole-traversal time as well as network-only time, because history grouping, posterior normalization, device allocations, and depth-by-depth synchronization may dominate. Warm up before timing.

Log per mode and seat: physical roots; visited CALL nodes by depth; unique public histories and cache hit rate by depth; all-hand network input rows; number and size of actual inference calls; posterior bytes and peak allocated/reserved VRAM; inference, posterior-update, cache-build, traversal, and total seconds; regret rows and sampled own-claim edges. Report overhead per root and per produced regret row, not just per iteration. Existing traversal uses about 24 GiB of a 32 GiB 5090 in recent large-root runs, so a cache that looks small in isolation can still cause OOM when combined with the live frontier. Profile first on small root batches and then at the production batch size.

## Correctness and interpretation

On captured small histories, compare the new posterior and CALL values against independent enumeration of all compatible hands and against the existing nonstreamed `call_averaging` path where feasible. Check blocker zeros, zero-likelihood histories, both seat signs, deterministic CALL values, and posterior normalization. With identical frozen policies and roots, CALL targets should agree with enumeration; sampled and averaged targets need not agree on any one root. Compare empirical target variance over independent root deals and, more importantly, how much averaging changes the **clipped regret targets or regret-matched action probabilities** at visited infosets. Include paired uncertainty. A low CALL-value variance alone does not establish a better trained policy.

Possible outcomes:

- **Small overhead and material target change:** run a matched-time training fork against the sampled-CALL recipe, evaluating the same O4 policy metric.
- **Large overhead mainly at deep histories, little target change there:** consider shallow-only exact averaging; this test will have located a principled cutoff rather than assumed one.
- **Large overhead even with a shallow cache:** keep sampled hands unless a cheaper posterior sampler is available. Sampling a few hands from the *exact* posterior is unbiased for the CALL payoff, but still requires the expensive posterior calculation. A finite-particle, self-normalized importance estimator avoids that full calculation but generally introduces ratio bias. Neither is exact CALL averaging.
- **GPU batching improves inference but not end-to-end time:** investigate posterior-state copying and history grouping before renting a faster GPU.

Do not convert the 30-claim 20× observation into a 69-claim slowdown estimate. The production answer is the measured cost and target effect on the frozen 69-claim traversal; this study does not authorize a training fork or another VM rental.

## Frozen-checkpoint results

The source is `S8X2_K24_EARLY` at iteration **42,230**, using its frozen regret networks and Q model. The benchmark constructs a small **inference-only** trainer with the same regret architecture, full-first/8/8 own expansion, and two suffixes. It does not load the 8M-row strategy replay or fit any network. Both players see identical root RNG streams across modes. The benchmark caps *expanded network inputs* rather than frontier rows; its shallow cache keeps at most 2,048 `(actor, public history)` action-probability vectors and is discarded between players. It does not cache deep histories. `first_cached` queries opponent action likelihoods only for continuing first-opponent-turn rows. The optional depth cutoff is inactive in ordinary trainer runs.

The 512-root comparison used four 128-root chunks per seat and a 65,536-input inference cap. Times below sum both seats; they exclude checkpoint loading, model fitting and replay writes but include complete frozen traversal, posterior updates and cache construction. The traversals used `profile=True` to collect root returns and peak memory, so these are comparative pilot timings rather than production iteration timings. The SD is the across-root return SD, not an infoset-level regret-target variance or an exploitability measure.

| Mode | Both-seat traversal | Relative to sampled | P1 / P2 root-return SD | All-hand network inputs |
| --- | ---: | ---: | ---: | ---: |
| Sampled CALL | 0.599 s | 1.0× | 0.464 / 0.588 | 0 |
| First CALL exact, no cache | 1.059 s | 1.8× | 0.396 / 0.569 | 2.44M |
| First CALL exact, shallow cache | **0.626 s** | **1.05×** | 0.396 / 0.569 | **6,804** |
| Every CALL exact, no cache | 30.48 s | 50.9× | 0.369 / 0.477 | 167.0M |
| Every CALL exact, shallow cache | **28.12 s** | **47.0×** | 0.369 / 0.477 | **150.2M** |

The cache reuses almost all first-turn likelihoods across chunks: in the first-CALL mode it evaluated 53 shallow histories for P1 traversal and just one for P2 traversal. It cut complete traversal time from 1.059 to 0.626 s. In full averaging it saved only about 10% of network inputs and 8% of time because the deep histories dominate. Even increasing the inference cap from 16,384 to 65,536 rows reduced full-averaging time at 128 roots from roughly 8.11 to 7.52 s without caching, and from 7.36 to 6.89 s with caching. The missing throughput is chiefly **the number of all-hand queries**, not an accidentally tiny network microbatch.

At one 1,024-root batch per seat, sampled traversal took **0.642 s** and cached first-CALL averaging took **0.675 s**, again about 5% extra. Their root-return SDs were 0.481 versus 0.416 for P1 traversal and 0.582 versus 0.568 for P2. Peak allocated VRAM in this inference-only process changed from 10.89 to 10.93 GiB for P1 and from 4.77 to 4.77 GiB for P2. This is not a production-memory guarantee: the live trainer also retains its replay buffers, and its adaptive traversal batches can be 1,296 and 2,944 roots rather than 128 or 1,024.

Cached and uncached versions of the same exact mode agreed on paired root returns to within **9×10⁻⁷**; the first-only cutoff also passed a small-spec CPU test on both seats. At 512 roots, the paired mean differences of full exact minus sampled were +0.0178 (P1) and +0.0309 (P2), with paired SDs 0.385 and 0.488. Those differences are not resolved by 512 roots; do not infer that averaging changes the expectation. The SD reductions are promising for label noise, but root-return SD includes variation in the traverser's own hand and other sampled actions. We have **not yet measured** variance or action changes for clipped regret targets at repeated infosets, nor trained either recipe. In particular, player 2's first-only SD improvement is small in this pilot.

The frozen 512-root run generated about 1.33M sampled own-claim edges and full averaging requested 150M all-hand network inputs even *with* the shallow cache. A live iteration targets 24M edges. Scaling this pilot by edges suggests minutes, not seconds, of added work per iteration; it is an order-of-magnitude warning rather than a production timing measurement. Full exact averaging everywhere is therefore a poor next training fork. Cached first-CALL-only averaging is the computationally plausible candidate, pending a target-level audit and, if that looks useful, a matched-time training fork.

Raw results are retained locally under `artifacts/cfr69_call_averaging_cost_20261019/`: `roots128.json`, `roots512.json`, `large_batches.json`, `first_roots512.json`, and `first_roots1024.json`. Reproduce with `scripts/benchmark_cfr69_call_averaging.py` using the frozen trainer's `.pt.zst` checkpoint and `action_value_model.pt`; its CLI records roots, batching, cap, seed and mode in each row. The small regression test is `tests/test_cfr69_call_averaging_cost.py`.

## Follow-up: CALL opportunity and posterior-hand spectrum

The same frozen checkpoint was profiled with exact posterior tracking through only the traverser's first one, two or three CALL opportunities. At each included CALL, terminal payoff was either averaged over all 126 hands or estimated from 4, 16 or 64 independent hands drawn **from the exact posterior**. The posterior itself still uses all-hand regret-network likelihoods after observed opponent actions. All runs used the shallow cache, the same seeded root deals and traversal RNG, 512 roots per seat in 128-root batches, and a 65,536-row inference cap. Posterior-hand draws used a separate RNG so they did not alter subsequent opponent-action sampling. The reported SD is across-root return SD, not regret-target variance.

| Averaged CALL opportunities | Both-seat seconds, exact hands | Relative to sampled | P1 / P2 root-return SD | All-hand network inputs |
| --- | ---: | ---: | ---: | ---: |
| None, sampled dealt hand | 0.592 | 1.00x | 0.464 / 0.588 | 0 |
| First | 0.622 | 1.05x | 0.396 / 0.569 | 6,804 |
| First two | 1.343 | 2.27x | 0.388 / 0.520 | 4.19M |
| First three | 2.374 | 4.01x | 0.388 / 0.514 | 9.30M |

The extra cost is asymmetric. At 512 roots, adding the second opportunity to **P1 traversal** raised its time from 0.376 to 1.080 seconds for only a small root-SD change (0.396 to 0.388). For **P2 traversal**, it raised time from 0.246 to 0.263 seconds and reduced root SD from 0.569 to 0.520. A P1-first/P2-first-two combination would have cost roughly 0.639 seconds on these separately measured halves, about **1.08x** sampled traversal; that combination was not itself run. The third opportunity was relatively expensive for both seats. At 2,048 roots per seat, the same SD pattern held: P1 sampled/first/two/three = 0.482/0.412/0.408/0.407; P2 = 0.579/0.562/0.505/0.503. Absolute 2,048-root timing was less stable across run order, so the 512-root timing table is the cleaner relative-cost comparison.

| Opportunities | Posterior hands at CALL | Both-seat seconds | P1 / P2 root-return SD | All-hand network inputs |
| --- | ---: | ---: | ---: | ---: |
| First | All 126, exact | 0.622 | 0.396 / 0.569 | 6,804 |
| First | 4 sampled | 0.625 | 0.400 / 0.582 | 6,804 |
| First | 16 sampled | 0.611 | 0.396 / 0.572 | 6,804 |
| First two | All 126, exact | 1.343 | 0.388 / 0.520 | 4.19M |
| First two | 4 sampled | 1.355 | 0.394 / 0.545 | 4.19M |
| First two | 16 sampled | 1.359 | 0.388 / 0.525 | 4.19M |

The 64-hand rows and 2,048-root validation are in the raw JSON. Using fewer hands for the *final payoff* did **not** reduce likelihood inference or measurable traversal time, because computing the exact posterior is the cost. Four hands slightly worsened root-return SD relative to exact averaging. Its CALL payoff estimator is unbiased conditional on the exact posterior, but CFR+ clipping can still turn its noise into biased regret targets. Thus the useful near-2x axis in this implementation is **how many CALL opportunities carry an exact posterior**, not how many hands are drawn after constructing that posterior. A genuinely cheaper few-hand method would need to obtain posterior draws without all-hand inference, for example rejection sampling from the blocker prior; its acceptance cost and correctness would need a separate pilot. This study still does not establish a training-quality gain: the next decision should use clipped-regret-target variance or a matched training fork, not root-return SD alone.

Raw follow-up profiles: `artifacts/cfr69_call_averaging_cost_20261019/spectrum_512.json` and `spectrum_2048.json`.
