# Range-conditioned last-claim continuations

**Overnight review, 23 November 13:30 UTC:** all scheduled panels completed;
learning resumed at 07:50 UTC and reached cycle 29. The range-conditioned
backward-pass candidate failed clearly: **17.107 pp own-D1 gap [13.646, 20.568]**.
Saved projected64k/256k openings finished 512 trajectories per seat, at
**2.637 pp [1.721, 3.553]** and **1.884 pp [1.012, 2.756]** respectively.
See the [interpretation below](#overnight-analysis-23-november-1330-utc).

## Question

Can a cheap compact continuation strategy, constructed from each leaf's own
hand ranges, replace the learned latest-claim matrix without making whole-game
search prohibitively expensive?

The earlier November 10 frozen matrix scored **42.500% P1 / 49.841% P2**
against its own actual-policy D1 (128 public trajectories per seat), a
**7.660 pp gap [5.088, 10.232]**. That matrix did not adapt to the input ranges.
See [the original plan and result](2026-11-23_04-23-29_last_claim_game_plan.md).

## Scope correction: no pooling of distinct PBSs

An initial efficiency proposal would have merged frontier beliefs by latest
claim. The user correctly pointed out that this sacrifices the distinction
we are trying to test. **That proposal was not implemented.** Every batch
member below keeps its own ranges, policies and payoff matrix. Batching does
not average different inputs.

## Algorithm under test

1. Use the projected learned matrix for short tree-selection/pilot searches:
   two-ply base, two growth stages, 16 selection updates, 4,096 extra edges.
2. At the final topology, run a 16-update pilot and extract each frontier's
   separate ranges. Protected solves use their own gadget's entering ranges;
   the scorer's posterior and actual dealt hands are never search inputs.
3. For each frontier independently, propagate those ranges through the frozen
   November 10 compact policy. This gives exact joint occupancies under that
   **reference** policy, including blockers and the effects of its actions.
4. Hold those occupancies fixed and make one backward policy-improvement pass.
   At each latest-claim node, each private hand chooses its best action using
   the updated child strategies and the frozen belief at that node.
5. Compute the resulting strategy profile's exact terminal payoff for every
   hand pair. This is the leaf's M matrix. CALL remains a separate exact option.
6. Freeze these matrices; **reset outer regrets and averages**; run the final
   CFR+ solve. Use 4,096 opening updates and 512 at later anchors. Existing
   root gadgets and the resolve-after-own-action deployment rule remain.

**Approximation:** step 4 does not refresh the beliefs when it changes the
strategy. This is a cheap compact-policy construction, not a Nash solve.
The fixed-policy payoff calculation is exact; the policy used to generate it
is approximate. M also remains fixed as the outer solve changes its ranges.
This experiment does not establish a formal full-game safety guarantee.

Unreached counterfactual hand rows use that same PBS's initial distribution.
A completely zero-probability input uses the compatible chance prior and is
counted. No cross-PBS fallback or scored opponent information is used.

## Efficiency evidence so far

Full independent compact optimization was implemented and tested before the
approximation. At an early claim, 128 updates cost **0.853 s per PBS** at batch
1 and **1.153 s per PBS** at batch 16. Larger batching alone did not fix the
cost. The batch-32 early probe hit the available CUDA-memory limit while the
original learner remained preserved in memory. Late-claim batching worked
better: batch 4 cost **0.152 s per PBS** for 128 updates.

The first backward-pass probe cost **5.96 ms per PBS** at batch 4, including
belief updates and exact payoff construction: about **70× less** than the
single-PBS 64-update early compact optimizer. This is an algorithmic
approximation, not a claim of equivalent solver accuracy. Further timings
include belief normalization inside the CUDA graph and sweep capacities
1, 4, 8, 16 and 32 before selecting production capacity.

## Validation

Eight CPU tests pass, covering:

- Batched values, derivatives and averages versus separate range games.
- Distinct beliefs remain distinct; compatibility and probability mass.
- Backward-pass matrices versus independent exact fixed-policy evaluation.
- Chosen actions are best against the specified frozen beliefs.
- Per-leaf engine versus the original grouped engine for identical matrices.
- Both starting actors, signs, hand-axis orientation and query-order independence.
- Repeated search gives the same policy; final averaging starts from zero.

The first real-GPU backward workspace also passed eager/CUDA-graph parity,
including changing input beliefs and starting actor. Matrices stayed in
[-1, 1]. Further integration checks and actual-policy evaluation follow.

## Evaluation and lifecycle

One candidate initially: `range_backward1_4k`, 128 public trajectories per
seat against its own normalized actual-policy D1. Integrate compatible hand
pairs exactly; use hybrid152k rollout controls. Use the same indexed seed
panel as the earlier opening comparisons. The hybrid is only a scoring
control, never a training opponent. Alternate eight-trajectory seat panels
so both rates and the combined gap become visible early.

All openings and individual scores are saved incrementally. The dashboard on
port **18813** retains the earlier 64k/256k/projected/frozen-M results and adds
this candidate. Sampling CIs do not cover the approximation in the attacker.

The raw-control scorer and its old coordinator were stopped at 05:29 UTC.
All completed games and saved openings remain. Learner 277538 is preserved
in memory. After this finite study, the **projected-only** precision queue
resumes, followed by the original learner. A recovery controller bounds GPU
ownership if the study fails or loses its supervisor. No artifacts deleted.

Artifacts: `artifacts/pbs_sog_learning_lab_20261121/range_leaf_20261123/`.
Main implementation: `scripts/pbs_last_claim_batched.py`,
`scripts/pbs_sog_range_continuation.py`, `scripts/run_pbs_range_leaf_study.py`.
Append measured timings, final settings and scores below as they arrive.

## 05:50 UTC: tuning and complete-play smoke passed

The optimized backward workspace sweeps chose **batch 4**. Early-claim costs
for batches 1/4/8/16 were 6.96/5.80/6.21/6.34 ms per PBS. Late-claim costs
were 1.82/0.959/0.857/0.877 ms; batch 32 was 0.917 ms late and exceeded the
available-memory limit early. Batch 4 balances the two regimes and memory.
Belief normalization is inside the CUDA graph; there is no per-batch CPU/GPU
validation synchronization in the production loop. All successful probe
capacities passed captured/eager parity in both actor orientations.

The small integration smoke used only 64 opening updates and 256 extra
edges, then the normal 512-update suffix. It completed both seats, saved
and loaded the opening, built thousands of distinct continuation matrices
per anchor, and ran actual-policy D1 with controlled scoring. Two samples
per seat are **only an integration check**, not a strength result. Full
scores now use the intended 4,096-update / 4,096-edge opening.

In the smoke, building 3,491 independent continuation matrices took **3.10 s**;
another 4,089 took **4.45 s**. Complete later anchor solves took about
11–17 s, including topology/graph setup and final CFR. Thus the cheap
continuation construction works, but the complete agent is more expensive
than the shared-matrix model. Per-leaf matrices also increase outer backup
bandwidth. This cost must be included when judging the method.

For the real evaluation, retain up to 256 already-solved **CPU** policy blocks
per seat (previously 16). This changes no policy or belief; it avoids repeating
identical solves when D1/scoring revisits common anchors. Host memory has
ample headroom. GPU continuation workspaces are reused across anchors.

### Overnight handoff

The user requested continued work and greater precision before sleeping.
The explicit sequence is:

1. Finish `range_backward1_4k`, **128 trajectories per seat**, alternating
   eight-trajectory seat panels. Keep this initial method screen bounded.
2. Resume saved **projected64k and projected256k to 512 per seat**. The
   projected4k 256/seat panel is already complete; raw-control extension stays
   stopped. These larger panels address precision on the promising methods.
3. Resume the same preserved indefinite learner, including its replay and Adam
   state, after precision scoring completes.

The new coordinator checks liveness/progress, allows one score retry from the
saved prefix, releases the child before handing off GPU ownership, and returns
to the established precision queue even if the new method fails. A separate
recovery watchdog retains ownership identities and a four-hour study limit.
No tiny-smoke conclusion controls candidate selection. Ten combined solver
and monitor regression tests pass locally.

## 06:00 UTC: production launch verified

The real opening completed in **92.29 s**: 6,647 edges and 4,096 final CFR+
updates. It built **5,641 separate continuation matrices in 10.90 s**,
including 0.47 s of graph setup. Ninety-three pilot frontiers had zero joint
reach and used the documented compatible prior. The restricted leaf-game
residual was 0.0000726 utility units; this measures the outer solve for its
frozen leaf model, not full-game exploitability.

Both seats have begun scoring. The first samples are too few for a strength
conclusion. Coordinator 281347, scorer 281349 and guard 281348 are alive;
the original learner 277538 remains intentionally paused in memory. The
projected-only handoff passed its read-only preflight, including all saved
opening hashes, indexed seed prefixes and the original worker identity.
There is approximately 60 GiB free disk space and 8 GiB free GPU memory.

The two-game smoke is excluded from the dashboard's strength table. The
following compact score table is copied from the live dashboard to the laptop
every two minutes while its tunnel is available. It distinguishes provisional
counts from completed panels. Experiment logs and per-game scores are saved
on the VM independently of the laptop connection.

<!-- overnight-score-panel:start -->
## Live overnight precision panel

Last copied to laptop: **2026-11-24T06:02:49+00:00**.

These are controlled own-D1 scores. Intervals describe trajectory sampling noise; they do not certify exact exploitability. Partial panels are provisional.

| Candidate | N P1 / P2 | P1 win, 95% CI | P2 win, 95% CI | Gap, pp, 95% CI | Panel |
|---|---:|---:|---:|---:|---|
| Projected learned M / 4k opening | 256 / 256 | 46.539% [45.252, 47.827] | 48.515% [47.691, 49.339] | 4.946 [3.417, 6.475] | Complete |
| Projected learned M / 64k opening | 512 / 512 | 48.508% [47.804, 49.212] | 48.854% [48.268, 49.440] | 2.637 [1.721, 3.553] | Complete |
| Projected learned M / 256k opening | 512 / 512 | 48.854% [48.167, 49.541] | 49.262% [48.725, 49.799] | 1.884 [1.012, 2.756] | Complete |
| Frozen November 10 M / 4k opening | 128 / 128 | 42.500% [41.132, 43.867] | 49.841% [47.662, 52.019] | 7.660 [5.088, 10.232] | Complete |
| Independent range-conditioned M / 4k opening | 128 / 128 | 41.943% [39.537, 44.349] | 40.950% [38.462, 43.438] | 17.107 [13.646, 20.568] | Complete |

Worker stage at last fetch: `opening_solve` (event 2026-11-24T06:02:05Z).

<!-- overnight-score-panel:end -->

## Overnight analysis, 23 November 13:30 UTC

### Execution and precision

The range candidate completed at **06:17:16 UTC**, on its first attempt.
Scoring took **21.82 minutes** for 128 trajectories per seat, plus the
92-second opening. The 64k precision extension completed at **07:02:50**;
256k at **07:50:33**. Their additional 256 trajectories per seat cost
45.42 and 47.58 minutes of scorer time. Both reused the saved opening and
the original indexed seed prefixes. The same learner resumed automatically
at **07:50:33**, with no intervening idle period or failed handoff recorded.

At 13:29, learner 277538 was running human cycle 29; GPU utilization sampled
at 100%, disk free approximately 58.9 GiB. No experiment settings were
changed during this review. Compact scores/logs were downloaded and their
archive SHA256 verified:
`8f48f192ae8d914b69a462918017d94b2e0498cc84c847f68998158fad23d487`.

The two larger openings now have gap CI half-widths **0.916 pp** and
**0.872 pp**. At 256/seat these were 1.279 and 1.165 pp: the extra samples
reduced uncertainty by approximately 28% and 25%. The policies did not
change during scoring; their moving estimates were sampling variation.

### What improved

The clean positive result is **more opening search with the same projected
learned M**, at the same 4,096 final updates. On the common 256/seat panel,
64k reduces the gap relative to projected4k by **2.125 pp [0.302, 3.947]**.
Most of that change is P1: +1.902 pp versus +0.222 pp for P2. These are
matched-panel differences, so they need not equal differences between
headline estimates that use unequal sample counts.

At 512/seat, 256k improves over 64k by an estimated **0.753 pp
[-0.410, 1.916]**. Both seats move in the favorable direction (+0.346 and
+0.407 pp), but the difference is not resolved at this precision. Thus
256k is the strongest point estimate; 64k is already evidence of a useful
increase in strength from additional search. Their saved opening costs were
2.05 and 5.78 minutes, versus 1.67 minutes for projected4k.

For context, the hybrid152 reference under this D1 procedure scored
**46.099% P1 / 49.008% P2**, gap **4.892 pp [3.594, 6.191]**, at 256/seat.
The 256k search policy's gap is about 3.01 pp lower, mostly through P1.
This is encouraging evidence against the calibrated D1 procedure, not an
upper bound on true exploitability or a claim about head-to-head performance.

![Updated opening convergence, behavior and controlled scores](../../figures/pbs_opening_scale_20261122.png)

### Why the new range candidate is a negative result

It scored **41.943% P1 [39.537, 44.349]** and **40.950% P2
[38.462, 43.438]**: gap **17.107 pp [13.646, 20.568]**. Both seats are
weak. More evaluation is unnecessary to decide whether to adopt this version.

This was not a converged range-conditioned equilibrium. We propagated each
PBS through the November10 reference, froze the resulting beliefs, then
changed both players' decisions through one backward greedy pass. Those
new decisions can imply different beliefs. We then froze the resulting
payoff matrices while the outer search changed its own ranges again.
The matrices are exact payoffs of the constructed compact policy; that
does not make them reliable continuation values for the deployed resolver.

Frozen-belief inconsistency, pure greedy compact policies, and mismatch
between this compact continuation and subsequent resolving are plausible
causes. This panel does not isolate their contributions. Parity/legality
checks passed, but that is not a proof that every implementation issue is
excluded. Crucially, the experiment did not pool different PBSs; the result
does not establish that range conditioning is intrinsically harmful.

The tiny outer leaf-game residual (0.0000726 utility units) alongside the
17.1 pp whole-game gap is particularly instructive: solving the chosen
surrogate game accurately is insufficient when its continuation model is bad.
The fast independent-PBS batching remains useful infrastructure, but this
backward-pass policy construction should not replace the learned M.

### Continued learning

The unchanged learner completed cycles 25 through 28, with 16,384 label
computations in total. About half refresh existing replay inputs; replay
grew from 53,337 to 61,513 distinct rows (+8,176), not by 16,384 unique PBSs.
Its played search still uses the ordinary 4k opening, not the larger
diagnostic openings.

| Human cycle | P1 win, 95% CI | P2 win, 95% CI | Own-D1 gap, pp, 95% CI |
|---|---:|---:|---:|
| 25 | 46.436% [45.173, 47.700] | 49.263% [48.233, 50.294] | 4.300 [2.670, 5.931] |
| 26 | 47.593% [46.276, 48.910] | 48.174% [46.758, 49.590] | 4.233 [2.299, 6.167] |
| 28 | 47.433% [46.240, 48.627] | 49.160% [48.237, 50.083] | 3.407 [1.898, 4.916] |

Each scored cycle used 128 trajectories per seat; cycle27 was intentionally
not evaluated. Cycle28's lower point estimate is encouraging, but these
intervals do not establish a new learning breakthrough. Fixed original-set
RMSE remained around 0.25-0.26; cycle28 was 0.25590 versus cycle24's 0.26008.
Fresh-set RMSE before/after fitting was 0.26904/0.27079, 0.25051/0.25737,
0.27340/0.27480, and 0.25790/0.25727 for cycles25-28. There is no consistent
fresh held-out improvement from these fits. Different cycles' fresh sets
have different targets, so compare each before/after pair on its own set.

Normal unpaused cycles26-28 took **66-70 minutes** for learning: about
14-17 minutes collection, 51-55 minutes labeling, and 21-24 seconds fitting.
Evaluation added 29-30 minutes on scored cycles. Cycle25's reported 395
learning minutes includes the long intentional SIGSTOP interval and must
not be read as a compute regression.

### Implication for the next decision

The strongest current evidence favors extra search on the learned coherent
continuation model. The precision exercise also corrected the initially
optimistic 64-sample rankings. Before spending more on the range-specific
alternative, validate a self-consistent compact solve on a small PBS set;
simply scaling this one-pass approximation is not supported. Continuing
the existing learner may still help, but these four cycles do not show that
it is reliably turning extra label computation into stronger play.
