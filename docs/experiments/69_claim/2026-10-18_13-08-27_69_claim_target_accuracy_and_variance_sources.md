# 69 claims: where can more accurate regret targets come from?

**Status:** the 8M-edge fork and both 24M-edge forks have stopped (results at the end). The late-source 24M-edge arm was also the control for the [late regret batch and LR forks](2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md). K24 early was the control for [two-opportunity CALL averaging (CALL2)](2026-10-19_03-00-00_69_claim_two_opportunity_call_averaging_fork.md), which is now in the main-line figure. This is the target-quality counterpart to the [early-versus-late frozen fitting audit](2026-10-18_13-05-13_69_claim_early_vs_late_frozen_regret_fit.md). That audit asks whether we can learn the labels we already make; this one asks whether making better labels would change the decisions we learn.

## The distinction that matters

At a visited information set, the trainer estimates action returns, subtracts their policy-weighted value to form advantages, adds these to yesterday's predicted cumulative regrets, aggregates repeated visits, and clips at zero. The sampled own-claim estimator uses a learned Q baseline plus an inclusion-corrected residual. Errors can enter through hidden-hand sampling, future opponent actions, later own-action selection, Q residuals, and the nonlinear clip. Making one component exact does not make the entire regret target exact.

**Exact hidden-hand averaging is unusually cheap for CALL because CALL ends the game.** Given the observer's hand and public bidding history, enumerate compatible opponent hands, weight them by the blocker-adjusted prior and the likelihood of their observed actions, and average the deterministic terminal payoff. There is no continuation to simulate for each hand. This is the existing call-averaging idea, although its current implementation pays for hand-conditioned policy inference throughout the traversal.

For a **raise or any other nonterminal action**, the same posterior integration is mathematically meaningful: condition on each possible opponent hand and average that action's *expected future return*. But each hand has a different future opponent policy and continuation distribution. Enumerating hands alone gives no action value; it multiplies expensive suffix computation unless a valid learned value estimator replaces the suffix. Thus exact all-hand averaging is a sensible CALL benchmark, **not** a cheap general-purpose fix for nonterminal values.

The earlier [30-claim hand-sampling audit](../30_claim/2026-10-08_15-20-00_30_claim_call_value_hand_sampling.md) found considerable noise in shallow sampled CALL payoffs and a large cost for naive all-hand inference. Its few-hand self-normalized approximations were biased and deteriorated on deliberately deep histories. Those observations motivate a costed 69-claim pilot, not an assumption that CALL averaging must improve policy quality.

## Question and possible outcomes

At a frozen late D8M update, which source of target variability is largest **in decisions that matter**? Specifically, if we improve an estimate before aggregation and clipping, does it change the positive-regret pattern or regret-matched action probabilities? A lower return MSE with essentially unchanged decisions would not justify a costly trainer modification. A large change at important decisions would motivate one matched continuation.

## Frozen audit: one source, several estimators

Use a complete immutable late D8M checkpoint, preferably the same one chosen for the fitting audit. Freeze regret policies, old regret predictions, Q, expansion probabilities and the opponent policy. Capture a bounded, visitation-sampled set of real traversal decisions with **both dealt hands**, public history, traverser, legal actions, policy, old predicted regrets, Q values, inclusion probabilities and enough state to restart a continuation. Stratify reporting by player, decision depth, CALL availability, action count, and magnitude of the old positive regrets. Start with a small timed pilot before increasing the sample; do not claim these nodes represent all 69-claim infosets.

For each captured decision, compare the following. Keep a common set of nodes and the same frozen policy throughout.

| Estimate | Randomness reduced | What remains | Cost to measure |
| --- | --- | --- | --- |
| Production one-shot target | None; reference for comparison | All sampled components | One production traversal |
| Several independent suffixes from the **same dealt hands and fixed selected action** | Future action/continuation randomness | Hidden-hand variation; selection/inclusion noise | Repeated suffixes and network inference |
| Repeated full corrected action estimates, averaged **before** advantage construction and clipping | Continuation **and** own-action inclusion randomness | Hidden-hand variation, inherited old-regret error | Several correctly reweighted continuations per action/node |
| Exact posterior CALL payoff | Hidden-hand terminal-outcome randomness for CALL | Noise in raise continuations and earlier sampling | Posterior likelihoods for all compatible hands; no suffix per hand |
| Exploratory posterior-hand average of a *nonterminal* action | Hidden-hand variation in its return, if each conditional continuation is estimated accurately | Residual future variance, approximation in finite continuations | Hand count times suffixes; research ceiling, not default trainer arm |

Do not confuse the first suffix comparison with a new sample of an information set: holding both hands fixed isolates only continuation variance. To measure the hidden-hand contribution at the same information set, draw hands from the correct posterior **conditional on the public history and own hand**. Uniform compatible hands are not correct after informative bids. When evaluating a nonterminal action under such hands, rerun its continuation; its value is not determined by claim truth at the current node.

For the principal audit, use independent repetition groups: compare 1, 2, 4 and 8 estimates averaged before clipping with a larger independent reference where affordable. Retain the exact production inclusion corrections and Q baselines. At each group size record (i) conditional return and corrected-advantage variance, (ii) the fraction of squared residual mass in the largest 1% of corrections, (iii) clipping and positive-regret sign changes, (iv) total variation between induced regret-matched policies, and (v) actual GPU time and sampled own-claim edges. Report both ordinary visitation-weighted summaries and explicit depth/player bins. A mean against a reference that reuses the same samples understates its error.

For CALL, score its exact posterior payoff separately and compare it with the sampled dealt-hand payoff on the **same nodes**. Also measure whether the cleaner CALL payoff changes the whole advantage vector through the policy-weighted node value and, when propagated through a sampled suffix, changes earlier claim targets. Audit posterior normalisation, blockers and likelihoods of observed opponent actions. Do not count posterior inference as free merely because the terminal payoff itself is analytic.

## Follow-up options, only after the audit

1. **Selective exact CALL averaging.** If terminal CALL uncertainty drives meaningful policy changes, average at shallow/high-variance calls or at a budgeted subset of captured histories. The existing all-hands-per-opponent-row path is likely too expensive for an unqualified 69-claim run. Profile a batched or selective posterior implementation first and compare score at **equal total work and wall time**. A depth threshold is an empirical choice, not a theorem.
2. **Selected-node repeated continuations.** If suffix noise dominates, average independent continuations for a subset of decisions and use fewer fresh roots to match work. Form one target from the mean; inserting separately clipped rows is a different algorithm. Extra samples must not multiply a state's effective regret increment or silently change strategy-reservoir weights.
3. **Paired action rollouts.** If *differences between actions* are noisy, couple their future randomness where possible so common luck cancels. Verify each action still has the correct marginal continuation distribution, then compare the variance of the final advantages rather than individual returns. Coupling is a variance-reduction device, not an exact value calculation.
4. **Better Q control variates.** If a few inclusion-corrected residuals dominate, target Q errors in those regions or improve its fit. Q must enter through the baseline **plus correct residual correction**; Q alone is generally biased as an action value. Never silently cap the correction to make plots look better. Test any change on a tiny game with known exact values before a 69-claim continuation.
5. **More opponent-action expansion.** If sampling one opponent reply dominates suffix variance, enumerate some likely replies and sample the remainder with a probability-corrected estimator. This can be better than adding roots, but changes tree cost and requires an unbiasedness check on a small exact game.

Choose at most **one** production intervention initially, based on measured decision changes per unit compute. Compare its continuation with unchanged D8M from the same checkpoint, using the same depth-one CALL evaluator and paired games. Report both seats, confidence intervals, policy quality versus total work and wall time, and the amount of extra inference not captured by own-claim edge counts. A small frozen target gain is not evidence of a lower average-policy score.

## Limits

- The old cumulative regret is yesterday's neural prediction. Reducing today's sampling noise does not directly repair a wrong inherited state.
- Our cumulative conditional update is not the exact counterfactual-reach-weighted CFR+ update. Variance reduction alone does not fix a systematic weighting difference.
- The network must generalize to many infosets that are never revisited. A clean label at a handful of visited states helps only if it yields a useful shared fit; breadth versus repeated precision remains a compute-allocation question.
- The depth-one CALL score is a restricted-responder lower bound, not exact exploitability. The audit first asks whether target decisions change; the matched continuation asks whether the published policy improves against that evaluator.

## Results

The planned frozen target-accuracy audit has not run. The live continuation below tests whether averaging two sampled suffixes per selected claim improves the published strategy. It does not measure target variance directly.

### Eight-claim, two-suffix implementation smoke

On 18 October, a read-only smoke used the paused late D8M checkpoint on the trainer 5090. At each regret-record-producing traverser node it selected up to eight claims and evaluated each selected claim with two separately sampled continuations. The second suffix produced no additional regret or strategy rows; its return was averaged with the first before the action correction, node advantage and CFR+ clip. Nodes occurring only inside a second suffix used the ordinary eight-claim traversal, avoiding recursive duplication of branches that produce no training rows. This is a **bounded training-row variant**, not literally two suffixes at every physical traverser node.

For eight roots per seat, both modes produced the same number of regret rows (player 1: 77; player 2: 26) and finite stored targets. Physical own-claim edges increased from 573 to 2,361 for player 1 and from 202 to 791 for player 2, approximately fourfold rather than twofold because added suffixes contain further decisions. Peak frontier rows increased from 182 to 774 and 79 to 261. There was no OOM in this tiny test. Timings include startup/warmup and should not be interpreted as throughput. No strategy-quality, target-variance or large-batch conclusion follows from this smoke.

### Live continuation

`S8X2` forks the last resumable `D8M` checkpoint at iteration 46,336 and 86.69B cumulative own-claim edges, retaining the source regret/strategy networks, Q, replay, LR `3e-4`, 120/30 fit steps, unit regret-row weights, and the existing full-first/8/8 selection schedule. Thus the first traverser decision still expands all legal claims (up to 69) with two suffixes each; subsequent regret-record-producing nodes expand up to eight distinct claims with two suffixes each. Only one regret/strategy row is stored per primary visited node. The extra suffixes improve its return estimate but do not add training rows. This is the only methodological change from `D8M`.

The edge controller targets 8M **physical** sampled own-claim edges per iteration. Q fitting remains every 12 iterations; O4 policy snapshots and a rolling zstd checkpoint occur every 128 iterations. The one-arm queue loops indefinitely until paused; depth-one CALL evaluation is restricted to `S8X2` snapshots.

At iteration 49,280, training was continuing normally. A recent iteration used 7.93M sampled edges, stored 93.8k and 163.9k regret records for the two players, and took 2.79 seconds: about 1.91 seconds traversal, 0.62 regret fitting, and 0.26 strategy fitting. Regret row weights were all one. Peak allocated GPU memory was about 23.8 GiB of 32 GiB; no buffer overflow or OOM was reported.

### Early policy scores

![Depth-one CALL exploitability estimates and 95% confidence intervals over training iterations](../../figures/cfr69_suffix_repeat_exploitability_by_iteration.png)

The D8M source checkpoint at iteration 46,336 scored **0.08817** (95% interval **0.08537–0.09097**, 130k games per seat). The latest substantially evaluated S8X2 point, iteration 49,152, scored **0.08374** (**0.08186–0.08562**, 300k games per seat). Across the 22 S8X2 snapshots with at least 100k games per seat, estimates range from **0.08374 to 0.08828** and fluctuate; iteration 49,152 is currently the lowest. Iteration 49,280 is being evaluated: its provisional estimate is **0.08608** from 61k games per seat, with a wider interval (**0.08191–0.09025**); it should not be compared as a finished point.

This is a promising downward shift of about **0.0044** from the source score, but it is not yet proof that suffix repetition helped. The source and latest per-snapshot intervals overlap slightly. The evaluator uses a fixed game-index seed, which makes a paired comparison possible, but the plot shows each snapshot's marginal interval, not the uncertainty of the paired difference. Also, without a D8M continuation control, ordinary continued training cannot be separated from the effect of the repeated suffixes. Finally, depth-one CALL is a restricted-responder lower bound on exploitability, not full exploitability. Treat the current result as an encouraging early signal, not a settled gain.

### Paired windows and the main line (18 October, 17:59 UTC; Claude)

*Superseded by the next section: the dip described here did not persist. By 51,584, S8X2's last five snapshots against D8M's last five before the fork are −0.0012 [−0.0025, +0.0002] and +0.0010 [−0.0007, +0.0027] against D8M's best window. The figure has since been updated with the 24M-edge forks.*

![Main line by total edges with S8X2 continuing from D8M's iteration 46,336; bottom: the D8M forks by edges and by training time](../../figures/cfr69_plateau_main_line.png)

S8X2 is now drawn on the main-line figure (`python scripts/plot_cfr69_plateau_main_line.py`, data in `docs/data/cfr69_plateau_forks_20261016.json`). Single snapshots move by more than their marginal intervals suggest: 49,152 is 0.0028 [0.0021, 0.0036] better than 49,024 on 300k paired games. So the single-point comparison above overstates the shift. Five-snapshot window means, with paired differences on common seed-417 games (negative is better):

| Comparison | Difference [95% interval] | Paired games |
| --- | ---: | ---: |
| S8X2 first 5 (46,464–46,976) − D8M last 5 (45,824–46,336) | −0.0002 [−0.0009, +0.0006] | 130k |
| S8X2 last 5 (48,640–49,152) − S8X2 first 5 | **−0.0016 [−0.0023, −0.0010]** | 284k |
| S8X2 last 5 − D8M last 5 | **−0.0014 [−0.0025, −0.0004]** | 130k |
| S8X2 last 5 − D8M best window (42,496–43,008, about 58B edges) | +0.0002 [−0.0011, +0.0015] | 230k |
| S8X2 49,152 − D8M 42,752 (53.43% against J) | +0.0002 [−0.0012, +0.0016] | 285k |

So after 23.7B edges (138 training minutes), S8X2 has removed the drift D8M showed after its 63–67B jump. It is back at D8M's 58B level but not yet below it. D8M's own window means have moved by 0.001–0.002 without any recipe change, so this is still suggestive rather than settled.

At equal edges and nearly equal time per iteration (2.8 s against 3.0 s for D8M's last 512 iterations), S8X2 uses about 3.3 times fewer roots (1,688 and 6,753 per player against 5,430 and 21,719). It stores about 3.4 times fewer regret rows (96k and 164k against 327k and 567k) and visits about 2.9 times fewer distinct infosets. The fit error ratio e/n improved slightly, from 1.06 and 1.12 to 1.02 and 1.08, but stays above one. Each row asks for a larger move: n is 0.0122 and 0.0115 against 0.0102 and 0.0097.

### Later 8M-edge result and 24M-edge fork

By iteration 51,200, S8X2 had reached about 126.6B cumulative sampled edges. The early dip did not persist. On 130k paired games per seat, its most recent five-snapshot window (50,688–51,200) scored 0.08719, versus 0.08619 for the five-snapshot dip window (48,640–49,152). The paired recent-minus-dip difference was +0.00100 with a 95% interval of [+0.00001, +0.00198]. Recent-minus-early-S8X2 was −0.00023 [−0.00152, +0.00105], and recent-minus-D8M's best earlier window was +0.00162 [−0.00015, +0.00339]. Thus there is no demonstrated sustained gain from suffix repetition at 8M edges per iteration. The 8M arm was paused at iteration 51,608 with its rolling checkpoint and policy snapshots retained.

To test whether repeating suffixes needs more *independent roots* rather than trading them away, `S8X2_K24` starts again from the same D8M checkpoint at iteration 46,336. It keeps two suffixes, full-first/8/8 expansion, unit regret weights, LR `3e-4`, and 120/30 online fit steps, but targets **24M physical sampled own-claim edges per iteration** rather than 8M. Q is fit every four iterations, keeping its nominal cadence at about 96M edges instead of every 12 × 8M. O4 is fit and evaluated every 64 iterations (about 1.5B intended edges), versus every 128 iterations (about 1.0B) in the first fork. The controller can adjust the actual root count; record its achieved edges and row counts rather than assuming exactly 3×. The earlier S8X2 policy snapshots around iteration 49k cannot serve as full trainer checkpoints, so this is a clean restart from the shared source, not a continuation of the low point.

Compare the arms primarily by **cumulative sampled edges**, with iteration count and measured training time as secondary axes. More edges per iteration also means fewer network updates at matched edges; any policy change therefore tests the combined root/update allocation, not only label variance. The depth-one CALL evaluator remains the same restricted responder with paired game-index seeds.

The late-source `S8X2_K24` arm was paused at iteration 46,593 with its checkpoint and policies intact. The active `S8X2_K24_EARLY` arm uses the same 24M-edge recipe but starts from the pinned D8M checkpoint at iteration **40,576 / 40.61B edges**, before D8M's best-scoring window near 58B. It runs in a separate directory, so the late-source arm remains paused. Its first live iterations produced finite losses and increased the total root count to roughly 20,000 per iteration while the edge controller targeted 24M. The evaluator now waits for this arm's policy snapshots; there are no early-fork policy scores yet.

After five 64-iteration snapshots, the early arm's O4 and checkpoint/restart boundary consumed roughly one third of wall time. It was paused at iteration 41,053, then its O4/snapshot and rotation cadence was changed from 64 to **128 iterations** (about 3.07B intended edges). The next snapshot remains iteration 41,088. Online strategy fitting, regret fitting, Q fitting every four iterations, root allocation, and all network weights are unchanged. This reduces measurement frequency and boundary overhead; it does not retroactively change the earlier snapshots.

### Results for S8X2 and K24 early (19 October, 14:59 UTC; Claude)

![Main line by total edges; bottom: the D8M forks, including S8X2 and both 24M-edge forks, by edges and by training time](../../figures/cfr69_plateau_main_line.png)

**Short version:** neither arm gets below D8M's best window. S8X2 ended at 128.7B edges and K24 early stopped at 138.9B. Both sat near 0.086–0.087 for tens of billions of edges, the same floor as D8M, W16, F480 and L6. Averaging two continuations per claim did not move it, either with fewer roots (S8X2) or with D8M's roots (K24 early).

**What K24 early actually changed.** At 24M edges per iteration, the two-continuation recipe uses almost the same roots and regret rows per iteration as D8M at 8M:

| Arm (512 iterations) | s/iteration | Traversal s | Roots per player | Regret rows per player | e/n per player |
| --- | ---: | ---: | --- | --- | --- |
| D8M, last before 46,336 | 3.0 | 2.0 | 5,430 / 21,719 | 327k / 567k | 1.06 / 1.12 |
| S8X2, last | 2.8 | 1.9 | 1,722 / 6,886 | 95k / 164k | 1.02 / 1.09 |
| K24 early, first | 7.0 | 5.9 | 4,803 / 19,211 | 288k / 504k | 1.05 / 1.10 |
| K24 early, last | 6.7 | 5.7 | 4,769 / 19,076 | 286k / 506k | 1.06 / 1.11 |

So K24 early is close to "D8M with each expanded claim's continuation averaged over two suffixes", at about 2.2 times the time per iteration. The fit error ratio e/n and the requested change n (0.0103 and 0.0098, against 0.0102 and 0.0097 for D8M) barely move. If continuation randomness were a large share of target noise, averaging two suffixes should have lowered n; it did not visibly do so.

**Paired five-snapshot windows** (common seed-417 games; negative means the first arm is better):

| Comparison | Difference [95% interval] | Paired games |
| --- | ---: | ---: |
| K24 early last 5 (44,032–44,544; 123.5–135.8B) − D8M best window (42,496–43,008; 56–60B) | +0.0009 [−0.0002, +0.0019] | 230k |
| S8X2 last 5 (51,072–51,584; 124.6–128.7B) − D8M best window | +0.0010 [−0.0007, +0.0027] | 141k |
| S8X2 last 5 − D8M last 5 before the fork (45,824–46,336) | −0.0012 [−0.0025, +0.0002] | 130k |
| S8X2 last 5 − S8X2 dip window (48,640–49,152) | +0.0005 [−0.0005, +0.0015] | 141k |
| K24 early last 5 − K24 early at 65–77B (41,600–42,112) | −0.0002 [−0.0009, +0.0006] | 425k |
| K24 early (41,600–42,112; 65–77B) − D8M at matched edges (43,648–44,672 every 256; 65–73B) | **−0.0014 [−0.0023, −0.0004]** | 316k |
| K24 early (42,496–43,008; 87–99B) − S8X2 at matched edges (46,592–47,104; 89–93B) | +0.0009 [−0.0002, +0.0021] | 308k |
| K24 early (43,904–44,416; 120–133B) − S8X2 (50,944–51,456; 123–128B) | +0.0002 [−0.0011, +0.0014] | 294k |
| K24 (late source, 46,400–46,592) − S8X2 (46,464–46,592) | −0.0005 [−0.0011, +0.0002] | 177k |

**By iteration**, where K24 early and D8M use nearly the same roots, the sign follows D8M's own wobble rather than any steady advantage:

| Same iterations, K24 early − D8M | Difference [95% interval] | Paired games |
| --- | ---: | ---: |
| 41,600–42,112 | −0.0007 [−0.0014, −0.0001] | 294k |
| 42,496–43,008 (D8M's best window) | **+0.0021 [+0.0011, +0.0030]** | 230k |
| 43,264–43,776 (D8M's post-jump drift) | **−0.0017 [−0.0027, −0.0006]** | 260k |
| 44,032–44,544 | −0.0007 [−0.0016, +0.0003] | 316k |
| All 27 common snapshots, 41,216–44,544 | −0.0003 [−0.0009, +0.0004] | 230k |

Over the whole run, at the same iterations and roughly the same roots, the two arms are indistinguishable. K24 early spent about 2.2 times the training time to get there.

**By training time** (bottom right of the figure), K24 early levelled at about 0.087 roughly 117 minutes after the fork (65B edges). By then, 96–121 minutes in, D8M was already in its best window near 0.0857. K24 early then held its level while D8M rose after 63B and came back to about 0.087. So per minute it is no better: it may be steadier, but it has not gone lower.

**Reading.** Five recipe changes from the same D8M lineage (W16, F480, L6, S8X2, K24 early) now end in the same 0.086–0.088 band. K24 early isolates the two-suffix change best, because roots and rows match D8M. Its result is that cutting continuation noise in each expanded claim's value does not lower the floor and hardly changes the fit statistics. This makes continuation variance an unlikely main cause. The candidates that remain are the ones this note and the [frozen fitting audit](2026-10-18_13-05-13_69_claim_early_vs_late_frozen_regret_fit.md) left open: hidden-hand and own-action sampling noise, the small fit batch, network capacity (see the [capacity and hardware proposal](2026-10-19_00-48-10_69_claim_network_capacity_and_gpu_choice.md)), and the average-policy fit. The depth-one CALL evaluator may also resolve less than these differences need: windows within one arm move by up to 0.002.

The late-source K24 arm has only four snapshots and is not interpreted further. S8X2 stays paused at 51,608 and K24 at 46,593, with checkpoints kept. K24 early was still training at iteration 44,615 when these scores were taken. It later stopped at 44,672 (138.9B edges); that last snapshot, 0.0875, does not change the reading.
