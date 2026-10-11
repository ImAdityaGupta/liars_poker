# 18 claims: partial opponent and traverser action expansion

**Status: initial pilot and both follow-ups complete.** This experiment is about sampling **actions during traversal**, not opponent hands for [call averaging](../30_claim/2026-10-08_15-20-00_30_claim_call_value_hand_sampling.md). The estimator and its VR-MCCFR extension are explained [without mathematical notation](../../explainers/partial_action_expansion_and_vr_mccfr.md).

## Question

Can we spend less work expanding our claims, and instead spend some of that work reducing noise from opponent actions, while improving the **average policy's exact exploitability per training hour**? The long-term motivation is 69 claims: full own-action expansion becomes expensive there, yet choosing only claims favoured by a fallible regret network could prevent recovery from mistakes.

The present GPU code fully expands our legal claims in the 18- and 30-claim runs, samples one opponent action conditional on the dealt opponent hand, and optionally caps our claim expansion with top-regret-plus-random selection. It does **not** implement partial opponent expansion. Do not treat the proposed arms as results from existing runs.

## Prediction and what each outcome means

- If one likely opponent action plus a sampled remainder improves exact exploitability at fixed roots and fixed time, opponent-action sampling noise matters enough to justify the extra branches.
- If it improves only at fixed roots but loses at fixed time, the variance reduction does not pay for its traversal cost.
- If prioritised own claims reduces cost without degrading fixed-time exploitability, it is a credible route to larger games. If it hurts despite correct inclusion weights, the extra variance, smaller number of visited deeper infosets or neural-target fitting may be the cause.
- If the combination wins only after adding a good action-value baseline, spending branches alone was not sufficient; variance reduction was the important ingredient.

## Stage 1: fixed-policy estimator check

Use a saved 18-claim policy and a small set of its frequently reached information sets. For each deal and public history, compare estimated opponent-node values against an enumerated reference under the **same frozen policy**. Evaluate three estimators with independent random streams and common sampled deals: (A) current one-action policy sampling; (B) top one opponent action expanded and one sample from the remaining policy mass; (C) top two expanded plus one remainder sample. Record signed error, RMSE, tail errors, expanded edges and elapsed time, separately by depth and seat. Check that mean signed errors shrink toward zero with more samples; deterministic top-only pruning is *not* an acceptable control because it is biased.

This stage tests estimator implementation and cost, not CFR+ convergence. Where full reference enumeration becomes expensive, first use the smallest exactly enumerable states and keep the reference computation outside training timing.

## Stage 2: training comparison

Keep the rest of one strong 18-claim recipe fixed: same seed or paired seeds, regret learning-rate schedule, number of fitting steps, root schedule, average-network recipe and checkpoint evaluation. Run a small factorial, adding arms only after Stage 1 passes:

| Arm | Our claims | Opponent actions | Purpose |
| --- | --- | --- | --- |
| A | Full expansion | One policy sample | Existing control |
| B | Full expansion | Top one plus sampled remainder | Isolate opponent-side integration |
| C | Top two predicted-regret claims plus two uniformly sampled remaining claims, with inclusion corrections | One policy sample | Isolate own-action saving |
| D | Same as C | Top one plus sampled remainder | Test whether work can be reallocated |

In C and D, cap own claim expansion at four per node: two highest predicted regrets plus two drawn uniformly without replacement from the rest (or all claims if fewer than four remain). `CALL` remains evaluated, not sampled away. Record each claim's inclusion probability. For opponent sampling, the top set may be selected from the current policy, but each branch is weighted by the policy **conditional on the sampled opponent hand**; the remainder is sampled from that conditional policy. Start with a single extra opponent branch. Expanding both players more aggressively risks multiplying descendant rows and exhausting memory.

Measure both **equal-root** and **equal-wall-time** curves. On the exactly evaluable 18-claim game, score saved average policies with exact exploitability, not just training losses or current-policy quality. Log cumulative roots, expanded traverser and opponent edges, traversal/fit seconds, peak memory, regret record counts, inverse-inclusion-weight ESS and maxima, and seat-specific exploitability. Include at least two independent seeds for any claim of improvement; a short single-seed pilot is only a correctness and throughput screen. A gain must persist across several checkpoints, not one noisy point.

## Stage 3: baseline follow-up, only if needed

If Stage 2 shows that action sampling is useful but noisy, compare (i) the present zero or current-deal-call baseline, (ii) a learned full-history action-value baseline, and (iii) no baseline, **holding the action-selection scheme fixed**. Test the baseline's conditional prediction error on held-out histories, but select the winner by average-policy exploitability per hour. The baseline is allowed to use both hands because it is not an acting policy. Validate the corrected estimator against the Stage 1 reference before training: a good-looking policy curve is not proof that probability corrections are correct.

Do not initially mix this factorial with 30-claim call averaging, sampled opponent hands or a changed regret-learning recipe. Those can be separate follow-ups after identifying whether either action-sampling change is valuable. If Stage 2 wins, repeat a matched-time pilot on 30 claims with the existing approximate evaluation and preserve all policies for stronger later evaluation. The 69-claim recipe is the eventual target, not the first correctness test.

## Results

### Initial baseline pilot

The first GPU pilot holds the own-claim cap at four: the top two predicted-regret claims and two uniformly sampled remaining claims, with inverse-inclusion correction. `CALL` is always evaluated. Both arms use the same seed, root schedule, regret/strategy networks, 24/6 fitting steps, aggregate-then-clip cumulative targets, and regret learning-rate schedule. They differ only in the baseline used for *unexpanded* claims: zero versus the dealt-hand terminal `CALL` value. The latter is a cheap, action-independent control, **not** a learned action-value baseline.

Each arm runs for 20 measured training minutes on one rented RTX 3090 (Vast instance 54883574, 24 GB VRAM, about $0.184/hour), with policy snapshots and exact current/average-policy exploitability at 10 and 20 minutes. A third arm fully expands our claims, with the same root and fitting schedule, to establish whether the cap itself is worthwhile. The average policy is refit from a frozen strategy reservoir before evaluation. Training is sequential on one GPU; evaluation and refit time are excluded from the training-minute axis. The runner is `scripts/run_cfr_plus_18_action_baseline_pilot.py`. The instance was stopped after a checksum-verified local policy/results backup; the 2.8 GB-per-arm rolling trainer checkpoints remain only on its stopped disk.

In parallel, `scripts/audit_cfr_plus_18_action_value_baseline.py` compiles a saved 18-claim policy, computes exact frozen-policy continuation values for every public history and hand pair, trains a small action-value predictor, and tests it on held-out hand pairs reached by simulated play. It reports the analytic conditional variance of the sampled-claim value estimator with zero, dealt-call, learned, and oracle baselines. This is an **offline estimator audit**: it does not insert the learned predictor into CFR+ training or measure opponent-action-sampling variance. Its claim-selection priorities use the frozen policy's claim probabilities, corresponding to positive-regret priority when the policy is regret matched.

The audit uses the saved `O_inverse_P` 16500-iteration average policy. It trains on 80 hand pairs (8,000 simulated deals, 24,697 reached state rows) and tests on 20 disjoint hand pairs (3,000 deals, 9,444 rows). Hand pairs are sampled uniformly rather than by deal probability. The predictor sees both hands and public claim history; it uses a 256×256 MLP fitted for 1,000 minibatches against exact action values. The variance calculation integrates over the two uniformly sampled nonpriority claims *without replacement* and the terminal-return noise conditional on each selected claim. It assumes independent continuation-rollout noise across selected actions. This is variance of a **state-value estimator**, not the full regret-target vector or the across-deal training noise.

| Baseline for unexpanded claims | Mean conditional state-value estimator variance |
| --- | ---: |
| Zero | 0.11496 |
| Dealt-hand `CALL` | 0.12551 |
| Learned action value | 0.10710 |
| Exact action value (oracle floor) | 0.10546 |

The learned predictor has held-out legal-action RMSE 0.429, yet removes about 83% of the *reducible inclusion-sampling variance* relative to zero: `(0.11496 - 0.10710) / (0.11496 - 0.10546)`. Total variance falls by about 6.8%, because most remaining variance comes from continuation outcomes even with an exact baseline. The dealt-call baseline raises variance by about 9% relative to zero in this frozen-policy audit. These figures are conditional on the audited policy and visited-state distribution; they are not exploitability results and do not yet establish an online speedup. Raw numbers and the held-out hand-pair split are in `docs/data/cfr_plus_18_action_baseline_pilot_20261008/frozen_audit.json`.

### Exact training comparison

![Exact policy scores, iteration throughput and frozen-policy baseline variance](../../figures/experiment_cfr_plus_18_action_baseline_pilot.png)

In the left graph, **solid lines are refitted average policies** and lighter dashed lines are current regret-matching policies. Exact exploitability uses a logarithmic vertical axis. The middle graph shows why equal training time is the primary comparison: the capped arms complete only about 5–8% more iterations, despite sampling roughly 35% of the own-claim edges in their logged iterations.

| Arm | Iterations at 20 min | Exact average at 10 min | Exact average at 20 min | Exact current at 20 min |
| --- | ---: | ---: | ---: | ---: |
| Full own-claim expansion | 4,043 | 0.01786 | **0.01335** | 0.06867 |
| Cap 4, zero baseline | 4,383 | 0.04256 | 0.03464 | 0.06608 |
| Cap 4, dealt-call baseline | 4,259 | 0.04000 | 0.03138 | 0.07026 |

Full expansion is roughly 2.4–2.6 times better in exact average-policy exploitability at 20 minutes. The small iteration-throughput gain from capping claims does not compensate for the noisier updates on this 18-claim game. The dealt-call baseline modestly improves the capped arm's **training result** over zero, even though it worsens the separate frozen-policy variance metric. The difference need not be contradictory: the audit uses a fixed policy and uniform hand-pair sample, while CFR+ learns under changing policies, regret targets, and a different visitation distribution. The full arm's current policy worsens from 10 to 20 minutes while its average improves, another reason to select by the average policy.

These are one-seed, short-run observations, not a conclusion that action sampling is intrinsically bad at 30 or 69 claims. The **initial** pilot did not test partial opponent expansion or an online learned baseline; those are follow-ups below. Raw per-minute logs and exact snapshot scores are in `docs/data/cfr_plus_18_action_baseline_pilot_20261008/`; the saved neural policies are in `artifacts/cfr_plus_18_action_baseline_pilot/` on the laptop.

Interpretation requires both pieces: lower offline estimator variance would justify an online implementation, but it does not establish lower average-policy exploitability. The single-seed, 20-minute training comparison is a correctness/throughput pilot; any apparent policy winner needs longer runs and more seeds.

### Opponent-action split (B and D)

The follow-up expands the opponent's most likely action and samples one action from the conditional remainder, with the corresponding probability weights. B retains full own-claim expansion; D retains C's cap of four. Both use seed 17, the same nominal root and fitting schedules as A/C, and exact evaluation of O4-refitted average and current policies at 10 and 20 measured training minutes. A small exact two-action test and GPU smoke runs checked the estimator before the long runs.

| Arm | Iterations at 20 min | Exact average at 10 min | Exact average at 20 min | Exact current at 20 min |
| --- | ---: | ---: | ---: | ---: |
| A: full own expansion, one opponent sample | 4,043 | 0.01786 | **0.01335** | 0.06867 |
| B: full own expansion, opponent split | 2,713 | 0.02255 | 0.01479 | 0.06119 |
| C: cap four, one opponent sample | 4,383 | 0.04256 | **0.03464** | 0.06608 |
| D: cap four, opponent split | 2,898 | 0.04671 | 0.03863 | 0.09476 |

The updated graph above plots these checkpoints. At the same **reported training minutes**, B is slightly worse than A and D is slightly worse than C at both checkpoints. The opponent split produces fewer CFR+ iterations. In the last five logged iterations, B spends about 0.26 seconds in traversal versus A's 0.13; D spends about 0.24 versus C's 0.13. The own-claim cap remains the larger quality loss: B is still much better than D.

There is a second cost beyond traversal time. In the final logged iteration, B emits **335,266 regret rows** versus A's **8,096**, and D emits **63,876** versus C's **4,200**. Following two opponent branches produces many more downstream traverser states. Their path-probability weights are usually small: the logged weighted ESS fraction is about 0.040 for B and 0.038 for D, versus 1.0 for A and 0.323 for C. Multiplying row count by ESS fraction gives only about 13,500 effective weighted rows for B and 2,400 for D in that iteration. This ESS is a weight-concentration diagnostic, **not** the number of statistically independent observations. The regret fitting budget was held at 24 minibatches of 1,024 rows per player, drawn uniformly from the per-iteration buffers and then weighted in the loss. Thus the split multiplied the rows to store and sample from without proportionally increasing fitting work or useful weight. This makes the run a test of the *whole fixed-budget recipe*, not a clean test of whether the split reduces a single opponent-node estimate's variance.

**Important hardware caveat:** B and D were run concurrently on one RTX 3090 to shorten elapsed time; A and C ran separately on a different RTX 3090 rental. The per-arm timer includes shared-GPU contention, so these are not clean isolated-GPU or equal-dollar fixed-time comparisons. The split may improve an update at equal iterations, but two checkpoints do not establish that: there is no matched-iteration exact evaluation. These data do not justify adding the split to the default recipe, nor do they rule out a benefit when each arm has a GPU to itself. B/D logs and policies are backed up in `artifacts/cfr_plus_18_action_baseline_followup/`, and their small result records are in `docs/data/cfr_plus_18_action_baseline_pilot_20261008/`. The completed VM was stopped, not destroyed.

### Learned action-value baseline continuation

A fresh C run reached exact average exploitability **0.03079 at 20 minutes**, versus 0.03464 in the earlier C run. It supplied a resumable checkpoint for two matched 20-to-40-minute continuations: unchanged zero baseline and a frozen learned action-value baseline. The old C checkpoint was left on a stopped, inaccessible VM, so the fresh C run was necessary for this *fork*, not for B/D. The learned predictor was fitted against exact continuation values of the fresh C **current** policy at 20 minutes; it is not updated as either continuation learns.

On that frozen C policy, the baseline audit gives mean conditional state-value estimator variance 0.15587 (zero), 0.16752 (dealt CALL), 0.15218 (learned), and 0.14571 (exact oracle), with held-out action RMSE 0.4295. The learned model reduces total conditional variance by about **2.4%** relative to zero, or about 36% of the gap between zero and the oracle. This is a smaller gain than the earlier audit on a different policy. It predicts at most a modest improvement in training, not a large rescue by itself.

![Matched C continuations: exact scores versus measured time and iteration](../../figures/experiment_cfr_plus_18_action_baseline_followup.png)

| C continuation | Iterations at 40 min | Exact average at 30 min | Exact average at 40 min | Exact current at 40 min |
| --- | ---: | ---: | ---: | ---: |
| Zero baseline | 8,288 | 0.02670 | **0.02289** | 0.05764 |
| Frozen learned-Q baseline | 8,759 | 0.03244 | 0.03013 | 0.07034 |

The learned baseline completes about 6% more iterations in the same measured training time, but its **average policy is worse at both checkpoints**. At 40 minutes its exact average exploitability is about 32% higher than the matched zero-baseline control. The result is also worse on an iteration basis: the learned branch had *more* iterations, not fewer. Current-policy quality did not give a reliable early warning; the learned branch's current policy was better at 30 minutes (0.06614 versus 0.07368), then worse at 40 minutes. The frozen-policy variance reduction therefore did not translate into a better learned average. This does not prove learned action-value baselines are generally ineffective: the tested model is frozen at the 20-minute policy, reduces only 2.4% of conditional state-value variance there, and may become stale as the policy changes.

**Takeaway.** On this one-seed 18-claim screen, neither spending extra opponent branches nor inserting this frozen Q baseline improves the metric we actually want, exact exploitability of the average strategy. Full own-action expansion remains the strongest of A/B/C/D at 20 minutes. The B/D fixed-time ranking is provisional because those arms shared a GPU, unlike A/C; repeat them in isolation if their exact hardware-normalized cost matters. For the larger games, reducing own-action expansion remains necessary, but this pilot gives no evidence that these two specific variance-reduction changes compensate for its quality loss. All final policies, audit output, and logs were checksum-backed-up locally in `artifacts/cfr_plus_18_action_baseline_followup/`; the compact result records and fork graph are in `docs/data/cfr_plus_18_action_baseline_pilot_20261008/followup/`. The resumable checkpoints were **not** copied to the laptop. Both rented follow-up VMs (`54910126` and `54912688`) are stopped, not destroyed; the dashboard at `http://127.0.0.1:18776` now reads the local backups.
