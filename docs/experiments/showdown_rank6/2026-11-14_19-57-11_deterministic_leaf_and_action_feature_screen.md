# Deterministic leaves, shallow games and action-value features

## Question

The [matched fitting study](2026-11-14_19-17-24_half_call_baseline_matched_fitting.md) found that learning a correction to a fixed half-CALL/half-best-action-then-CALL baseline beat learning a correction to immediate CALL. Can further cheap game calculations improve the representation or replace learned leaves?

User authorized a bounded screen, then further research guided by the results while away. GPU B (58333403) is used; production B12 remains paused. GPU A remains stopped. No new rental or destructive storage changes.

## Final summary, 14 November approximately 22:00 UTC

The finite research sequence is complete. **The strongest prediction result is a fresh two-action/then-CALL game plus a learned correction.** On the same held-out fresh ply-four panel, action-feature correction gives RMSE 0.07814; adding shallow values as inputs gives 0.04964; also using them as the residual offset gives **0.02875**. The last comparison uses identical inputs and paired seeds. Most of the gain occurs at more advanced claims, even though all these positions are at ply four.

The computational shortcut is unresolved. Reusing a fixed profile, selecting similar profiles, or solving a small menu is much faster but loses substantial accuracy. Shallow pretraining alone brings only a small benefit. A cheap network-free repeated resolver scores **48.17% balanced wins against hybrid152k**; four times more CFR updates does not improve it. This is a useful baseline, not evidence of lower exploitability or a new best policy.

Nine correctness tests pass. Compact results, logs and figures are local; models and large caches remain on GPU B. GPU A stays stopped; B's production learner stays paused after the completed finite experiments. No indefinite run was launched.

## Three comparisons

1. **Action features.** Half-mixture offset in both arms. Add, for each acting hand, its best-versus-runner-up gap, best-versus-CALL gap, fraction of actions within 0.1 utility of best, and six category maxima. The control receives zeros in these extra slots, so network sizes and initial parameters match. These are legal decisions conditional on public beliefs and own hand, never the actual opposing hand.
2. **Joint shallow game.** Two free actions, followed by forced CALL. Both players optimize with ordinary alternating CFR+, at 128, 512 and 2,048 updates. Measure exact restricted-game best responses as well as agreement with saved deeper targets. This differs from the earlier unilateral-reply test, which held P1 fixed.
3. **Network-free search.** Two-action block search with the half-mixture itself as the leaf evaluator. Compare with the matched learned half-mixture correction, using the same search budget, fixed opponent and trajectory uniforms. This is a small gameplay screen, not an exploitability measurement or canonical comparison with the much larger production search budget.

The half-mixture uses current PBS ranges and blockers. It is refreshed on every query. For learned search, only the residual is cached between refreshes; the deterministic offset stays fresh. The baseline-only agent still resolves on subsequent blocks: it does not literally execute the leaf forecast for the remainder of the game.

## Fitting protocol

- Same frozen B12 replay and 953 fresh ply-four labels as the previous study; 129 early labels have 4,096-update teachers.
- Public-history split: hash folds 2–7 training, 0 calibration, 1 held-out reporting. This diagnostic panel has been inspected before; it is not a new independent test population.
- 89,115 training, 15,537 calibration and 14,964 test PBS rows; the fresh test subset has 127 rows.
- Two paired seeds, 20,000 Adam updates each arm, batch 1,024, identical sampling stream, same Huber loss and learning-rate schedule as before.
- 20% fresh sampling share; hand weighting is 90% posterior plus 10% counterfactual floor.
- 5,370 inputs in both arms, versus 3,156 in the preceding half-offset model. Report both calibration-selected and final-budget checkpoints.

## Implementation and checks

- `scripts/pbs_deterministic_features.py`: the extra action envelopes and equal-size feature control.
- `scripts/pbs_simple_leaf_search.py`: isolated solver adapter; does not change production behavior.
- `scripts/run_pbs_half_baseline_fit.py --action-screen`: finite fitting screen.
- `scripts/run_pbs_simple_leaf_screen.py`: queued after fitting using the existing exclusive GPU lock.
- `tests/test_pbs_simple_leaves.py`: three passing CPU checks. Vectorized baseline matches explicit legal policy evaluation for both seats with blockers and sparse ranges, including rectangular hand spaces. Restricted solver values match generic-tree evaluation and its tiny-game exact restricted gap is below 0.25 percentage points after 512 updates. Learned serving agrees with direct model inference.

The restricted game's utility matrices are fixed, so it does not need CFR-AVG neural finite differences. Baseline-only and learned-half search use the existing modified CFR-AVG semantics: linearly sampled current profile plus its matching average-profile beliefs. The new adapter uses highest float32 matmul precision and the existing stable finite-difference/advantage routines. This does not establish that all long neural-backed solves are numerically insensitive.

## Artifacts

On GPU B, under `/root/liars_poker/`:

- `artifacts/pbs_action_features_20261114/`: paired fits, models, per-row errors, logs and status.
- `artifacts/pbs_simple_leaf_screen_20261114/`: GPU parity gates, shallow solve comparisons, fixed-opponent trajectories and logs.

Only compact results will be copied to the laptop. Candidate model checkpoints stay on the VM.

## Results log

19:57 UTC: feature fitting is in progress; shallow solver and gameplay screen queued behind it. Results and the choice of follow-up will be appended here.

### Completed first screen, 20:07 UTC

![Action features, deterministic baselines and small gameplay screen](../../figures/pbs_deterministic_screen_20261114.png)

**Action features helped further.** Two-seed held-out fresh-ply-four RMSE fell from 0.08305 to **0.07814** (5.9%). Paired public-history bootstrap delta is −0.00491, 95% interval **[−0.00907, −0.00050]**. P1: 0.05049 → 0.04764; P2: 0.10604 → 0.09971. This is target-prediction evidence, not a win-rate interval. Four full 20,000-update fits, including feature construction and scoring, took **513 seconds**.

The raw joint shallow-game baseline was unexpectedly strong:

| Value source | Fresh combined RMSE | P1 RMSE | P2 RMSE | Solve seconds, all 127 PBSs | Mean restricted-game gap |
|---|---:|---:|---:|---:|---:|
| Immediate CALL | 0.27003 | 0.17551 | 0.33915 | — | — |
| Fixed half mixture | 0.14538 | 0.10105 | 0.17905 | — | — |
| Two free actions, then CALL; 128 updates | **0.08887** | 0.05564 | **0.11270** | **1.82** | 0.09977% |
| Same; 512 updates | 0.09458 | **0.05538** | 0.12176 | 7.19 | 0.01141% |
| Same; 2,048 updates | 0.09589 | 0.05572 | 0.12363 | 28.70 | 0.00160% |

Building all solver batches added 0.91 seconds total. The 2,048-update worst restricted gap was 0.00736%. This is near equilibrium **inside the truncated game**; it is not a full-game safety or exploitability guarantee. The deeper reference targets are also approximate outside the terminal teacher zone. More convergence on a biased truncated game can worsen agreement with those targets.

GPU captured/eager value differences were zero in the 32-update gate for CALL, half-only and learned-half modes. Four CPU tests pass, including vectorized feature parity.

### Initial gameplay check

Two-action blocks throughout, 256 updates, 64 independently randomized trajectories per seat, full hidden-hand integration at terminal histories, same trajectory uniforms for both candidates. No control variates were fitted on these small samples. Opponent: frozen hybrid152k. The learned candidate is the earlier half-offset fit, **without** the new action features.

| Leaf evaluator | P1 wins, 95% CI | P2 wins, 95% CI | Total time |
|---|---:|---:|---:|
| Half mixture only, no network | 45.11% [41.77, 48.44] | 37.27% [33.27, 41.27] | 163 s |
| Half mixture + learned correction | 46.69% [43.20, 50.19] | 39.93% [36.50, 43.35] | 198 s |

Both are below this opponent, particularly as P2. The intervals are too wide to establish the correction's gameplay gain. These low-budget two-action agents are not the canonical four-ply-opening, thousands-of-updates production policies. Removing the network saved about 18% here, not an order of magnitude: fresh action-value contractions and local solves still cost time.

### Chosen follow-up

Given the strong raw shallow values, build their 128-update values once for the frozen fitting dataset, then compare learning corrections to **half** versus **shallow**, with identical inputs (including both baselines and the successful action features). Tune batches on the same 128 PBSs, including larger sizes, before building the cache. The cache is resumable and contains no new sampled payoff targets. This isolates the residual parameterization; it does not yet make nested shallow solves cheap enough to deploy at every leaf.

Artifacts: `artifacts/pbs_shallow_offset_fit_20261114/` on GPU B. The cache is roughly 0.5 GiB; paired fits use the same full 20,000-update budget. Production training remains paused.

### Joint shallow baseline plus correction, completed 20:29 UTC

Computed 128-update restricted-game values for all **119,616 saved PBSs**. A same-work batch sweep tested 8, 16, 32, 64 and 128 PBSs: the early/middle test peaked at batch 16 (66.2 PBS/s), with larger batches used for smaller later trees. The full cache took about 12.5 minutes; four subsequent matched fits took **496 seconds**.

Both arms receive **identical 5,862 inputs**: the successful action features, half-mixture values, and the joint shallow-game values. Only the residual offset changes. No new full-game payoff targets were generated.

| Fresh held-out prediction | Half offset | Joint shallow offset |
|---|---:|---:|
| Combined RMSE | 0.04964 | **0.02875** |
| P1 RMSE | 0.04344 | **0.02011** |
| P2 RMSE | 0.05514 | **0.03533** |

Paired whole-history bootstrap difference: **-0.02089 [-0.02595, -0.01622]**, a 42.1% reduction with the same inputs. Both shallow-offset seeds selected update 7,000 by calibration; both half-offset seeds selected 20,000. The previous action-feature-only result was 0.07814, so supplying the shallow values also helped substantially before changing the offset.

This is promising evidence that much of the value function can be expressed by a small game calculation, leaving an easier correction to learn. It remains agreement with saved approximate targets, rather than proof of better full-game decisions. In particular, calling a fresh 128-update solve at every leaf of a large search could erase the computational benefit.

Follow-ups therefore test (i) how few shallow updates suffice, and (ii) a **frozen shallow policy** per last claim, evaluated under current PBS weights. The second option compiles each fixed policy profile into a small payoff matrix: subsequent values need matrix contractions, not another local solve. Its strategy no longer adapts to each PBS, so accuracy must be measured.

The added gameplay check exposed a final-claim edge case: the generic two-action adapter attempted to maximize over an empty reply array. It now returns the sole legal CALL directly. Existing completed fitting and initial gameplay results were unaffected. A regression test checks both seats and sampled/average policy outputs. The broader test suite also checks fresh baseline inference in deeper trees.

Artifacts: `pbs_shallow_offset_fit_20261114/{cache.pt,fit/}`; cheaper-budget follow-up `pbs_shallow_budget_20261114/`; gameplay and full-opening timings `pbs_deterministic_followup_20261114/`. Compact numerical summaries are copied to the laptop; large caches and models stay on GPU B.

### Cost checks and cheap baseline selection, 20:45 UTC

The full four-ply opening has 919,311 nodes and 814,385 nonterminal frontier positions. Measured 16-update opening time was **36.64 s** for half-offset correction, **46.75 s** with action features; peak allocation was 21.43/21.50 GiB. Linear extrapolation gives about 20/25 minutes for 512 updates, but those longer timings were **not measured**. This makes repeatedly nesting a 128-update baseline solve at every frontier position an unattractive deployment route.

The cheap shallow-baseline curve used 118 calibration and 127 test PBSs. Its selection rule was fixed before looking at the curve: choose the smallest of 8, 16, 32, 64 or 128 updates within 15% of the 128-update **calibration** RMSE.

| Shallow updates | Calibration RMSE | Fresh test RMSE | Seconds for all 245 PBSs |
|---|---:|---:|---:|
| 8 | 0.24499 | 0.24314 | 0.175 |
| **16, selected** | **0.12563** | **0.12290** | **0.329** |
| 32 | 0.10009 | 0.08389 | 0.636 |
| 64 | 0.10678 | 0.08299 | 1.251 |
| 128 | 0.11260 | 0.08887 | 2.482 |

The selected 16-update cache for all 119,616 positions took **124 s**, including its batch sweep and persistence, versus about 12.5 minutes at 128 updates. Its matched correction fits are running. Raw-value accuracy and restricted-game convergence are distinct quantities; the lower-budget raw RMSE being competitive does not mean it solves the truncated game equally well.

Additional tiny gameplay screen, same hybrid152k opponent:

| Resolver | Updates | Trajectories/seat | P1 wins, 95% CI | P2 wins, 95% CI | Seconds |
|---|---:|---:|---:|---:|---:|
| Two free actions, then forced-CALL leaves; no network | 512 | 128 | 46.81% [42.84, 50.77] | 47.45% [43.82, 51.08] | **44.5** |
| Half + correction + action features | 256 | 64 | 48.09% [44.09, 52.10] | 41.48% [37.49, 45.46] | 320.8 |

These rows differ in budget and sample count. They motivate a larger **independent**, paired-seed check of the cheap CALL-leaf resolver at 512 and 2,048 updates (1,024 trajectories per seat each), rather than a strong ranking claim from this pilot. That check is queued behind the baseline studies. No hybrid action probabilities enter these searches; hybrid152k is only the evaluation opponent.

The frozen-policy baseline test follows the 16-update fits. For each last claim it solves a 128-update two-action game under neutral reach factors, compiles its legal average policy into a chance-weighted payoff matrix, and subsequently reweights that fixed profile at every queried PBS. For this symmetric 5v5 game the other seat uses its mirrored profile. This is about **32 MiB**, independent of the number of PBS queries. Tests compare the matrix evaluation with direct tree evaluation at new dense and sparse beliefs in both seats. A correction fit runs only if fresh calibration RMSE is below the predeclared 0.22 screening threshold.

### Cheaper fits and the range-adaptation test, 21:01 UTC

![Follow-up accuracy, baseline compute and the opening-frontier breakdown](../../figures/pbs_deterministic_followup_20261114.png)

The 16-update baseline plus correction reached **0.05760** combined fresh-test RMSE, versus **0.06417** for its identical-input half-offset control. Paired difference: -0.00657 [-0.01089, -0.00237]. P1: 0.04374 to 0.02894; P2: 0.07951 to 0.07615, with the P2 difference interval crossing zero. Four fits took 512 seconds. This is useful but clearly below the 128-update baseline plus correction (0.02875), especially for P2. Faster raw-baseline evaluation does not preserve all of its usefulness as a learned residual offset.

**Do not conflate history depth and latest claim.** All 127 fresh reporting positions are at public ply four. The following breakdown is by latest-claim index, not by which ply the network sees:

| Latest claim index | Test positions | Action-feature model, no shallow inputs | Half offset, with 128-update values in inputs | Shallow 128 offset, identical inputs |
|---|---:|---:|---:|---:|
| 0–22 | 11 | 0.05178 | 0.04950 | 0.04859 |
| 23–44 | 25 | 0.11788 | 0.07332 | 0.04868 |
| 45–55 | 26 | 0.08401 | 0.05163 | 0.02149 |
| 56–68 | 65 | 0.05752 | 0.03557 | 0.01091 |

Thus the very large aggregate gain does **not** establish a major improvement at low-claim opening frontiers. The full change there is 0.05178 to 0.04859, not just the smaller offset-only difference. It is strongest where fewer legal raises remain. There is, however, a material improvement in the much larger historical ply-four set too: 0.09425 for action features alone, 0.07188 with shallow inputs, and 0.05447 with the shallow offset as well.

The frozen single-profile shortcut failed its accuracy gate:

- Built all policy matrices in **14.10 seconds**, stored size **31.86 MiB**.
- Evaluated all 119,616 PBSs in **0.0518 seconds**, with current ranges and blockers.
- Direct-policy versus compiled-matrix parity error: 5.4e-7.
- Fresh calibration RMSE **0.26163**, test **0.25615**; P2 test error **0.33139**.
- The predeclared calibration gate rejected a subsequent correction fit, avoiding spending fitting compute on this arm.

This isolates a real limitation: compiling one profile is fast, but adapting that profile to the actual public ranges matters. It is not evidence that the current ranges were omitted from evaluation—they were included exactly.

Two bounded follow-ups are queued after larger network-free gameplay scoring:

1. **Training-only pretraining.** Same deployable action-feature network in both arms, 40,000 updates each, two seeds. Control sees deeper targets throughout; curriculum sees cached 128-update shallow targets for 20,000 updates, then deeper targets for 20,000. Same persistent Adam, initialization, sample stream and schedule. This adds **no** nested solving at inference.
2. **Small range-aware policy library.** Up to eight representative *training-only* public ranges per last-claim/actor key, solved once; compare nearest-profile and smoothly mixed-profile values. Prototypes and mixture temperature use no calibration/test rows or value labels. Missing train keys use a neutral profile. A correction fit is gated on calibration RMSE below 0.16. This checks whether much of the adaptation can be retained without doing a new solve for every query.

Artifacts: `pbs_shallow_curriculum_20261114/` and `pbs_prototype_baseline_20261114/`. The experiments remain finite; original B12 training is paused. Eight unit checks pass, including compiled payoff parity at new sparse/dense beliefs and fixed-matrix leaf solving against generic-tree evaluation.

### Larger independent gameplay check, completed 21:20 UTC

![Larger no-network gameplay check and measured cost](../../figures/pbs_simple_gameplay_20261114.png)

New seed 141949, **1,024 independent trajectories per seat per policy**, exact hidden-hand integration at terminal histories. Common action/search uniforms across policies allow paired differences. No evaluation opponent was used to construct these policies. All searches use two-action blocks, followed by another solve if the game continues.

| Leaf forecast | CFR+ updates per solve | P1 wins, 95% CI | P2 wins, 95% CI | Balanced wins, 95% CI | GPU time |
|---|---:|---:|---:|---:|---:|
| Forced CALL | 512 | 46.323% [44.918, 47.728] | 50.017% [48.742, 51.293] | **48.170% [47.221, 49.119]** | 4.94 min |
| Forced CALL | 2,048 | 46.326% [44.927, 47.726] | 49.856% [48.568, 51.143] | **48.091% [47.140, 49.042]** | 19.04 min |
| Fixed neutral-range shallow profile | 512 | 46.802% [45.388, 48.215] | 45.782% [44.226, 47.338] | **46.292% [45.241, 47.343]** | 4.01 min |

The paired balanced improvement from quadrupling updates is **-0.079 percentage points [-0.441, +0.282]**. This rules out a large gain from this particular budget increase at this fixed horizon and opponent. It says nothing about the benefit of more updates with a better continuation model or deeper game. The compiled neutral-profile baseline loses **1.878 pp [0.847, 2.910]** overall relative to CALL leaves, mostly as P2 (-4.235 pp [-6.174, -2.296]).

The no-network resolver is therefore a useful inexpensive benchmark, not a replacement for the strongest learned search. These are fixed-opponent wins, **not exploitability**.

Compact trajectories, paired analysis and figure source: `artifacts/pbs_call_precision_20261114/`, `scripts/analyze_pbs_simple_games.py`.

### Additional bounded library test

Alongside nearest/smooth profile lookup, the prototype study tests a **small Bayesian menu game**. Each player chooses a saved shallow strategy conditional on its own hand; the other player's actual hand is never available to that choice. Exact cross-play payoff matrices are compiled for every pair of saved strategies. Alternating CFR+ then only updates roughly 246 x 8 menu probabilities per player. This is a restricted strategic game, rather than similarity-based selection of one common profile.

The probe uses 16, 64 and 256 menu updates on the same 118 calibration/127 test PBSs. It records the exact menu-game best-response gap, raw value error and runtime. This gap certifies only the menu game. Tests verify cross-profile values against direct game-tree evaluation in both seats, plus an independent 2x2 zero-sum game with analytical value -1/7. Nine correctness tests now pass. The GPU also checks captured/eager parity.

This extension asks whether we can keep useful range adaptation while replacing the much larger shallow-game action arrays with small dense matrix operations. It has not yet been adopted as a production leaf evaluator.

### Can cheap inference retain the shallow solve's benefit? Completed 21:37 UTC

**Pretraining helps only modestly.** Four matched 40,000-update cold fits took 988 seconds in total. The control used deeper saved targets throughout; the curriculum used shallow-game targets for the first 20,000 updates and deeper targets for the remainder. Both deploy exactly the same half-offset/action-feature network, without needing an inner shallow solve at inference.

| Fresh held-out metric | Deeper targets throughout | Shallow pretraining, then deeper targets |
|---|---:|---:|
| Combined RMSE | 0.07794 | 0.07511 |
| P1 RMSE | 0.04638 | 0.04581 |
| P2 RMSE | 0.09998 | 0.09583 |

Paired combined difference: **-0.00283 [-0.00568, +0.00010]**. Historical ply-four error is essentially unchanged (0.09158 versus 0.09173); ply-six/eight improve slightly. This does not reproduce the large benefit of supplying fresh shallow values at inference. More fitting alone also does little: the 40k control's 0.07794 is close to the earlier 20k action-feature result, 0.07814.

**Similarity-based reuse fails.** Up to eight training-only range prototypes per last-claim/actor key took 12.0 seconds to solve/compile; evaluating their fixed profiles across all 119,616 PBSs took 0.31 seconds. Nearest-profile fresh test RMSE was **0.35417**, smooth-mixture RMSE **0.25952**. Neither passed the calibration gate for subsequent fitting. Current range weights and blockers were used exactly in both cases; the policies themselves were fixed.

**Solving over the library recovers part of the loss.** Each player selects among its saved strategies conditional on its own hand, using current ranges. These are cross-play payoffs, not just the original paired profiles:

| Menu CFR+ updates | Fresh calibration RMSE | Fresh test RMSE | Time for 245 PBSs | Mean restricted-game gap |
|---|---:|---:|---:|---:|
| 16 | 0.14415 | 0.13187 | 0.092 s | 0.15596% |
| 64 | 0.14821 | 0.13132 | 0.149 s | 0.02829% |
| 256 | 0.15141 | 0.13152 | 0.543 s | 0.00721% |

These are warm solve timings, excluding construction/CUDA capture; the library is compiled once. Captured/eager parity was exact. The small game is cheaper than the full shallow game, but its value predictions remain substantially less accurate than fresh full shallow solves (roughly 0.083 at 32/64 updates). More convergence inside a restricted menu does not repair missing strategic options. The first version lacks an independent always-CALL menu choice, so a final bounded follow-up adds that and a neutral-range profile explicitly.

### CALL-floor audit: a target issue as well as a fitting issue

Only the **acting player's** equilibrium value is bounded below by its immediate-CALL value. A finite or otherwise suboptimal policy can legitimately score below that floor. Therefore this is an equilibrium-oriented diagnostic, not proof of an implementation bug, and no predictions or targets were clamped.

On the 127 fresh test positions, using the existing 90% posterior / 10% counterfactual hand weights and seed 141920 selected models:

| Source | Weighted hand mass more than 0.001 below CALL | Mean positive shortfall, signed utility |
|---|---:|---:|
| Saved teacher targets | 13.26% | 0.00124 |
| Raw half mixture | 0.00% | approximately zero |
| Original B12 network | 38.29% | 0.00872 |
| Half-offset correction | 36.25% | 0.00769 |
| Action-feature correction | 35.54% | 0.00760 |
| Shallow 128 + correction | 33.40% | 0.00264 |
| Shallow-pretrained correction | 34.40% | 0.00665 |

The frequency statistic is sensitive to a small threshold: the shallow correction often misses the floor by a tiny amount, while reducing the average magnitude substantially. Teacher shortfalls concentrate in the lower/middle latest-claim buckets; their mean is almost zero in the advanced buckets. This strengthens the case for improving early-frontier teachers and monitoring structural consistency, alongside fitting. Simply reproducing every teacher label more precisely cannot eliminate a limitation already present in those labels. Independently flooring one head would also break the joint zero-sum consistency unless done carefully.

Artifacts: `pbs_shallow_curriculum_20261114/fit/`, `pbs_prototype_baseline_20261114/`, `pbs_baseline_call_floor_20261114/`. Their logs and numerical summaries were downloaded as a **433 KiB** archive and SHA256-verified; data caches, fitted models and compiled libraries remain on GPU B.

### Final menu check and interpretation

![Final baseline, curriculum and structural-error comparisons](../../figures/pbs_deterministic_final_20261114.png)

Adding an explicit always-CALL strategy for both players and a neutral-range shallow profile produces at most ten options per private hand. The 64-update menu solve takes **0.165 s for 245 PBSs**, with calibration/test RMSE **0.15114 / 0.13239**. At 256 updates the test RMSE is 0.13254. Thus the missing CALL option was not the explanation for the earlier menu's value error. This is a limited policy-library construction, not a verdict on all possible strategy menus.

A launch-argument check caught the detached wrapper dropping the new optional flags: its first 27-second attempt repeated the original menu test. The wrapper now forwards the full argument list. The valid results are in `pbs_prototype_callmenu_v2_20261114/`, explicitly recording `include_call=true` and `include_neutral=true`. The repeated control remains preserved under `pbs_prototype_callmenu_20261114/`; none of the earlier fits or gameplay results were affected. Updated tests verify that the added CALL row equals the exact immediate-CALL payoff against every opposing menu option; GPU captured/eager value parity remains zero.

## What I would pursue next

1. **Use the joint shallow calculation where its cost can be shared or bounded.** The value function becomes substantially easier to learn once both players' local strategic choices are represented. A practical follow-up should measure a solver that incorporates those extra actions into one retained local game, rather than rerunning an independently converged inner solver at every outer iteration. Later roots are a better first deployment target; opening-frontier gains at low claims remain small and uncertain.
2. **Strengthen and protect actual opening-frontier supervision.** This study's large aggregate gain must not hide the low-claim subset or the finite teacher's own CALL shortfalls. Compare stronger labels on the PBSs actually queried by the four-ply opening, while keeping terminal solves for sufficiently small tails. Fitting and teacher convergence need separate measurements.
3. **Keep the half-offset model as the inexpensive learned candidate.** Action features help modestly but also raise measured search cost; pretraining brings no decisive gain. Use measured playing strength per unit compute to decide whether those features belong in a longer run. All current fits use a reused frozen diagnostic panel and need a fresh policy-generated distribution before promotion.
4. **Retain CALL-leaf search as a cheap benchmark.** It gives a useful non-neural comparison in roughly five minutes at 1,024 trajectories per seat. Increasing its iterations alone is low priority after the paired 512-versus-2,048 result.

The main lesson is that a small strategic calculation can remove much more prediction burden than simply fitting the same network longer. But its **range adaptation** matters: fixed-policy reuse is fast precisely because it gives that up. The next implementation should preserve that adaptation while sharing solving work, then be judged by full-game decisions rather than frozen-label RMSE alone.
