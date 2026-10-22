# 69 claims: averaging weights and the late-training plateau

**Status (22 October):** Experiment 1 is complete. Experiment 2 and its larger-update continuations are complete or paused, not running in the original seven-arm cycle. The results through D8M, W16, F480 and L6 are in the [plateau-fork report](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md); the later suffix/CALL and batch/LR tests are linked from the [69-claim neural CFR+ recipe](../../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md). The sections below preserve the original hypotheses and launch plan.

**Experiment 2 results (17 October, updated 12:07 UTC):** D (1M edges, 120 steps) reached 0.115 after 3B extra edges against the control's 0.127; LR and fitting-step changes did nothing measurable. Larger-update forks kept improving in steps: D4M (4M edges) reached 0.091 at 33B extra edges, and D8M (8M) matches it per edge at lower cost. The root-normalisation question above matters now: with t barely changing late in training, the O4 average is close to a plain average over all edges; the last 1B holds about 3% of it. See [plateau forks](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md#7-overnight-the-levels-break-again).

**Experiment 1 result:** At 5,000 fitting steps, proportional-to-weight sampling (P) matched the current weighted fit (W). Unit weighting (U) lowered depth-one discovered exploitability from 0.13084 to 0.12872, but its paired 95% interval for the difference, [-0.00425, +0.00001], includes zero. None clearly breaks the late plateau. [Full results and interpretation](#results-frozen-average-fit).

![Experiment 1: discovered exploitability by fit steps and fitting time](../../figures/cfr69_average_weight_exploitability.png)

![Experiment 1: paired differences from the weighted control](../../figures/cfr69_average_weight_paired_differences.png)

## What we need to find out

The unit-regret-weight runs improved substantially, then flattened near **0.13 depth-one CALL-leaf discovered exploitability**. A2 reached about 0.131 at 3B nominal edges and 0.136 at 4B; A3 reached about 0.131 at 3.5B. The subsequent A2 LR drop to `3e-4` recovered to roughly 0.130 but did not clearly establish a new downward trend. These are approximate responder scores, not exact exploitabilities or evidence of a mathematical floor.

There are two different explanations worth separating:

1. **The average we publish is poorly fitted or poorly estimated.** More regret training could improve the underlying sequence of policies without improving the published O4 network much.
2. **The policy sequence itself has stopped improving.** Smaller optimizer steps or more data between policy updates could help, but simply continuing the same process may not.

The first experiment changes no traversal, regret state, or historical policy sequence. The second changes the learning process from one shared late checkpoint. This is more informative than making several unrelated tweaks and hoping one works.

Background: [unit-weight screen](2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md) and [recipe-space discussion](../../explainers/69_claim_unit_weight_recipe_space.md).

## Why do O4 weights serve a purpose?

They are not the same intervention as the regret weights that we recently removed.

In the GPU traversal, a strategy record contains the **non-traversing player's current action distribution**. Its stored weight is currently:

```text
iteration weight / probability that the traverser's sampled expansion retained this path
```

The iteration weight is `t` for the current linear-averaging recipe. The inverse-path factor corrects for strategy records being collected through selectively expanded opposing actions. Neither is the action-value `1/p` correction used inside regret targets; that correction remains unchanged in every experiment here.

The intended reach-weighted average at one information set is:

```text
sum over iterations [time weight × player's own reach × current strategy]
-----------------------------------------------------------------------
sum over iterations [time weight × player's own reach]
```

Sampling that player's actions supplies an own-reach factor in the frequency of records. Sparse expansion by the other player adds another selection factor. Inverse-path weighting is intended to remove this extra factor, not to add opponent-policy reach to the desired average.

For example, suppose two iterations should contribute equally at an information set. Their probabilities of raising are 0.9 and 0.1, so the desired average is 0.5. If the record is retained with probabilities 0.1 and 1 respectively, an unweighted fit to the sampled records instead approaches:

```text
(0.1 × 0.9 + 1 × 0.1) / (0.1 + 1) = 0.173
```

Inverse selection weights recover 0.5 in the population calculation. At a *single* iteration, the strategy label at the same information set does not depend on the hidden opposing hand. The problem is that selection can give different iterations different amounts of influence. If selection were constant across iterations at that information set, removing it would leave its population average unchanged, though it could still change fitting emphasis across information sets.

**This explains a purpose, not a guarantee that the current estimator is good.** Large weights can make a finite reservoir and its minibatches unreliable. Unit regret weights changed the emphasis of fitting a current conditional update; unit strategy weights also change the mixture of historical policies being fitted. That different average might nevertheless play better. We should test it and describe it honestly.

Also, weights need not appear explicitly in the loss: sampling records in proportion to their weight can represent the same weighted objective. Removing loss weights this way is different from ignoring them.

### Check the estimator before claiming it is exact averaging

Trace the deployed insertion, reservoir, sampling, and fitting paths. In particular:

- Confirm that retained strategy rows are a uniform reservoir of generated rows and that no weighting is already applied during retention.
- Confirm where path correction and time weighting enter, and that neither is applied twice.
- Check root-count normalization. If iteration `t` generates `K_t` independent roots and rows carry only `t/path_probability`, their expected aggregate contribution includes `K_t`. Changing root counts may therefore change the historical averaging weights as well. Check all code paths before concluding that normalization is missing.
- Record whether the source checkpoint contains separate generation iterations and path probabilities. A stored product `t/path_probability` alone does **not** identify its two components.

Do not silently repair root normalization or reconstruct missing metadata by guessing. The initial study below deliberately uses the **existing frozen empirical objective**. Whether that objective is the desired theoretical average is a separate finding to report.

## Experiment 1: change only how the frozen average is fitted

### Source and common setup

Use the final `A2_L3_FORK` checkpoint at iteration 30,000, subject to verifying that its strategy reservoir, online average networks, and Adam states are intact. Record the resolved path, checkpoint hash, configuration, and actual counts. Keep the source read-only.

Freeze both players' reservoirs and online average model/optimizer states once. All arms start from those same states; **none starts from random weights**. The existing O4 code starts from the online average network and its Adam state, not from the previous published O4 fit. Preserve this distinction.

Use the existing network architecture, batch size 16,384, 5,000 optimizer steps per player, cosine LR `1e-3` to `1e-5`, and gradient clipping at 1.0. The 5,000-step budget and schedule were inherited from the 18-claim O4 recipe, where they beat earlier alternatives; they were **not optimized for 69 claims**. Here they are fixed to isolate the weighting intervention. Keep precision and optimizer settings unchanged. Record any nonfinite-loss retry and its lower LR; a retried arm is not an identical-schedule comparison.

Five thousand steps means 81.92M row draws per player, or about ten draws per retained row for an 8M-row buffer. That is not necessarily ten useful exposures: weight concentration and repeated draws matter.

### First inspect the weights

For each player, save the row count, total weight, weight quantiles, maximum, effective sample size `(sum w)^2 / sum(w^2)`, and the mass held by the largest 0.01%, 0.1%, and 1% of weights. Measure minibatch effective sample size under the current sampler too.

Break these down by public-history depth where recoverable from the encoding. Only report generation-time or inverse-path breakdowns if that metadata actually exists. Do not interpret every large stored weight as an extreme path correction: it also contains a time factor.

Low effective sample size would support a concentration problem, but would not by itself show whether the weights are wrong. A large buffer can still be a poor estimate if a few rare retained records dominate it.

### Arms

Let `w` be the existing stored weight and `CE` the soft-target cross entropy.

| Arm | Row sampling | Minibatch loss | What it tests |
| --- | --- | --- | --- |
| W: current O4 | Uniform, with replacement | `sum(w × CE) / sum(w)` within the batch | Matched reference |
| P: proportional sampling | Probability `w / total_buffer_weight`, with replacement | Plain mean CE; **do not weight again** | Fit the same full-buffer weighted objective with a different gradient estimator |
| U: unit-weight average | Uniform, with replacement | Plain mean CE | Deliberately fit a different historical average |

W uses a random minibatch denominator. Its gradient is generally not an unbiased estimator of the full-buffer weighted-objective gradient. P's raw gradient has that property; subsequent clipping and Adam remain nonlinear. P is not guaranteed to have lower variance or better policy quality.

U removes **both** components of the stored weight unless they are separately available. It therefore cannot establish that only inverse-path weighting was unnecessary. Include U because the practical question matters, not because unit regret weights proved it theoretically correct.

Before the full fits, test all samplers on a tiny synthetic buffer. Verify sampling frequencies and the expected gradients against a directly computed full-buffer objective. As a cheap diagnostic, also compare uniform sampling with the **fixed full-buffer mean weight** as denominator. This separates random-denominator effects from sampling effects without requiring a fourth long fit initially.

Build P's weighted-sampling data structure once per player. Do not scan eight million weights afresh at every optimizer step. A float64 cumulative-weight array with inverse-CDF sampling is sufficient; verify zero-weight handling and numerical accuracy. Sampling is with replacement in all arms.

### Measurements and evaluation

- Save loss, gradient norm, clipping frequency, elapsed fitting time, and sampling concentration at regular fitting steps. Report both the original weighted objective and the unit-weight objective on the **same fixed audit rows** for all arms. Use fixed full-buffer normalization for the weighted audit, not a new minibatch ratio.
- The reservoir has already trained the online network. These audit rows are not unseen validation data. Include weight-stratified coverage with correct aggregation weights; do not call low training loss proof of generalization.
- Save fitted policies at 1,000, 2,000, and 5,000 steps. Evaluate 5,000-step endpoints first; retain intermediate policies for investigating convergence without repeating fits.
- Evaluate the existing published O4 policy as the historical reference. Reuse its existing evaluation only when the policy hash and evaluator configuration match. A newly reproduced W policy needs its own evaluation unless identical.
- Use the existing depth-one CALL-leaf evaluator with the same indexed random games across candidates and both seat streams. Save per-game outcomes and report **paired differences** as well as individual 95% intervals. Account for any actual clustering in the evaluator rather than treating correlated rows as independent.
- Start with a fixed 10,000 games per seat per endpoint. Then evaluate all three endpoints to roughly the existing 65,000-per-seat precision. Treat the first look as preliminary, not as a significance-based stopping rule. A second fit seed is a follow-up for a promising result, not a substitute for adequate scoring.

Plot discovered exploitability against fit steps and fitting seconds, with a logarithmic score axis and confidence intervals. Plot paired score differences on a linear axis, since they can be negative. Include loss and weight-concentration plots separately; do not infer policy improvement from loss alone.

### What would the outcomes mean?

| Observation | Interpretation and next action |
| --- | --- |
| P materially beats W | The current O4 fitting estimator is a bottleneck. Confirm on a second frozen snapshot before adopting it broadly. This does not prove the reservoir itself is accurate. |
| U beats both weighted arms | Changing the average's weighting helps empirically. Investigate time versus path weighting before calling this a corrected estimator or changing global defaults. |
| Weighted loss improves but score does not | Better fitting of this objective is not enough; the objective, data coverage, or underlying policy sequence may be limiting. |
| All are close near 0.13 | This particular fitting/weighting intervention did not break the floor. It does not rule out reservoir sampling error or limited average-network capacity. Proceed to Experiment 2. |

A useful win is a paired score reduction of about 0.005 or more, supported by the interval, or a clear continued downward trend. Smaller gains can be real, but do not describe them as solving the plateau.

**Optional longer fit:** only if loss and policy results warrant it, continue the most promising weighted arm for another 5,000 steps. Save and restore its *fitted model and Adam state*, not just the policy. Use a new gentle cosine segment from `1e-4` to `1e-5`; label this a continuation schedule, not a 10,000-step version of the original cosine. The source reservoir remains frozen. This tests incomplete fitting without paying for a fresh random-network fit.

## Experiment 2: late-stage update allocation and learning rate

Use the same iteration-30,000 source checkpoint for all arms. Start only after choosing one O4 recipe from Experiment 1; use it identically across these arms. If there is no clear winner, retain current O4 rather than changing defaults on a tie.

| Arm | Nominal own-claim edges/iteration | Regret LR | Regret steps/player | Online strategy steps/player |
| --- | ---: | ---: | ---: | ---: |
| C: unchanged continuation | 200k | 3e-4 | 24 | 6 |
| F: more regret fitting | 200k | 3e-4 | 48 | 6 |
| D: larger updates, matched fitting per edge | 1M | 3e-4 | 120 | 30 |
| M: intermediate update size | 500k | 3e-4 | 60 | 15 |
| L: smaller optimizer steps | 200k | 1e-4 | 24 | 6 |
| LF: smaller LR plus more fitting | 200k | 1e-4 | 48 | 6 |
| DL: larger updates plus smaller LR | 1M | 1e-4 | 120 | 30 |

Keep full/8/8 expansion, recursive Q256, unit regret weights, batch 4,096, cumulative conditional targets, and all other settings fixed. Retain optimizer state and do not reset cumulative regrets or historical strategy data.

D deliberately increases both roots and fitting per iteration by about fivefold. At equal nominal edges, C and D have the same total regret row draws and online strategy steps, but D makes fewer policy updates using larger datasets. The 30 online strategy steps prevent its warm-started O4 network receiving five times less online fitting per edge. This is an **update-allocation comparison**, not a claim that only one primitive parameter changed.

At current late-stage sizes, C generates roughly 8k–13k regret rows/player and draws 98,304 fitting rows/player each iteration. D should generate roughly five times as many rows and draw 491,520. Verify actual counts: multiplying edges by five does not guarantee exactly five times as many unique records or the same difficulty of fitting them.

More roots mostly visit new information sets. They provide more coverage and more samples of the population update; they do **not** automatically remove variance in each individual action-corrected target or eliminate clipping bias.

### Budget and scheduling

Run sequentially in priority order **C, F, D, M, L, LF, DL**, adding **1B nominal edges per arm per cycle**; after DL return to C and continue until manually paused. One block is 5,000 iterations at 200k edges/update, 2,000 at 500k, or 1,000 at 1M. Publish O4 and save rolling resumable state every 0.5B nominal edges. Training runs on one GPU; the separate evaluator scores arriving O4 policies continuously. Preserve the source checkpoint and each fork's rolling state and logs.

Q fitting remains every 100M intended edges: every 500, 200, or 100 iterations for the 200k, 500k, and 1M arms respectively, with the same steps per Q fit. Avoid inadvertently giving one arm extra Q fitting because it runs more iterations or takes longer.

Use the first 1B per arm as an initial screen, not a fixed stopping rule. The cyclic queue keeps each arm progressing beyond 2B unless manually paused. Do not discard the control solely because its first point is flat. An unchanged continuation is necessary to attribute a recovery to an intervention.

Before D's main run, check generated rows against regret-buffer capacity and report any dropped/replaced rows. Increase capacity if needed to retain the intended current-iteration dataset, and include the memory cost. Do not silently turn this into another buffer-overflow experiment. Smoke-test finite losses, realized edges, cadence, and checkpoint/resume without modifying the source.

### Interpretation and comparisons

- L versus C tests whether a smaller regret LR unlocks progress from the same state. F versus C tests more fitting at fixed update size. LF tests their interaction.
- M and D versus C test larger, less frequent updates at matched nominal fitting work per edge. DL tests whether lower LR matters in the large-update regime. D's 120 consecutive fitting steps can behave differently from five separate 24-step updates; that difference is part of the experiment.
- Plot score against **additional actual sampled edges**, training seconds, and total wall time including O4/checkpoints. Also show iteration counts and realized roots/edges per iteration. Do not equate edges with hardware time.
- Record the strategy-weight/root-normalization audit from Experiment 1. Larger root batches and fewer iterations can change the weighting of post-fork policies relative to the shared historical prefix. Do not attribute every published-average difference solely to regret-data quality.
- Keep the same evaluator and paired scoring protocol. Improvement against this responder is useful; lack of improvement is not repaired merely by choosing a stronger responder that produces larger scores.

If none breaks the floor, we have ruled against these specific remedies, not proved neural CFR+ cannot scale. The next structural question is whether sparse, clipped, bootstrapped targets support a steadily improving policy sequence at all. That would justify a target/traversal intervention rather than another near-identical LR sweep. Earlier 18-claim teacher-forcing and OENS results do not establish recursive prediction error as the cause at 69 claims.

## Implementation handoff and reporting

Relevant existing code:

- `liars_poker/algo/neural_cfr_plus_gpu.py`: strategy-record path probabilities and insertion weights.
- `liars_poker/algo/deep_cfr_plus.py`: iteration weighting and online fitting.
- `liars_poker/algo/deep_cfr.py`: device reservoir retention and sampling.
- `scripts/run_cfr_plus_18_neural_o4_cpu.py`: frozen-input export and O4 fitting; despite its name, reused by these experiments.
- `scripts/run_cfr_plus_69_sparse_adaptive.py` and the allocation-screen runner: training configuration, edge budgets, and Q schedule.

Implement sampler choice explicitly; retain the existing default until results justify a change. Save the frozen input once, small policy snapshots for every arm, fitting logs, evaluation rows, and enough optimizer state for the selected continuation. Do not copy a multi-GB reservoir for every fitted policy or transfer it repeatedly between VMs.

Verify VM jobs and free space before changing this run, following `REMOTE_EXPERIMENTS.md`. The launched queue reuses the existing trainer and evaluator VMs; no new instance was rented.

### Live continuation setup (16 October)

The seven-arm queue runs from the iteration-30,000 `A2_L3_FORK` checkpoint. Its recipes are in `scripts/cfr69_plateau_fork_arms.json`; the launcher is `scripts/start_cfr69_plateau_forks.sh`. The trainer writes rolling states and logs under `artifacts/cfr69_plateau_forks_20261016/` on the 5090 VM. It publishes only O4 policies to the evaluator VM, not multi-GB trainer checkpoints. The evaluator focuses on C, F, D, M, L, LF and DL and continues scoring when there is no new snapshot. The existing dashboard on port 18783 has a **Plateau forks** view. Pause the training queue by creating `artifacts/cfr69_plateau_forks_20261016/PAUSE`; it finishes the current iteration and saves a checkpoint.

Before launch, a real D fork ran two iterations, including a checkpoint/resume. It used 120 regret and 30 online strategy steps, 1.01M then 0.99M sampled edges, finite losses, and 40.7k/65.0k regret rows for the first iteration—well below the 8M-per-player capacity. Desired adaptive microbatches stayed at 512/752 and effective batches matched; neither collapsed to 1. The fork schedules Q for iteration 30,100 (100M intended edges), rather than inheriting the source's 500-iteration cadence. The smoke fork was removed after verification; the source checkpoint was not modified. This establishes operational viability, not policy quality.

The adaptive-batch controller now keeps its *desired* batch independent of a temporarily small root count when reverting a slower trial. Effective batches still cap at actual roots. This prevents a one-root iteration from permanently setting the desired batch to one; a regression test covers the case. The live C arm started at iteration 30,000 with desired batches 512/752, and subsequent fork processes load the fixed controller.

The first live C O4 policy (iteration 32,500) was published, received, and scored on the evaluator while training continued past iteration 33,800. The publisher sends a roughly 9 MB policy archive rather than the rolling checkpoint. To view the dashboard from Windows, run `scripts/tunnel_cfr69_unit_overnight.ps1` and open `http://127.0.0.1:18783/`, then choose **Plateau forks**. The queue and evaluator remain running; these first operational checks are not outcome comparisons.

C completed its first 1B-nominal-edge block at iteration 35,000, published both scheduled O4 snapshots, and the queue started F without manual intervention. At 46,000 games per seat, C's 32,500 snapshot had depth-one CALL discovered exploitability 0.1300 [0.1255, 0.1346]; this is an interim lower-bound estimate, not evidence of improvement or a final exact exploitability result. The evaluator continues increasing precision while newer snapshots take priority.

### Initial reservoir audit

The frozen source has 8M retained strategy rows for each player. The first weight audit found:

| Player | Effective weighted rows | Fraction of 8M | Weight held by largest 1% of rows |
| --- | ---: | ---: | ---: |
| 1 | 170,658 | 2.13% | 30.0% |
| 2 | 222,978 | 2.79% | 32.2% |

This establishes substantial weight concentration. It does not say whether weighting is theoretically wrong or whether P/U will score better. Full distributions and depth breakdowns are in the VM run's `manifest.json`.

Implementation: `scripts/run_cfr69_average_weight_study.py` prepares a single frozen input, audits weights, fits W/P/U from identical online model and optimizer states, saves matching 1,000/2,000/5,000-step policies, and scores them using common indexed games. `scripts/start_cfr69_average_weight_study.sh` and `scripts/start_cfr69_average_weight_eval.sh` launch the fit and initial scoring in separate tmux sessions. The run root is `artifacts/cfr69_average_weight_study_20261016/` on the existing 5090 VM. On that VM, inspect `run.log`, `evaluate.log`, `fits/*/training.jsonl`, and `evaluations/*/*/summary.json` for progress. `report` writes `results.json`; plotting also works on a machine with Matplotlib.

The common fit seed is 47017. The historical O4 publication used a snapshot-derived seed (47031 for iteration 30,000), so W reproduces its *method* from the same source state rather than its exact random draws. Paired W/P/U comparisons use the same source, seed, and game indices.

### Results: frozen average fit

All three arms used the same frozen iteration-30,000 reservoir and online network/optimizer state. The 5,000-step endpoints were scored on 65,000 matched indexed games per seat with the depth-one CALL-leaf responder. Lower discovered exploitability is better.

| Arm | Discovered exploitability (95% CI) | Paired difference from W (95% CI) | Fit time, both players |
| --- | ---: | ---: | ---: |
| W: current weighted minibatch objective | 0.13084 [0.12695, 0.13473] | Reference | 89 s |
| P: proportional-to-weight row sampling | 0.13109 [0.12721, 0.13497] | +0.00025 [-0.00089, +0.00140] | 149 s |
| U: uniform rows, unit weights | 0.12872 [0.12489, 0.13255] | -0.00212 [-0.00425, +0.00001] | 85 s |

P matches W within a narrow paired interval despite optimizing the full-buffer weighted objective with a different sampling estimator. It costs more time here. The initial 10,000-game look suggested a larger U gain (-0.00460); the prespecified 65,000-game pass reduced that estimate to -0.00212, with the paired interval narrowly including zero. This is a possible small improvement, **not** evidence that removing average weights breaks the roughly 0.13 floor. The historical published O4 policy scored 0.13031 at 77,000 games/seat; W uses a different random fit seed, so it is a method reproduction, not a bitwise policy reproduction.

The fitting audits moved in the expected directions. At 5,000 steps, player 2 weighted cross-entropy was 0.13209 (W), 0.13171 (P), and 0.13437 (U); unit-weight cross-entropy was 0.27159, 0.27157, and 0.26669, respectively. These are training-reservoir audits, not held-out quality measures. Better optimization of the weighted objective did not improve the responder score. U changed the *average being fit* by dropping both historical time and inverse-path weights, so this experiment cannot identify which component matters. The 1,000- and 2,000-step policies were also scored at 10,000 games/seat; no paired difference from W had a 95% interval excluding zero at either step. This single frozen checkpoint and fit seed do not settle later-stage averaging in general.

![Fixed-reservoir fitting loss audits](../../figures/cfr69_average_weight_loss_audit.png)

![Stored average-weight concentration by depth](../../figures/cfr69_average_weight_by_depth.png)

## Follow-up: larger-update mechanism (16 October)

The initial matched continuations give a reason to pursue update size. At 3B **additional nominal sampled own-claim edges** from the common iteration-30,000 checkpoint, D (1M edges/update, 120 regret and 30 online-strategy steps, LR `3e-4`) scored 0.11286 [0.10864, 0.11707] against depth-one CALL, versus C's 0.12703 [0.12327, 0.13078] at 200k edges/update and 24/6 steps. Measured training time was 188.7 versus 200.9 minutes, excluding O4/checkpoint overhead. F, which doubled regret steps at C's 200k edge target, scored 0.12555 at 3B and took 228.0 measured minutes. M (500k edges/update, 60/15 steps) and DL (D's 1M target with LR `1e-4`) have not yet reached a precise 3B-edge endpoint. These comparisons favor D but do not identify whether the gain comes from the larger dataset per update, the longer fit per update, fewer policy updates, or changed weighting of post-fork policies in the average. They are lower-bound responder scores, not exact exploitability.

The next rotation finishes **M and DL at 3B additional nominal edges**, then stops both. C, F, L and LF do not receive further training; their logs, checkpoints and evaluation results are retained. D continues from iteration 33,000. The three new arms fork from **D's saved iteration-33,000 checkpoint**, so their comparisons are paired continuations of D's trained state, not independent forks from the original iteration-30,000 A2 source:

| Arm | Edges/update | Regret / online-strategy steps | Regret LR | Purpose |
| --- | ---: | ---: | ---: | --- |
| D | 1M | 120 / 30 | `3e-4` | Continued reference. |
| D24 | 1M | 24 / 6 | `3e-4` | Test whether D needs its extra per-update fitting. |
| D10 | 1M | 120 / 30 | `1e-3` | Test whether D's LR is too low for the larger update. |
| D2M | 2M | 120 / 30 | `3e-4` | Test a still larger update **without increasing fit steps**. |

Each arm publishes O4 every 0.5B nominal edges and rotates after 1B. Q refitting remains every 100M **intended** edges: 100 iterations at 1M, 50 at 2M. The adaptive traversal microbatch controller, unit regret-record weights, full/8/8 expansion and 8M-per-player replay capacities are unchanged. Compare actual sampled edges and full wall time as well as intended edges and training minutes. D2M does half as many fit steps *per edge* as D, so its comparison tests the practical larger-update recipe, not pure data scaling with matched fitting.

The trainer uses `scripts/run_cfr69_plateau_followup.sh` and the updated `scripts/cfr69_plateau_fork_arms.json`; the same policy-only publisher and evaluator root remain in use. The dashboard's **Plateau forks** view includes historical and new arms. Any apparent gain should be checked against a stronger responder before calling it a lower exploitability floor.

**Launch check:** M completed iteration 36,000 and DL iteration 33,000. The initial D24 and D10 continuations accidentally used the original A2 iteration-30,000 checkpoint. Training and evaluation were paused; those outputs were quarantined and excluded from comparisons. The corrected rotation cycles D24, D10, D2M and D from D's iteration-33,000 state. A preliminary D2M operational smoke update from the earlier checkpoint sampled 2,007,897 own-claim edges, completed 120/30 fitting steps with finite results, used 11.09 GiB peak allocated GPU memory, and saved a resumable zstd checkpoint; this does not constitute a 33,000-source policy result.

The restarted D24 manifest confirms `fork_iteration: 33000` and points to the pinned D checkpoint; its training log advanced past iteration 33,000. D10 and D2M use that same pinned source when their turns in the rotation arrive. The evaluator queue is running with D24, D10 and D2M in its focus list; the stale D24 evaluation was moved out of the active result tree.
