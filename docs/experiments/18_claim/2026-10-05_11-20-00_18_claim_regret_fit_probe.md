# 18-claim: how much should one regret fit move the network? (probe)

**Status: complete (5 October 2026), with a signed follow-up the same day ([below](#signed-follow-up-towards-or-away-from-the-ideal-update)).** A CPU-only probe on a live checkpoint, run to choose the regret-fit settings for the [regret-network ablations](2026-10-05_06-00-00_18_claim_regret_network_ablations.md).

## Summary

- **Question.** Each iteration, the regret network takes 24 Adam steps (batch 1,024, learning rate `1e-3`) towards new targets. Is that too few steps, too many, or the wrong step size?
- **Method.** Take arm O's checkpoint at iteration 13,000. Generate one iteration's regret targets exactly as training does. Then refit from the **identical starting state** with different settings: 0–384 steps, learning rates `1e-3` to `3e-5`, batches of 1,024 or 4,096. Each setting uses two fit seeds, at the scheduled K (10,816) and at K=16,384.
- **Findings.**
  1. **One iteration's update is tiny.** Before any fitting, the network is already within **0.25%** of the new targets at the sets visited this iteration. Cumulative regrets are the sum of 13,000 increments, and one more barely changes them.
  2. **The current fit adds more noise than signal.** 24 steps at `1e-3` move the outputs by 0.5–1.8%, two to seven times the needed change. They leave the policy little closer to its target, or further away. Results also vary wildly between fit seeds.
  3. **A lower learning rate fixes most of this at the same cost.** 24 steps at `3e-4` or `1e-4` get about half way to the target policy, against 12% for the current recipe, and disturb other sets less.
  4. **More steps help the visited sets but disturb the rest, especially for player 2.** At sets not visited this iteration, which hold most of what a best responder can reach, each extra step adds drift. A table would leave those sets unchanged.
- **Interpretation.** This is a plausible mechanism for the network's flatter slope against samples:
  - the size of a real update shrinks roughly like 1/t;
  - the disturbance from a fixed-learning-rate Adam fit does not;
  - so late in training, fitting noise swamps the CFR+ signal, which a table adds exactly.
- **Signed follow-up.** The drift measures above say how much the policy changed, not whether the change was right. The follow-up compares each fit with the update a perfect table would make in expectation, computed exactly.
  - **Player 1:** at a lower learning rate the network's changes at unvisited sets are **good generalisation**. At `1e-4` and below it closes about a third to a half of the way to the ideal there, where a table closes none.
  - **Player 2:** at those sets its changes **move away from the ideal in every setting**. Lower learning rates and fewer steps only reduce the harm.
  - **The current recipe moves both players away from the ideal,** at visited and unvisited sets alike.
- **Consequence.** The regret-network ablations replace "more steps" with **learning-rate arms**: one decaying like t^−½ and one like 1/t, both with 24 steps. More steps hurt player 2, so the 96-step arm is dropped.

![Policy distance to the new target at visited sets, and drift elsewhere, by steps and learning rate](../../figures/experiment_cfr_plus_18_regret_fit_step_probe.png)

*K=10,816, iteration 13,000, mean of two fit seeds. Top: total variation between the network's regret-matched policy and the policy of the new targets, weighted by visits. Lower is better; the dotted line is before fitting. Bottom: policy change at sets **not** visited this iteration, weighted by own reach × chance, where a table would change nothing. Solid lines are batch 1,024, dashed batch 4,096; the current recipe is solid red at 24 steps.*

## Method

- **Checkpoint:** `cfr_plus_18_neural_recipe_ablations/.../O/latest_checkpoint.pt` at iteration 13,000. It was read on CPU, with the running arm untouched. Network, Adam state and policy all come from the checkpoint.
- **Targets:**
  - one iteration (13,001) of the batched traversal, with call averaging, as in training;
  - then aggregate then clip;
  - player 1: 133,538 rows over 3,584 distinct sets; player 2: 27,303 rows over 670 sets (K=10,816).
- **Fits:** `DeepCFRPlusTrainer._train_model`, unchanged, from the same network and optimizer state each time. Only the step count, learning rate and batch differ.
- **Measures, per player:**
  - **at visited sets:** relative absolute error against the targets, how far the outputs moved, and the total variation between regret-matched policies (network against target), all weighted by visits;
  - **at sets not visited:** total variation between the policy before and after the fit, under two weightings:
    - **on-policy** (own reach × chance × opponent reach);
    - **own reach × chance**, which is what a best responder faces, since it chooses its own reach.

Code: [`probe_cfr_plus_18_regret_fit_steps.py`](../../../scripts/probe_cfr_plus_18_regret_fit_steps.py), [`summarize_cfr_plus_18_regret_fit_step_probe.py`](../../../scripts/summarize_cfr_plus_18_regret_fit_step_probe.py), [`plot_cfr_plus_18_regret_fit_step_probe.py`](../../../scripts/plot_cfr_plus_18_regret_fit_step_probe.py). Data: [`cfr_plus_18_regret_fit_step_probe_20261005`](../../data/cfr_plus_18_regret_fit_step_probe_20261005). The full run took about 35 minutes on 16 CPU threads.

## How to read the measures

At a visited set I, let:
- **N₀(I, a)** be the network's output before the fit (its stored cumulative regret);
- **Y(I, a) = relu(N₀(I, a) + ḡ(I, a))** be the target, where ḡ is this iteration's mean sampled advantage.

**Y is exactly what a table would store.** A perfect fit moves the network from N₀ to Y at visited sets, and changes nothing anywhere else.

- **Relative error** = Σₐ |N − Y| / Σₐ |Y|, visit-weighted.
  - Before fitting it is |Y − N₀| / |Y|, the size of this iteration's update relative to the stored regret: **0.25%**. That is how far the outputs need to move.
  - A perfect fit takes it to 0.
- **Moved** = Σₐ |N_after − N₀| / Σₐ |Y|. A perfect fit moves exactly 0.25%, all in the right direction. Any movement beyond that is in wrong directions.
- **Policy distance to target** = total variation between the regret-matched policies of N and Y.
  - Before fitting (0.00126 for player 1) it is the size of this iteration's correct policy update.
  - "Share achieved" = 1 − after / before.
- **Drift elsewhere** = the policy change at sets not visited this iteration. A table makes none.

Worked example, player 1, K=10,816:

| | Moved | Relative error after | Policy distance after | Share of the policy update achieved |
| --- | ---: | ---: | ---: | ---: |
| Needed (perfect fit) | 0.25% | 0 | 0 | 100% |
| **Current: 24 steps, `1e-3`** | **0.47%** | **0.38%** | **0.00111** | **12%** |
| 24 steps, `1e-4` | 0.24% | 0.14% | 0.00065 | 48% |
| 24 steps, `3e-5` | 0.19% | 0.16% | 0.00078 | 38% |

- **The current recipe** moves almost twice as far as needed and ends further from the target than it started. Its policy gets 12% of the way.
- **At `1e-4`** the outputs move about the right amount, and the policy gets about half way: four times the correct progress at the same cost.
- **At `3e-5`** the outputs move too little.

## Results

**Where the mass is.** Sets not visited in this iteration hold only **0.03%** (player 1) and **0.3%** (player 2) of on-policy reach. But they hold **72%** and **85%** of own-reach weight. A best responder chooses which of them to reach, so changes there matter for exploitability even though the current policy rarely goes there.

**Selected settings, K=10,816** (mean of two fit seeds):

| Steps | lr | Batch | P1: relative error at visited sets | P1: policy distance to target | P2: relative error | P2: policy distance | P2: drift elsewhere (own reach) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | – | – | 0.25% | 0.00126 | 0.25% | 0.00146 | 0 |
| **24** | **`1e-3`** | **1,024** | **0.38%** | **0.00111** | **0.61%** | **0.00136** | **0.00147** |
| 24 | `1e-3` | 4,096 | 0.17% | 0.00062 | 0.31% | 0.00089 | 0.00115 |
| 24 | `3e-4` | 1,024 | 0.14% | 0.00060 | 0.18% | 0.00085 | 0.00067 |
| 24 | `1e-4` | 1,024 | 0.14% | 0.00065 | 0.17% | 0.00083 | 0.00048 |
| 24 | `3e-5` | 1,024 | 0.16% | 0.00078 | 0.19% | 0.00103 | 0.00034 |
| 96 | `1e-3` | 1,024 | 0.76% | 0.00211 | 0.72% | 0.00119 | 0.00196 |
| 96 | `3e-4` | 1,024 | 0.09% | 0.00042 | 0.13% | 0.00061 | 0.00097 |
| 96 | `1e-4` | 1,024 | 0.09% | 0.00044 | 0.12% | 0.00069 | 0.00071 |
| 384 | `1e-4` | 1,024 | 0.06% | 0.00034 | 0.09% | 0.00045 | 0.00121 |

The bold row is the current recipe. Player 1's drift elsewhere is smaller throughout (0.0002–0.0003, except at `1e-3`).

**At K=16,384** the current recipe is worse still. Relative error is 1.7% (player 1) and 1.5% (player 2) after fitting, against 0.24% and 0.21% before. The policy distance grows 3.5× and 2× respectively. Seeds range from 0.9% to 2.5%. At `3e-4` or `1e-4` with 24 steps, K=16,384 behaves like K=10,816: relative error 0.13–0.15%, policy distance 0.0006–0.0008.

**What the numbers say:**
1. **The step size is the problem, not the number of steps.**
   - At `1e-3` with batch 1,024, outputs move 0.47% (player 1) and 0.67% (player 2) to make a change of about 0.25%.
   - The result depends heavily on the fit seed: 0.35–0.85% at K=10,816 and 0.9–2.5% at K=16,384 after 24 steps.
   - A batch of 4,096 helps at `1e-3`, by averaging gradient noise. At lower learning rates it adds little.
2. **`1e-3` is too large here, `3e-5` too small, and the best value lies in `1e-4` to `3e-4`.**
   - With 24 steps, both halve the policy distance to the target compared with the current recipe, at the same cost, and drift less elsewhere.
   - At `3e-5` the fit moves too little: outputs change 0.12–0.19%, short of the 0.25% needed.
   - **Between `3e-4` and `1e-4` this probe cannot choose.** `3e-4` gets slightly closer at visited sets (player 1 0.00060 against 0.00065). `1e-4` drifts less elsewhere (player 2 0.00048 against 0.00067). The two measures use different weightings, so there is no exchange rate between them; only a training run can say which matters more.
3. **More steps trade visited-set accuracy for drift elsewhere.**
   - At `1e-4`, going from 24 to 96 to 384 steps cuts player 2's distance to target from 0.00083 to 0.00069 to 0.00045.
   - But its drift elsewhere grows from 0.00048 to 0.00071 to 0.00121.
   - With the current recipe, player 2's drift elsewhere (0.0015) is **as large as an entire correct update** (0.0015). It is repeated every iteration, at sets the update was not about.
4. **Player 2 is hit hardest.** Its visited sets are few (670 against 3,584), so fits generalise from little data onto the rest of its strategy.

## Interpretation

**A mechanism for the flatter slope.**
- CFR+ regrets accumulate, so one iteration's increment shrinks relative to the stored value, roughly like 1/t.
- An Adam fit at a fixed learning rate moves the network's outputs by a roughly fixed amount, whatever the size of the intended change.
- Early in training the update is large and the fit's noise is small beside it. By iteration 13,000 the noise is two to seven times larger than the update.
- A table adds each increment exactly, which would explain why tables keep falling at about roots^−0.58 while the network flattens to about roots^−0.32 ([comparison](../../explainers/claim_exact_reference_comparison.md)).

**It also fits two earlier observations:**
- **Teacher forcing (T in [N/T](2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md)) did worse.** Refitting to a large, growing table value each iteration is exactly the "big fit for a small change" this probe shows to be noisy.
- **Neural runs got worse late.** The ratio of fitting noise to signal keeps growing with t, and grows faster still as K ramps up (K=16,384 is worse than 10,816 at `1e-3`).

**Limits.**
- One checkpoint, one iteration, one point in training. Early on, when updates are relatively large, `1e-3` may well be right. That argues for a learning rate that **decays** with iteration, not a constant low one.
- "Drift elsewhere" is a change, not a measured error. Some of it may be useful generalisation. But a table makes no change there, and the change is as large as a real update.
- Whether a better single fit adds up to better exploitability over thousands of iterations needs a training run.

## Consequences for the regret-network ablations

- **Replace arm S (more steps) with learning-rate arms:**
  - **L:** learning rate 1e-3 × min(1, (1,000 / t)^½). That gives `1e-3` up to iteration 1,000, `3.2e-4` at 10,000 and `2.2e-4` at 20,000, inside this probe's best range. 24 steps, unchanged cost.
  - **LS:** the same schedule with 96 steps. That trades visited-set accuracy against drift; it costs about 0.2 s more per iteration late.
- **Keep W and R.** A wider network or a different target might also change how much each step disturbs other sets. R's direction head may be less sensitive to the shrinking increment, since a small increment hardly changes the direction.
- **For 30 claims:** if L wins, the 30-claim run needs the same decay. The current 30-claim recipe uses `1e-3` throughout.

## Signed follow-up: towards or away from the ideal update?

**Why.** "Drift elsewhere" measures how much the policy changes at unvisited sets, but not whether the change is right. A table changes nothing there. That isn't the goal, though: a network that **generalises** should change those sets in the right direction. This is what matters at 30 claims, where most sets are never visited.

**The ideal update.** Under our sampling, a perfect table changes each set in expectation by p × its exact update, where p is the chance the set is visited in this iteration's K roots. For every set of the player:
1. **Exact conditional advantage** g_exact(I, a) under the current policy. This comes from one full-tree pass: the current policy's continuation values, averaged over the opponent's hands weighted by deal × the opponent's reach. It uses the traversal's payoff units, +1 for a win and −1 for a loss.
2. **Visit chance** p(I) = 1 − (1 − q)^K, where q is the chance that one root reaches I (deal × the opponent's reach; the traverser expands all its own actions).
3. **Ideal policy** = regret matching on relu(relu(N₀) + p · g_exact).

**Signed measure.** "Share of the way to the ideal" = 1 − d_after / d_before, where d is the own-reach-weighted total variation to the ideal policy.
- **1** means the fit lands on the ideal; **0** means no progress; **negative** means the fit moved the policy away.
- It is reported for visited and unvisited sets separately.
- For reference, the **table update** (the sampled targets at visited sets, no change elsewhere) is scored the same way. At unvisited sets it is 0 by definition.

**Validation.** At sets visited at least 20 times, the mean per-visit sampled increment, before aggregation and clipping, matches g_exact with correlation **0.997–0.999** and regression slope **1.000–1.003**, for both players and both K. Two earlier attempts at this check were wrong, and so was an earlier drift weighting:
- **Units:** the traversal scores ±1, not win probability.
- **The check:** it compared increments after clipping, which is biased.
- **The weighting:** the first sweep's own-reach weights left out how common each hand type is, so its drift columns are slightly off. Its visited-set columns are unaffected.

**Run.** Arm O's checkpoint at iteration 14,500 (K=12,032, and K=16,384). Learning rates `1e-3`, `3e-4`, `1e-4` and `3e-5`; 24, 96 or 384 steps; batch 1,024; two fit seeds each. Data: `probe_O_signed.json` and `probe_O_validation_65k.json` in the [data folder](../../data/cfr_plus_18_regret_fit_step_probe_20261005).

![Share of the way to the ideal update, by learning rate and steps, for visited and unvisited sets of each player](../../figures/experiment_cfr_plus_18_regret_fit_signed_probe.png)

*K=12,032, mean of two fit seeds, own-reach weighted. The dashed grey line is what a table update achieves on the same iteration (0 at unvisited sets).*

**Selected values** (share of the way to the ideal, own-reach weighted; K=12,032, with K=16,384 in brackets):

| Fit | P1 visited | P1 unvisited | P2 visited | P2 unvisited |
| --- | ---: | ---: | ---: | ---: |
| Table update | +0.60 (+0.53) | 0 | −0.06 (−0.33) | 0 |
| **Current: 24 steps, `1e-3`** | **−0.29 (−1.83)** | **−0.15 (−1.92)** | **−0.15 (−0.67)** | **−1.17 (−3.49)** |
| 24 steps, `3e-4` | +0.14 (+0.23) | +0.44 (+0.14) | +0.05 (0.00) | −0.49 (−0.73) |
| 24 steps, `1e-4` | +0.23 (+0.36) | +0.33 (+0.43) | +0.07 (+0.05) | −0.26 (−0.31) |
| 24 steps, `3e-5` | +0.23 (+0.31) | +0.35 (+0.36) | +0.05 (+0.05) | −0.25 (−0.23) |
| 96 steps, `1e-4` | +0.30 (+0.39) | +0.48 (+0.52) | +0.11 (+0.10) | −0.47 (−0.43) |
| 384 steps, `1e-4` | +0.27 (+0.33) | +0.47 (+0.56) | +0.12 (+0.08) | −1.03 (−0.79) |

**What it shows:**
1. **At this point in training, the current recipe does more harm than good.** For both players, at visited and unvisited sets, the policy after the fit is further from the ideal than before it. Doing nothing would have been better this iteration. At K=16,384 it is much worse.
2. **With a lower learning rate, player 1 generalises well.** At `1e-4` and below, it closes **about a third to a half** of the way to the ideal at unvisited sets (+0.33 to +0.56), which a table cannot do at all. At visited sets it reaches +0.23 to +0.39, behind the table's +0.53 to +0.60.
3. **Player 2 doesn't generalise.** At unvisited sets every setting moves it away from the ideal. The harm shrinks with the learning rate (−1.17 at `1e-3`, about −0.25 at `1e-4` to `3e-5`) and grows with steps (−0.26, −0.47, −1.03 at 24, 96, 384 steps with `1e-4`).
   - At visited sets even the **table** does badly for player 2 (−0.06, −0.33). Player 2's sets are few, about 500–600 per iteration, and many are visited only rarely, so sampled updates are noisy.
   - The network is about as good as the table there, slightly better at lower rates.
4. **Choice of learning rate at iteration 14,500:**
   - `1e-4` to `3e-5` is best for player 2 and as good as anything for player 1.
   - `3e-4` is noticeably worse for player 2 (−0.49 at unvisited sets).
   - So the decay should reach about `1e-4` or below by this point. A t^−½ schedule from `1e-3` at iteration 1,000 gives `2.6e-4` here, too high. A 1/t schedule gives `6.9e-5`, inside the best range.
5. **More steps:** they help player 1 a little and hurt player 2 a lot. Not worth it in this form.

**Consistency with earlier runs.**
- Player 2's share of exploitability rose late in several runs. This probe shows player 2's regret network actively degrading its strategy at unvisited sets on every fit.
- Arm P (more player-2 data) and features (better inputs for generalisation) both target exactly this. Arm P's verdict will be informative.

**Limits.** One checkpoint (iteration 14,500 of arm O), one iteration's fits. Shares are noisy across fit seeds at `1e-3`, and stable at lower rates. Exploitability over a training run is still the test.

**Consequence for the regret-network ablations.** Replace L/LS with two decay schedules at 24 steps:
- **L½:** 1e-3 × min(1, (1,000 / t)^½);
- **L1:** 1e-3 × min(1, 1,000 / t), floored at `3e-5`.

Drop the 96-step arm. Consider per-player settings later if player 2 still lags.
