# 69 claims: regret-fit loss curves of the unit-weight arms

**Status:** diagnostic of existing logs, 15 October 2026 (data read 15:30 UTC;
figures and the Q-cadence update below refreshed 17:20 UTC, with A2 at
20,000 iterations and A3 at 7,500).
Nothing was trained for this note. Within-fit step losses are **not logged
yet**. The overnight rotation is paused, and the planned step trace (every
fifth iteration, one GPU transfer per fit) is not in the runner. Section 6
says how those traces will be read once they exist.

Arms: the three Stage A arms (W1-8, Wsqrt-8, W1-42) and the nine overnight
arms (A1–A9). Recipes and scores are in the
[recipe-space note](../../explainers/69_claim_unit_weight_recipe_space.md)
and the [overnight screen](2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md).

**In one paragraph:**
- **The mean fitting loss does not rank recipes.** Its rank correlation with
  the depth-one score across the 12 arms is 0.12. Its level is set mostly by
  target scale and noise, which differ with breadth and LR.
- **The share of the gap a fit closes does rank them.** For each iteration's
  fit, 1 − e/n is the share of the gap between the network and its targets
  that the fit removes. Its rank correlation with the score is −0.80, as is
  the movement ratio r's.
- **The unaggregated loss shows a clear sawtooth from Q refits.** Every refit
  of the recursive-Q baseline cuts the regret loss by a median 6–12%; the loss
  then creeps back up until the next refit. Refits are scheduled every
  5 measured minutes, which is about every 1,000 iterations for 24-step arms.
  Each refit costs only about 0.5 s.
- **This suggests two things:** refitting Q far more often is a cheap thing to
  test; and the wall-time Q schedule is a confound in the fit-steps
  comparison.

## 1. What is logged

Each iteration logs, for each player:

- **`regret_loss`:** the mean of the minibatch losses over that iteration's
  regret fit, from `_train_model`. Each step draws 4,096 rows from the
  iteration's regret records (about 8k for the first player and 11.5k for the
  second at full/8/8). The loss is the squared error over legal actions,
  averaged per row; regret-record weights are 1 in these arms. It is a single
  number per fit, not a curve.
- **`regret_fit_metrics`:** a before/after measurement on the iteration's
  visited information sets, as L1 sums weighted by visit count and divided
  by the total target size. **n** is the gap to the targets before the fit,
  **m** how far predictions moved, **e** the gap after the fit, and
  **r = m/n**. The share of the gap closed is **1 − e/n**.

The squared-error scale depends on how large and noisy the regret targets
are, and that differs between arms. A loss level therefore cannot be compared
across arms, only followed within one.

## 2. Mean loss, every iteration

![Mean regret-fit loss per iteration for each of the twelve unit-weight arms, both players, with Q refits marked](../../figures/regret_fit_69_loss_raw.png)

One panel per arm. Faint dots are single iterations; lines are running
medians over 101 iterations (21 for A9). Dotted verticals mark Q refits.

- **Loss falls through training in every arm,** roughly halving from
  iteration 100 to 5,000. Part of that is better baselines and part is
  shrinking per-iteration regret increments (n falls from about 0.10 to
  0.03–0.04 over the same span). It is not by itself a sign of better fits.
- **Late in training the second player's loss is below the first player's**
  in every arm except Wsqrt-8 and A9, where they are close.
- **There are no jumps at block boundaries.** Around W1-8's iterations
  500, 1,000, 1,500, 2,500, 5,000 and 7,500, which include its checkpoint
  restores, the per-iteration loss is continuous. That is consistent with
  restores keeping the optimizer state.
- **Single iterations are noisy but not erratic.** Over each arm's last
  1,000 iterations the coefficient of variation is 5–15%. Lag-one
  autocorrelation is 0.1–0.45, so most iteration-to-iteration movement is
  noise around a trend. A9 (0.92) is the exception: each of its iterations
  carries 5× the data.

### The Q-refit sawtooth

The step drops in every panel coincide with Q refits. The recursive-Q
baseline is refitted every 5 measured training minutes on 200k rows, taking
about 0.5–0.7 s. A better baseline lowers the variance of the sampled regret
targets, which shows up directly as a lower fitting loss.

Medians over refits after iteration 200, both players, comparing the 40
iterations before each refit with the 40 after (10 for A9):

| Arm | Iterations between refits | Loss after / before | Rise before next refit | Q validation MSE / zero predictor |
| --- | ---: | ---: | ---: | ---: |
| W1-8 | 981 | 0.94 | 1.01 | 0.085 |
| A1: LR 6e-4 | 1,108 | 0.88 | 1.04 | 0.108 |
| A2: LR 1e-3 | 1,132 | 0.90 | 1.04 | 0.112 |
| A3: 48 steps | 774 | 0.89 | 1.02 | 0.102 |
| A4: 96 steps | 429 | 0.94 | 1.01 | 0.077 |
| A5: LR 6e-4, 48 steps | 696 | 0.94 | 1.03 | 0.096 |
| Wsqrt-8 | 1,012 | 0.94 | 1.03 | 0.090 |
| W1-42: full/4/2 | 973 | 0.94 | 1.03 | 0.145 |
| A6: full/8/4 | 1,013 | 0.91 | 1.05 | 0.118 |
| A7: full/12/12 | **90** | **0.99** | 1.01 | **0.038** |
| A8: Q2 | 939 | 0.90 | 1.02 | 0.113 |
| A9: 1M edges | 451 | 0.88 | 1.06 | 0.122 |

- **Each refit removes 6–12% of the loss, and staleness adds back 1–6%.**
  W1-42's first full refit, at iteration 816, cut its loss by about 45%.
- **A7 is a natural check.** Its controller bug made each iteration slow, so
  the 5-minute schedule refitted Q every 90 iterations. It shows almost no
  step (0.99), and its Q fits best, with validation error 4% of the zero
  predictor's against about 10% for the others. A7 also differs in breadth,
  so this is suggestive, not a controlled comparison.
- **This confounds the fit-steps comparison.** Slower arms get more refits
  per iteration: A4 every 429 iterations and A3 every 774, against W1-8's
  981. Part of A3's and A4's lead could come from fresher baselines. It cannot
  be all of it: A1 and A2 refit *less* often than W1-8 and still beat it.

**Cost of refitting more often:** a refit every 100 iterations would add
about 5 ms per iteration, about 1.5% of a W1-8 iteration.

### Update: the sawtooth goes away on a 500-iteration Q schedule

From iteration 5,500, Codex's A2 and A3 continuations refit Q every 500
iterations (100M nominal edges) instead of every 5 measured minutes. That is
2.3× more often for A2 and 1.6× for A3. Same 40-iteration windows as above,
both players:

| Arm | Refits | Iterations between | Loss after / before | Rise before next refit | Q validation MSE / zero predictor, latest |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2, before 5,000 | 4 | 1,127 | 0.90 | 1.03 | 0.098 |
| A2, 5,500–20,000 | 29 | 500 | **0.985** | 1.01 | **0.059** |
| A3, before 5,000 | 6 | 784 | 0.89 | 1.02 | 0.083 |
| A3, 5,500–7,500 | 4 | 500 | **0.97** | 1.00 | 0.063 |

- **The steps nearly vanish,** as A7 suggested: each refit now moves the
  loss by 1.5–3% rather than 10%, and the baseline fits better.
- **It did not keep A2 improving.** A2's loss median has been flat at about
  0.195 since iteration 10,000, and its depth-one score has been flat at about
  0.133 since 12,500 (see the
  [A2 extension note](2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md)).
  The more frequent refits are not a controlled test: they started together
  with the continuation, and no arm continued on the old schedule.

## 3. Mean loss, running medians compared

![Running median of the mean regret-fit loss, by player and arm group](../../figures/regret_fit_69_loss_medians.png)

- **Within the full/8/8 fitting arms, more steps lower the loss and a higher
  LR raises it.** At 5,000 iterations, from lowest: A4 (96 steps), A5, A3,
  W1-8, A1, A2. That ordering tracks the optimizer, not policy quality: A2
  has the highest loss and the third-best score.
- **Across breadth, loss level tracks target noise.** full/12/12 sits lowest,
  then 8/8, 8/4, and full/4/2 about 4× higher. Wider trees give each target
  more expanded claims and less baseline noise.

## 4. Share of the gap closed

![Share of the gap closed by each fit, every iteration, one panel per arm](../../figures/regret_fit_69_closed_raw.png)

![Running median of the share of gap closed, by player and arm group](../../figures/regret_fit_69_closed_medians.png)

- **This measure separates the arms cleanly.** Late in training (iterations
  4,501–5,000, both players averaged), the share closed is:
  - **A4:** 19%;
  - **A5:** 14%;
  - **A3:** 11%;
  - **A7:** 8%;
  - **A2 / A1:** 6–7%;
  - **W1-8 and A8:** about 5%;
  - **Wsqrt-8 and A6:** 3%;
  - **A9:** 1%;
  - **W1-42:** about −1%.
- **It rises slowly through training in most arms,** as per-iteration
  increments shrink relative to what the network already holds.
- **A4 and A5 jump between iterations 100 and 400.** The cause is not clear:
  records per iteration barely change over that span (about 8k and 11.5k per
  player).
- **W1-42 never closes any of its gap after iteration 100,** and A9 almost
  none. Both are candidates for more fitting (see the
  [recipe-space note](../../explainers/69_claim_unit_weight_recipe_space.md#4-what-the-regret-fit-logs-show)).
- **The first player usually closes more than the second.** The second
  player has more records per iteration at the same step count.

## 5. Late diagnostics against policy quality

![Late mean loss, share of gap closed and movement ratio against the depth-one score at 1B nominal edges](../../figures/regret_fit_69_late_diagnostics_vs_score.png)

x is the median over iterations 4,501–5,000 (A9: 901–1,000), averaged over
players; y is the depth-one score at the same point (1B nominal edges).

| Diagnostic | Spearman ρ with score, all 12 arms | Six full/8/8 fit and LR arms |
| --- | ---: | ---: |
| Mean loss | 0.12 | 0.20 |
| Share of gap closed | −0.80 | −0.54 |
| Movement ratio r | −0.80 | −0.43 |

A negative ρ means arms that close more of the gap score lower, which is
better. Within the six full/8/8 arms, A5 is the outlier. It closes the
second-most of its gap yet scores fifth, consistent with the overshooting
discussed in the recipe-space note. These are 12 single-seed arms, so ρ is
indicative only. ρ = −0.80 on 12 points is unlikely by chance; ρ = −0.54 on
6 points is not significant.

**What this means for in-training monitoring:** watch the share of the gap
closed (and r), not the loss. The loss is useful within one arm for spotting
events such as Q refits, and not for comparing recipes.

## 6. Within-fit step losses (pending)

The proposal is to record every optimizer step's minibatch loss on every
fifth iteration, held on the GPU and transferred once per fit. Once those
exist, I would read them as follows:

- **Normalise each trace by its first step's loss.** Targets change every
  iteration, so only the shape within one fit is comparable.
- **Take the median normalised trace over windows of training,** for
  example iterations 1,001–2,000 and 4,001–5,000, separately per player.
  Compare 24, 48 and 96 steps, and 24 steps at 3e-4, 6e-4 and 1e-3.
- **Enough steps** means the median trace flattens well before the last
  step. If 24-step traces are still falling at step 24, the fit is cut
  short; if 48-step traces flatten by step 30, the extra steps buy little.
- **Compare the end of one fit with the start of the next** (adjacent traced
  fits are five iterations apart). How far the loss re-opens shows how much
  the targets move between fits.

**Caveats:**
- Each step's loss is a 4,096-row minibatch from about 8–12k records, so a
  single trace is noisy. Medians over many traces are needed.
- The minibatch loss mixes target noise, which no number of steps removes,
  with fit error. A trace flattening at a high level can mean either. The
  before/after metrics (n, e) are exact on the visited sets and should be
  read alongside the trace.
- As Codex noted, these are fitting diagnostics. They cannot stand in for
  the depth-one scores.

A cheap complement would be the exact squared-error loss over the whole
iteration buffer before and after the fit, in the same units as the step
trace. It is two forward passes per fit.

## 7. Suggested follow-ups

1. **Q refit cadence.** Now partly answered (see the update in section 2):
   500-iteration refits remove most of the sawtooth. A controlled fork is
   still needed to say whether it changes the score. Fork the current best
   recipe and refit Q every 100 iterations against the 5-minute schedule. Compare loss, share closed and
   score at equal edges. Expected cost: about 1.5% per iteration.
2. **Remove the confound.** Put Q refits on an iteration schedule (or log the
   refit count per iteration) in all future fit-steps and LR comparisons.
3. **Step traces.** Add them as planned, plus the whole-buffer
   before-and-after loss, then rebuild section 6.

## Data and reproduction

- [`cfr69_regret_fit_logs_20261015.jsonl.gz`](../../data/cfr69_regret_fit_logs_20261015.jsonl.gz):
  every iteration of all 12 arms, with per-player loss, n, m, e, r, records,
  information sets and timing. Exported read-only from the trainer by
  [`scripts/export_cfr69_regret_fit_logs.py`](../../../scripts/export_cfr69_regret_fit_logs.py).
  The exporter will pick up a `regret_step_losses` field once the runner
  logs it.
- [`cfr69_unit_weight_q_fits_20261015.json`](../../data/cfr69_unit_weight_q_fits_20261015.json):
  every Q refit per arm (iteration, measured minutes, fit seconds, train
  rows, validation MSE).
- Scores: [`cfr69_unit_weight_trajectories_20261015.json`](../../data/cfr69_unit_weight_trajectories_20261015.json)
  (17:21 UTC).
- Figures: `python scripts/plot_cfr69_regret_fit_losses.py`.
- Limits: one seed per arm. Medians of noisy per-iteration measures. The
  refit table compares 40-iteration windows and ignores slow trends within
  them; at about 1,000 iterations between refits, that trend is far smaller
  than the steps.
