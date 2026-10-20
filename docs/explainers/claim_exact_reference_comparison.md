# 18-claim CFR+: exact full-tree reference against sampled K=4,096 runs

This note's log-log y-axis is **exact** 18-claim exploitability. For the analogous 30-claim question, see [recursive Q by cumulative roots and claim edges](30_claim_recursive_q_work_comparison.md). That plot uses a depth-two discovered lower bound rather than exact exploitability, and the historical full-expansion run has no saved edge count.

## Question

How do our best sampled 18-claim runs compare, iteration for iteration, with exact full-tree CFR+ on the same game? Earlier notes said sampled tabular regrets with 4,096 roots and an exact average "match exact CFR+ per iteration". This note checks that claim against the actual curves and adds two neural-regret runs on the same axes: the run with O4 refits, and the earlier cumulative conditional run with its online average (shown on the 8765 monitor).

No new runs were trained for this comparison. The note compares saved exact evaluations, including the combined neural run paused on 6 October at iteration 17,697.

## Curves

All are the 18-claim game `r4_s4_h2_hp2pt_ss`: 4 ranks, 4 suits, 2-card hands, claims RankHigh, Pair, TwoPair and Trips. All use alternating player updates and linear average weights. Each point is the exact exploitability of the run's **average policy**.

| Curve | Regrets | Sampling | Average policy | Source |
| --- | --- | --- | --- | --- |
| Exact full-tree CFR+ | Exact table, reach-weighted (`q × g`), floor at zero | None: every deal and action enumerated | Exact | January 2026 benchmark, [`cfr_plus_dense.py`](../../liars_poker/algo/cfr_plus_dense.py); run `artifacts/benchmark_runs/cfr_plus_runs/r4_s4_h2_hp2pt_ss___20260108-213016/`, evaluated every 50 iterations to 10,350 |
| `exact4096` | Table, cumulative conditional mean (no reach factor), aggregate then clip | 4,096 sampled deals per player; opponent actions sampled; traverser actions fully expanded | Exact, own-reach weighted | [Batched bridge control](../experiments/18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md#batched-bridge-controls), seed 17 |
| `neural_o4_k4096` | 512×512 network, same conditional rule, plain MSE | Same as `exact4096` | 256×256 network, O4 refit of each snapshot | [Neural O4 refit run](../experiments/18_claim/2026-10-01_07-56-40_18_claim_neural_o4_refit_cpu.md), seed 17 |
| `conditional4096` (8765) | 512×512 network, same conditional rule, **weighted MSE** (positive targets weighted 1.5×) | Same as `exact4096` | 256×256 **online** network, six steps per iteration | [Cumulative regret scale](../experiments/18_claim/2026-09-29_11-14-31_18_claim_cumulative_regret_scale.md), seed 17; ran 1,200 measured minutes to 29,939 iterations |

`conditional4096` and `neural_o4_k4096` share everything else: network sizes, learning rate `1e-3`, batch 1,024, 24 regret steps, 4,000,000 regret and 2,000,000 strategy records, linear strategy weighting and CPU batched traversal. They differ in the regret loss weighting and in how the average is computed. The O4 run also saved its own online average at every snapshot, which is plotted as a dotted line. That makes the two neural runs comparable with the same averaging.

Data: [`cfr_plus_18_exact_full_tree_reference_20260108.jsonl`](../data/cfr_plus_18_exact_full_tree_reference_20260108.jsonl), [`exact4096.jsonl`](../data/cfr_plus_18_batched_bridge_controls_20260930/exact4096.jsonl) [`neural_o4_k4096.jsonl`](../data/cfr_plus_18_neural_o4_cpu_20261001/neural_o4_k4096.jsonl) and [`cfr_plus_18_cumulative_conditional4096_full_20260930.jsonl`](../data/cfr_plus_18_cumulative_conditional4096_full_20260930.jsonl). [`plot_cfr_plus_18_exact_reference_comparison.py`](../../scripts/plot_cfr_plus_18_exact_reference_comparison.py) regenerates the figure.

## Results

![Exact full-tree CFR+, sampled table regrets and neural regrets under exact, O4 and online averaging, by iteration on log-log axes](../figures/experiment_cfr_plus_18_exact_reference_comparison.png)

*Two log-log panels, cropped to exploitability 0.00025–0.04; the earliest snapshots of some runs fall outside.*
- *Left, by iteration:* the right axis for the constant-K story in this note, but misleading across schedules. Runs whose K grows by time, and arms that are slower per iteration, sit much further along their schedule at a given iteration.
- *Right, by cumulative roots per player:* a sample count, not equal time or equal generated records. Exact full-tree CFR+ appears only on the left. So do the rebalanced-root arms (P, O_inverse_P): their player-2 roots are much cheaper than player-1 roots, so roots misstate their cost. The neural arms are compared at equal traversal work in a [separate figure](#update-6-october-neural-arms-at-equal-traversal-work).
- *Seen by samples:*
  - the table runs (black, brown) nearly coincide;
  - ramp8m's O4 matches the ramp's exact average, so the brown gap on the left is the axis, not averaging;
  - the earlier neural runs sit above the tables and fall more slowly;
  - call averaging (green) tracks the tables up to about 10–20M roots, then flattens;
  - with a decaying regret learning rate, O_inverse (pink) lies on the tables' curve up to about 20M roots, then flattens after its learning rate reaches its floor.

*Colour is the run family:*
- *grey: exact full-tree CFR+;*
- *black: tables at K=4,096;*
- *brown: tables with K ramped by time;*
- *red and pink: neural runs at K=4,096;*
- *blue, amber, green and purple: the neural recipe ablations C, F, O and P, with K ramped by iteration (8775 dashboard colours);*
- *sky blue and pink: O_sqrt and O_inverse, O with a decaying regret learning rate; lime: O_inverse with rebalanced roots (paused). P and the combined arm appear only in the left panel.*

*Line style is the averaging: solid for O4, dashed for an exact average, dotted for the online average network.*

| Iteration | Exact CFR+ | `exact4096` | Neural + O4 | `conditional4096` (online) | `exact4096` ÷ exact | Neural + O4 ÷ exact | `conditional4096` ÷ exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 0.0177 | 0.0074 | 0.0166 | 0.0292 | 0.42 | 0.94 | 1.65 |
| 1,000 | 0.0111 | 0.0051 | 0.0113 | 0.0257 | 0.45 | 1.01 | 2.31 |
| 2,000 | 0.0069 | 0.0039 | 0.0074 | 0.0190 | 0.57 | 1.07 | 2.73 |
| 4,000 | 0.0039 | 0.0028 | 0.0053 | 0.0135 | 0.73 | 1.37 | 3.48 |
| 8,000 | 0.0026 | 0.0021 | 0.0040 | 0.0108 | 0.82 | 1.57 | 4.22 |
| 10,350 | 0.0020 | 0.0017 | 0.0034 | 0.0091 | 0.88 | 1.74 | 4.62 |

Values are interpolated in log-iteration and log-exploitability where a run has no snapshot at that iteration. The online-average curve jumps by up to about 30% between neighbouring snapshots, so its single values are rough. Final points beyond the reference: `exact4096` reached 0.0010 at 31,538 iterations; neural + O4 was best at 0.0029 at 15,222, then rose to 0.0047 by 20,888; `conditional4096` reached 0.0065 at 29,939 (best 0.0050 at 20,850; geometric mean 0.0071 over 20,000–30,000).

### What the curves show

1. **Sampled table regrets beat exact CFR+ per iteration, not merely match it.** `exact4096` is about 2.2× better at 500–1,000 iterations. The advantage shrinks steadily, to 0.88× by 10,350. "Matches exact CFR+" in earlier notes understated the early gap and hid the trend.
2. **Exact CFR+ has the steepest late slope.** Between 4,000 and 10,350 iterations, the log-log slopes are about **−0.71** for exact CFR+, **−0.51** for `exact4096` and **−0.45** for neural + O4. If those slopes held, exact CFR+ would pass `exact4096` at roughly 20,000 iterations, since a slope gap of 0.2 needs about a 1.9× longer run to close a 0.88 ratio. That is an extrapolation beyond the reference data, not a measurement.
3. **Neural regrets with O4 track exact CFR+ up to about 2,000 iterations,** within 10%. After that the shallower slope opens a gap: 1.4× by 4,000 and 1.7× by 10,350. Against `exact4096` the neural run is about 2× worse throughout, as in the [O4 refit note](../experiments/18_claim/2026-10-01_07-56-40_18_claim_neural_o4_refit_cpu.md).
4. **The 8765 run is the same neural trajectory averaged by a worse method.** Its curve lies on top of the O4 run's own online average. Their geometric means over matching windows agree within about 5%: 0.0227 against 0.0224 at 1,000–2,000 iterations, 0.0123 against 0.0131 at 4,000–8,000, and 0.0102 against 0.0096 at 8,000–12,000. Weighted versus plain MSE in the regret loss made no visible difference here. The whole gap between the 8765 curve and the O4 curve, 2.5–2.9× from 2,000 iterations on, is the online average network's error.
5. **The online average also flattens the slope.** Between 4,000 and 10,350 iterations the 8765 run falls at about −0.41 in log-log terms, against −0.45 for the O4 average of the same kind of trajectory. From about 10,000 to 25,000 iterations its slope is about −0.40. At 29,939 iterations it scores 0.0065, still 2.3× above where `exact4096` was at 4,000.

### Update (5 October): longer and newer runs

| Iteration | Exact CFR+ | `exact4096` | K=4,096 table, O4 | N: neural, exact average | Neural, O4 (CPU) | Ramp, exact average | Ramp, O4, 8M reservoir | Neural ramp, O4 (ablation C) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,350 | 0.0020 | 0.0017 | 0.0020 | 0.0034 | 0.0034 | 0.00084 | 0.0021 | 0.0028 |
| 20,000 | | 0.0012 | 0.0015 | 0.0028 | 0.0048 | | 0.00084 | 0.0024 |
| 30,000 | | 0.0010 | 0.0013 | | | | 0.00038 | |
| 116,000 | | | 0.00083 | | | | | |
| Best | 0.0020 (10,350) | 0.00099 (31,030) | 0.00072 (98,533) | 0.0028 (23,750) | 0.0029 (15,222) | 0.00045 (16,608) | **0.00029** (30,861) | 0.0021 (16,000), then a late rise |

Sources:
- [N/T](../experiments/18_claim/2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md);
- the [Part B O4 follow-up](../experiments/18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md): K=4,096 and ramp arms, with tabular regrets and a 2M reservoir unless stated;
- the [neural recipe ablations](../experiments/18_claim/2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md), in [`cfr_plus_18_neural_recipe_ablations_20261005`](../data/cfr_plus_18_neural_recipe_ablations_20261005).

1. **The K=4,096 table keeps its slope with an exact average.** It falls at −0.52 from 10k to 31.5k iterations, the same as before, with no floor yet.
2. **With O4 averaging, the same kind of table run flattens.** Its slope goes from −0.48 to −0.42 to −0.33 (30k–116k), and it is roughly flat at about 0.0008 from 80k. O4's cost over exact grows from 1.2× at 10k to 1.3× at 30k. This is the averager and its 2M reservoir, not the table: the 8M reservoir did better (Part B O4 follow-up).
3. **Neural regrets with an exact average (N) lie on the CPU neural O4 curve up to about 15k,** then keep falling while the CPU run turns up. The gap to `exact4096` widens from 1.8× to 2.6× by 24k.
4. **More roots per iteration is what moves the curve down.** The ramped runs leave the K=4,096 family after a few thousand iterations; K reaches 32,768 at 600 minutes.
   - The ramp with an exact average is 2.3× *below* exact CFR+ at 10,350 iterations. It uses far more sampled roots per iteration, so this is not a comparison at equal work.
   - Ramp + O4 with an 8M reservoir is the best policy we have.
5. **Discounting barely changes the per-iteration curve.** CFR+ and DCFR+ with quadratic averaging, both at K=4,096 with exact averages, were within 6% of `exact4096` at 10,350 iterations ([tabular discounting](../experiments/18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md); not plotted).
6. **The fully neural recipe with K ramped by iteration, an 8M reservoir and O4 beats every earlier neural run, but falls behind the tables as samples grow.** This is arm C.
   - C was best at 0.0021 (16,000 iterations), then rose to 0.0024 by 20,000 through player 2's strategy. The previous fully neural best was 0.0029 (CPU run, constant K=4,096).
   - At 100M roots per player C was **about 3× ramp8m**: 0.0022 against 0.00073. From 36M to 100M roots it fell at about roots^−0.33, against −0.58 to −0.63 for the tables.
   - The next section shows what closed most of that gap.
7. **Still untested:** exact CFR+ beyond 10,350 iterations. The extrapolated crossing with `exact4096` near 20,000 iterations (point 2 of *What the curves show*) remains an extrapolation.

### Update (6 October): the new neural arms, by samples

Each arm changes one thing from C:
- **O:** C plus exact call averaging: each call is scored by its expectation over the opponent's possible hands, not 0/1 from one sampled hand.
- **P:** C with rebalanced roots: player 1 at 0.6K, player 2 at 3K.
- **O_sqrt and O_inverse:** O with the regret network's learning rate decaying from iteration 1,000, like t^−½ or like 1/t floored at `1e-4`. Until iteration 1,000 they are identical to O.
- **O_inverse_P (combined, paused):** O_inverse plus P's rebalanced roots, with traversal batch 2,048.

Sources:
- [neural recipe ablations](../experiments/18_claim/2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md);
- [regret learning-rate schedules](../experiments/18_claim/2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md);
- [combined recipe](../experiments/18_claim/2026-10-05_18-00-00_18_claim_combined_neural_recipe.md);
- data under `docs/data` (`cfr_plus_18_neural_recipe_ablations_20261005`, `cfr_plus_18_regret_schedules_20261005`, `cfr_plus_18_combined_recipe_20261006`).

**Status:** C, F and P finished at 20,000 iterations. O, O_sqrt and O_inverse finished at 17,500. O_inverse_P was paused at 17,697 iterations, with exact evaluations through 17,500. Its rolling 2.8 GiB checkpoint remains on the VM. P and O_inverse_P draw 0.6K and 3K roots, 1.8× the roots of the other arms but about the same traversal work, so they are compared by claim edges in the next section, not by roots.

O4 exploitability at matched **cumulative roots per player**, interpolated in log–log. P and O_inverse_P are left out: they draw 0.6K and 3K roots, and a player-2 root expands far fewer claim edges than a player-1 root, so roots misstate their cost. Charged by actual roots they look worse (O_inverse_P 0.00098 against O_inverse's 0.00094 at 130M mean roots); at equal traversal work they are better (next section).

| Roots per player | Table, ramp8m | Table, `exact4096` | C | O | O_sqrt | **O_inverse** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10M | 0.0031 | 0.0036 | 0.0052 | 0.0035 | 0.0032 | **0.0029** |
| 20M | 0.0019 | 0.0026 | 0.0037 | 0.0027 | 0.0021 | **0.0019** |
| 40M | **0.0012** | 0.0018 | 0.0030 | 0.0024 | 0.0016 | 0.0014 |
| 100M | **0.00073** | 0.0011 | 0.0022 | 0.0021 | 0.0012 | 0.0010 |
| 130M | **0.00063** | | 0.0023 | 0.0020 | 0.0012 | 0.00094 |
| Slope, 10–40M | −0.65 | −0.49 | −0.41 | −0.28 | −0.52 | −0.53 |
| Slope, 40–130M | −0.58 | | −0.22 | −0.14 | −0.24 | −0.34 |

Last five snapshots, O4 (×10⁻³), [player 2 / player 1]:

| C (18–20k) | F (18–20k) | O (15.5–17.5k) | P (18–20k) | O_sqrt (15.5–17.5k) | O_inverse (15.5–17.5k) | O_inverse_P (15.5–17.5k) |
| --- | --- | --- | --- | --- | --- | --- |
| 2.38 [1.36/1.01] | 2.03 [0.99/1.04] | 2.04 [1.11/0.94] | 1.95 [1.10/0.87] | 1.18 [0.59/0.59] | 0.93 [0.42/0.51] | **0.86 [0.45/0.41]** |

1. **Decaying the regret learning rate is the largest single gain we have found for the neural recipe.**
   - O_inverse's ratio to O widens steadily: 0.91 (2–4k), 0.77, 0.60, 0.55, 0.48, **0.45** (15.5–17.5k).
   - Its best was **0.00088 at 17,000 iterations**; the combined arm later reached 0.000826 at 16,500. O_inverse beats `exact4096`'s table with an exact average (0.0010 at 31.5k iterations), and matches it at equal samples (0.0010 against 0.0011 at 100M).
   - Both players improve, and player 2 most of all (0.42 against O's 1.11). **There is no late rise.**
   - The t^−½ decay (O_sqrt) helps too, but less (0.58× O late).
2. **The gap to the best table reopens late.** O_inverse is level with ramp8m up to about 20M roots and about 1.1× at 40M, but 1.4× at 100M and 1.5× at 130M. Its slope falls from −0.53 to −0.34, against the table's steady −0.58.
   - **A likely cause is the learning-rate floor.** O_inverse reaches its `1e-4` floor at iteration 10,000 (about 45M roots). After that the step stays fixed while each update keeps shrinking, the same mechanism as before at a smaller scale. Its curve flattens from about 15,500 iterations (0.94, 0.94, 0.88, 0.94 × 10⁻³).
   - A lower floor, a longer decay, or the adaptive controller from the [schedule proposal](../experiments/18_claim/2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md) is the natural next test.
3. **Call averaging (O) alone flattens late** (−0.14 over 40–130M): it removes opponent-hand noise, but at constant `1e-3` the fitting noise takes over. Its value shows up in combination with the decay.
4. **Rebalanced roots (P) keep a steady slope and delay player 2's late rise, but do not prevent it** at constant `1e-3`. P was best at 0.00156 (18,000), then its player-2 component rose from 0.75 (16,000) to 1.54 (20,000), much as C's did. The decay is what removes the late rise.
5. **Features (F) end about 0.85× C** over the last five snapshots, mostly by avoiding part of C's late player-2 rise. That is a modest gain.
6. **The combined arm (O_inverse_P) improves on O_inverse by about 10% at equal work, all through player 1's strategy.** Over the last five matched snapshots (15,500–17,500) it averaged 0.000861 against 0.000929; its best, **0.000826 at 16,500 iterations** (re-checked exactly), is the best fully neural policy so far. Player 1's strategy improved (0.41 against 0.51 × 10⁻³) and player 2's was level or slightly worse (0.45 against 0.42), even though player 2 got three times the regret records. Its online average was worse (last-five 0.00502 against 0.00432), so the gain depends on O4. Per iteration it does the same traversal work; see the next section. Its 363 measured training minutes at 17,500 against the control's 751 are not a speed comparison: it ran alone at batch 2,048, the control shared the GPU at batch 512.

### Update (6 October): neural arms at equal traversal work

Roots are a fair cost unit only when both players get the same number. A player-1 root expands every opening claim; a player-2 root starts after player 1's sampled opening and expands a much smaller tree. Over the runs, a root expanded about **60 claim edges** in the equal-root arms and **34** in P and O_inverse_P. So the rebalanced arms draw 1.8× the roots for about the same work:

| Cumulative at 17,500 iterations | O_inverse | O_inverse_P | Ratio |
| --- | ---: | ---: | ---: |
| Roots, both players | 261M | 470M | 1.80 |
| Claim edges expanded | 15.75B | 16.09B | 1.02 |
| Regret records | 1,973M | 1,962M | 0.99 |
| Strategy records | 15.88B | 16.48B | 1.04 |

P against C is the same: 1.80× the roots, 1.02× the edges, equal regret records and 1.03× the strategy records. The figure below therefore puts every neural arm on **cumulative claim edges**, the traverser expansions that drive traversal cost. The tables don't log edges, so they are not on it.

![The 18-claim neural arms by cumulative claim edges, with a seat split for C, P, O_inverse and O_inverse_P](../figures/experiment_cfr_plus_18_neural_arms_by_claim_edges.png)

*Log-log. Left: O4 exploitability of all seven neural arms. Right: the part due to each player's strategy for C, P, O_inverse and O_inverse_P; solid is player 2's strategy (`p_first` − v\*), dashed is player 1's (`p_second` − (1 − v\*)). Colours as in the main figure.*

O4 exploitability (×10⁻³) at matched cumulative claim edges, both players, interpolated in log–log:

| Claim edges | C | F | O | P | O_sqrt | O_inverse | **O_inverse_P** | P ÷ C | O_inverse_P ÷ O_inverse |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B | 5.62 | 5.52 | 3.63 | 5.52 | 3.44 | 3.40 | **2.81** | 0.98 | 0.83 |
| 2B | 4.06 | 4.06 | 2.74 | 4.09 | 2.45 | 2.17 | **2.04** | 1.01 | 0.94 |
| 4B | 3.16 | 3.20 | 2.44 | 2.94 | 1.56 | 1.53 | **1.35** | 0.93 | 0.88 |
| 8B | 2.56 | 2.38 | 2.12 | 2.18 | 1.34 | 1.15 | **1.06** | 0.85 | 0.92 |
| 12B | 2.20 | 2.12 | 2.10 | 1.83 | 1.16 | 1.03 | **0.85** | 0.83 | 0.83 |
| 15.5B | 2.25 | 2.07 | 2.01 | 1.69 | 1.18 | 0.92 | **0.87** | 0.75 | 0.95 |
| Slope, 1–4B | −0.42 | −0.39 | −0.29 | −0.46 | −0.57 | −0.58 | −0.53 | | |
| Slope, 4–15.5B | −0.25 | −0.32 | −0.14 | −0.41 | −0.21 | −0.37 | −0.32 | | |

Data: `training_work_thinned.jsonl` in each arm's folder under `docs/data` (cumulative roots, claim edges and records every 50 iterations, from the VM training logs). [`plot_cfr_plus_18_neural_arms_by_claim_edges.py`](../../scripts/plot_cfr_plus_18_neural_arms_by_claim_edges.py) regenerates the figure and table.

1. **At equal work, rebalancing roots is a real gain.** P matches C up to about 2B edges, then pulls ahead: 0.85× at 8B and 0.75× at 15.5B, with a steeper late slope (−0.41 against −0.25). The gain is in player 2's strategy, the seat that got more roots, until player 2 rises late anyway beyond about 16,000 iterations.
2. **On top of the decay it is a steady but smaller gain:** O_inverse_P is 0.83–0.95× O_inverse throughout. Here the gain is in **player 1's** strategy; player 2's is level. P's large late gain over C came mostly from damping player 2's late rise, which the decay already removes, so the two fixes overlap.
3. **Player 2's sample count is no longer what limits it once the decay is in.** Three times the regret records, sets sampled about twice as densely, and no gain for player 2. The [regret-fit probe](../experiments/18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md) points to generalisation: player 2's fits move its unvisited sets the wrong way, which more visits elsewhere don't fix. Player 1's gain is plausibly through coupling: its traversals sample player 2's actions, so a better-trained player 2 gives player 1 cleaner targets.
4. **The decayed arms flatten the same way at equal work.** Over 1–4B edges (about iterations 3,900–8,600) O_inverse falls at −0.58 and O_inverse_P at −0.53. Over 4–15.5B edges (about 8,600–17,300) that slows to −0.37 and −0.32. The `1e-4` learning-rate floor arrives at iteration 10,000 (about 5.4B edges), inside the slower window. Rebalancing does not fix the floor.
5. **Claim edges don't count call averaging's extra queries.** The O-family arms also query the opponent's policy for every hand at each opponent node, about 1.3× the iteration time at 18 claims. On this axis they are flattered by about that much. Wall-clock times can't settle it: the arms shared the GPU with different company.

### Interpretation

The early advantage of `exact4096` most likely comes from its regret update, not from sampling. It adds the **conditional** advantage at every visited infoset, without exact CFR+'s reach factor `q`. Rarely reached infosets therefore get much larger updates relative to frequently reached ones, and they move away from uniform play much sooner. That is a faster start. The visit gate keeps some implicit reach weighting (see the [tabular bridge](../experiments/18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md)), but it is not the reach-weighted regret sum that CFR+'s guarantee is about.

The shallower late slopes of the sampled tables are consistent with two effects. Sampling noise in the regret increments sets a floor that exact CFR+ does not have. The conditional weighting may also converge more slowly once the early benefit is spent. These curves cannot separate the two. Extending exact CFR+ past 10,350 iterations would test the extrapolation directly.

**Reach-weighted updates are not being pursued** (decided 5 October). In tables they helped modestly in the bridge, but they do not scale: at 30 claims and beyond, most information sets are visited at most once per iteration, so a reach estimate from visit counts carries almost no information. The conditional rule stays.

**For the neural work, the relevant reference is `exact4096`, not exact CFR+.** It uses the same update rule and sampling as the neural run, and differs only in storing regrets in a table and in how its average is computed. The neural run's loss of slope after 2,000 iterations, relative to both table curves, is the regret-network cost. Exact CFR+ shows where the rule itself is heading: for long runs, the sampled conditional rule may end up behind exact CFR+ even with a perfect regret table.

### Caveats

- **Different code and dates.** The reference used January 2026 `cfr_plus_dense.py`; the sampled runs use the September batched traversal code. Both use alternating updates and linear averaging. I did not check line by line that "one iteration" means the same amount of work in each. The September [tabular bridge](../experiments/18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md) `exact` arm, an independent exact CFR+ run, agrees with the reference: 0.0114 at 1,097 iterations against 0.0111 at 1,000.
- **One seed per sampled run.** The reference is deterministic. The sampled runs are seed 17 only.
- **Neural averaging.** The O4 curve uses refits about 1.1× worse than an exact average on the same checkpoints ([Part A](../experiments/18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)). The online curves are 2–5× worse than an exact average.
- **Two neural runs, not one.** `conditional4096` and `neural_o4_k4096` are separate trajectories with the same seed but different regret losses. Their agreement under the same online averaging says the loss change is small at this scale, not that it is zero. `conditional4096`'s manifest does not record the regret weighting. Its runner at the time hard-coded `regret_positive_weight=0.5` (commit bfd16d0), which gives positive targets weight 1.5.

## Reading p_first and p_second

The exact evaluator ([`br_exact_dense_to_dense.py`](../../liars_poker/algo/br_exact_dense_to_dense.py)) solves a best response twice: once with the best responder **moving first** (`p_first`) and once with it **moving second** (`p_second`). Each value is the best responder's win probability against the evaluated policy.

At a Nash equilibrium, `p_first` is the first player's game value `v` and `p_second` is `1 − v`, so they sum to 1. Exploitability is `p_first + p_second − 1`. At the reference's final point, `p_first = 0.53810` and `p_second = 0.46387`, giving 0.00197.

**The first player is favoured.** A best responder wins 53.8% when moving first but only 46.4% when moving second. The true first-player value lies between `1 − p_second = 0.5361` and `p_first = 0.5381`. So the first player wins about **53.6–53.8%** of the time under equilibrium play.
