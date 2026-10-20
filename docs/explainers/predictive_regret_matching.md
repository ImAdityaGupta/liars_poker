# Predictive regret matching (PRM+, PCFR+)

**Status (11 October 2026): explainer with small CPU checks; nothing in the trainers has changed.** This note explains the predictive component of [VR-DeepPDCFR+](https://arxiv.org/abs/2511.08174). It covers the tabular algorithm it comes from ([Farina, Kroer and Sandholm, 2021](https://arxiv.org/abs/2007.14358)), why it is fast, and what is likely to happen to it in our sampled, neural setting. The checks use two new scripts: [`predictive_regret_matching_toy.py`](../../scripts/predictive_regret_matching_toy.py) for matrix games and [`compare_predictive_cfr_plus_exact.py`](../../scripts/compare_predictive_cfr_plus_exact.py) for exact small Liar's Poker specs.

The checks found three things:

1. **On toy matrix games without noise, predictive RM+ is dramatically faster,** but only in the right alternation order. With that order, the average's exploitability falls roughly as 1/T². That is about 10⁻¹⁰ by 10,000 iterations, against about 10⁻⁴ for RM+. In the other order, it does not converge at all. **On exact Liar's Poker, PCFR+ does not beat CFR+, even without noise.** At 12 claims and 500 iterations its average is 1.4–1.5× more exploitable (section 4), much as Farina et al. found on poker.
2. **Our exact solver uses the other order, and plain CFR+ is slow in it too.** [`cfr_plus_dense.py`](../../liars_poker/algo/cfr_plus_dense.py) evaluates each player's new strategy against the opponent's previous one. Switching order makes plain CFR+ about 97× less exploitable at 500 iterations on the 12-claim game, and about 180× at 2,000 on the 6-claim game. This probably explains why sampled tables "beat exact CFR+ per iteration" in the [exact reference comparison](claim_exact_reference_comparison.md). The sampled and neural trainers read each player's updated regrets live, so they already use the fast order (section 6).
3. **Noise erases most of the predictive gain.** Add noise of 3% of the payoff scale to each observed regret, and the 26,000× advantage on toy games shrinks to about 1.4×. Our per-information-set increments are far noisier than that.

## 1. Regret matching, briefly

At one information set, write:

- `r_t(a)` for the **instantaneous regret** of action `a` at iteration `t`: its value minus the value of the strategy actually played. In exact CFR it is a counterfactual regret; in our trainers it is the sampled conditional advantage.
- `R_t(a)` for the **cumulative regret** state.
- `σ_t` for the strategy played at iteration `t`.

The two familiar rules are:

```text
RM:   R_t = R_{t-1} + r_t                 σ_t ∝ max(0, R_{t-1})
RM+:  R_t = max(0, R_{t-1} + r_t)         σ_t ∝ max(0, R_{t-1})
```

If every entry is non-positive, play uniform. RM+ is the regret minimiser inside CFR+, and inside our trainers.

## 2. The predictive rule

Predictive RM+ (PRM+) keeps the RM+ state exactly as it is. It changes only how the strategy is read from it:

```text
PRM+: R_t = max(0, R_{t-1} + r_t)         σ_t ∝ max(0, R_{t-1} + m_t)
```

Here `m_t` is a **prediction** of the regret about to be observed. In practice, and in all of the papers below, it is simply the last one: `m_t = r_{t-1}`. In words: *the regret I am about to receive will probably look like the one I just received, so act as if I already had it.*

Two details matter:

- **The prediction is never stored.** The next state is `max(0, R_{t-1} + r_t)` with the *real* `r_t`. A bad prediction costs one iteration's play, not the accumulated state.
- **`r_t` is measured against the strategy actually played**, which is the predictive `σ_t`. The same strategy is what goes into the average.

### A worked example

Take an information set with two actions, a state `R = (1.0, 0.8)`, and a last instantaneous regret `r = (−0.4, +0.4)`. Action B has been gaining.

| Rule | Input to regret matching | Strategy |
| --- | --- | --- |
| RM+ | `(1.0, 0.8)` | `(0.56, 0.44)` |
| PRM+ | `(1.0 − 0.4, 0.8 + 0.4) = (0.6, 1.2)` | `(0.33, 0.67)` |

PRM+ moves to B a step early. If B keeps gaining, PRM+ has already moved where RM+ will go next. If the trend reverses, the next prediction reverses too.

In self-play the second case is the important one. Plain regret matching lags its opponent by an iteration, so pairs of players overshoot and orbit an equilibrium. The prediction cancels much of that lag. This is the same mechanism as optimistic gradient descent and extragradient methods.

## 3. Why it is fast: the regret bound

For RM+, the regret after `T` iterations is bounded by a quantity of the form:

```text
RM+:   Regret_T ≲ sqrt( Σ_t ‖r_t‖² )                ~ sqrt(T)
PRM+:  Regret_T ≲ sqrt( Σ_t ‖r_t − m_t‖² )
```

Farina et al. prove the PRM+ form; the exact constants are in the paper. With `m_t = r_{t-1}`, the PRM+ bound depends on how much the regret **changes** between iterations, not on its size. In self-play, the opponent's strategy changes slowly, so consecutive regrets are close and the bound is much smaller.

For optimistic methods with this "change, not size" property, average-strategy convergence in two-player zero-sum games improves from about `1/√T` to about `1/T` ([Syrgkanis et al., 2015](https://arxiv.org/abs/1507.00407)). PRM+ itself has no proven `1/T` rate: RM+ and PRM+ can be unstable ([Farina et al., 2023](https://arxiv.org/abs/2305.14709)). Its speed is empirical, but large.

**PCFR+** applies PRM+ at every information set, with counterfactual regrets, alternating updates and quadratic averaging. Iteration `t` gets weight `t²`. Farina et al. report it beating CFR+, DCFR and LCFR on 16 of 18 benchmark games, sometimes by two orders of magnitude or more. The two exceptions were poker:

- **River endgame:** about the same as CFR+, and slower than DCFR.
- **Leduc:** a small speedup over CFR+, with DCFR still fastest.

Their explanation is prediction quality. In those games, consecutive regrets differ more.

## 4. The alternation order matters

CFR+ alternates: it updates player 1's regrets, then player 2's. That still leaves a choice of **which opponent strategy each update is evaluated against**:

| Order | One iteration | Who has seen whom |
| --- | --- | --- |
| **Post** (Farina et al., OpenSpiel) | Update player 1's regrets; **recompute player 1's strategy at once**; update player 2 against that new strategy; recompute player 2's strategy | Every new strategy has seen the opponent's latest one |
| **Pre** (`CFRPlusDense.iterate`) | Recompute player 1's strategy from its regrets; update player 1's regrets; recompute player 2's strategy; update player 2 against player 1's strategy from *before* this iteration's update | Player 2 is always one regret update behind player 1 |

For RM+ the difference looks like a detail. For PRM+ it is the difference between converging and not.

### Matrix games

This is self-play on six small zero-sum games: biased rock-paper-scissors, a 2×2 game, and four random 5×5 games. The table shows the duality gap of the average strategy at T = 100, 1,000 and 10,000. Lower is better; RM+ uses linear averaging and PRM+ quadratic.

| Game | Post, RM+ | Post, PRM+ | Pre, RM+ | Pre, PRM+ |
| --- | --- | --- | --- | --- |
| Biased RPS | 2.5e-2 / 1.9e-3 / 2.0e-4 | **5.8e-5 / 5.8e-8 / 5.8e-11** | 1.2e-1 / 4.5e-2 / 7.1e-3 | 2.4e-1 / 1.5e-1 / 1.5e-1 |
| 2×2 | 3.0e-2 / 4.1e-3 / 4.8e-4 | **6.0e-5 / 6.1e-8 / 6.1e-11** | 1.9e-1 / 8.4e-2 / 1.5e-2 | 1.8e-1 / 2.6e-1 / 2.6e-1 |
| Random 5×5 #0 | 4.8e-3 / 3.5e-4 / 8.5e-5 | **4.4e-3 / 5.1e-7 / 4.6e-10** | 7.4e-2 / 2.1e-2 / 4.3e-3 | 2.4e-1 / 2.2e-1 / 2.2e-1 |
| Random 5×5 #1 | 4.8e-4 / 1.5e-4 / 2.6e-5 | **5.0e-4 / 5.0e-7 / 5.0e-10** | 5.4e-2 / 1.4e-2 / 5.9e-3 | 1.6e-1 / 1.6e-1 / 1.6e-1 |
| Random 5×5 #2 | 2.2e-3 / 3.0e-4 / 4.5e-5 | **1.0e-4 / 1.3e-7 / 1.3e-10** | 1.4e-1 / 2.8e-2 / 7.3e-3 | 1.8e-1 / 1.9e-1 / 2.0e-1 |
| Random 5×5 #3 | 5.4e-4 / 5.3e-5 / 1.1e-5 | **2.7e-5 / 2.7e-8 / 2.7e-11** | 5.9e-2 / 6.5e-3 / 5.8e-4 | 9.6e-2 / 1.0e-1 / 1.1e-1 |

- **In the post order,** PRM+ falls by about 1,000× per decade of iterations, which is roughly `1/T²` for the quadratic average.
- **In the pre order,** PRM+ settles into a cycle and its average stops improving at 0.1–0.26. Each player's own regret stays small, even negative. But the pairs of strategies that the regrets are measured on are offset by one update, so small regrets no longer imply a small duality gap.
- **Plain RM+ is also about 30–230× worse in the pre order at T = 10,000.**

### Exact Liar's Poker

The same comparison on exact small specs uses full-tree counterfactual regrets and the exact dense best response:

- The 6-claim spec has 3 ranks, 2 suits, 2-card hands, and RankHigh and Pair claims. It ran for 2,000 iterations.
- The 12-claim spec has 4 ranks, 3 suits, 2-card hands, and RankHigh, Pair and Trips claims. It ran for 500 iterations, about 7 CPU minutes per arm.

Values are the exploitability of the average. The 12-claim game also shows the current iterate.

| Arm | 6 claims, T = 2,000 | 12 claims, T = 106 | 12 claims, T = 500 | 12 claims, current iterate, T = 500 |
| --- | ---: | ---: | ---: | ---: |
| CFR+, pre order, linear average (as `CFRPlusDense` today) | 2.0e-4 | 5.4e-2 | 8.0e-3 | 4.9e-2 |
| PCFR+, pre order, quadratic | 6.5e-2 (does not converge) | 1.0e-1 | 7.8e-2 (does not converge) | 4.8e-1 |
| CFR+, post order, linear | 1.1e-6 | 1.5e-3 | **8.3e-5** | 2.4e-3 |
| CFR+, post order, quadratic | 3.6e-9 | **4.0e-4** | 8.9e-5 | 2.4e-3 |
| PCFR+, post order, quadratic | 5.5e-9 | 2.3e-3 | 1.2e-4 | **3.9e-4** |
| PCFR+, post order, linear | 1.4e-6 | 4.4e-3 | 2.0e-4 | **3.9e-4** |

What the exact games show:

- **The order matters a great deal for plain CFR+.** The post order is about 35× less exploitable than the pre order at 106 iterations and 97× at 500 on the 12-claim game, and about 180× at 2,000 on the 6-claim game.
- **PCFR+ in the pre order does not converge,** as on the toy games.
- **Noise-free PCFR+ does not beat CFR+ on Liar's Poker, even in the post order.**
  - On the 12-claim game, the post-order CFR+ average is 1.4–1.5× less exploitable than PCFR+ at 500 iterations, and up to 6× at 106.
  - PCFR+ only wins on the current iterate (3.9e-4 against 2.4e-3), which we never use.
  - This matches Farina et al.'s two poker exceptions, where PCFR+ gave little or nothing over CFR+. On the 6-claim game the two tie because the current iterate is essentially exact by 2,000 iterations, so the averaging weight decides the rest.

So the predictive gain on the toy games does not carry over to exact Liar's Poker. That conclusion comes before the noise argument in section 5, which only adds to it.

Two cautions:

- **These are small games and short runs.** PCFR+'s average was closing the gap at 12 claims, from 6× behind at 106 iterations to 1.4× at 500. A longer run could cross over. Nothing here suggests a gain large enough to survive sampling noise.
- **The order effect on plain CFR+ is the larger finding for this repo.** The [exact reference comparison](claim_exact_reference_comparison.md) found that sampled tables beat exact full-tree CFR+ per iteration, by about 2.2× at 500–1,000 iterations. Its exact curve came from `CFRPlusDense`, which uses the pre order. Our sampled and neural trainers use the post order (section 6). A post-order exact rerun should be checked before that comparison is read as sampling beating enumeration.

## 5. Noise erases most of the gain

PRM+'s advantage rests on `‖r_t − r_{t−1}‖` being small. With sampled regrets, each observed `r̂_t` carries noise. If each entry has noise of standard deviation `s`, then `E‖r̂_t − r̂_{t−1}‖² ≥ 2 s²` per entry, however slowly the true regrets change. Once the noise dominates the true change, the PRM+ bound is no better than RM+'s. The prediction then just adds last iteration's noise to this iteration's play.

The same toy games in the post order, with Gaussian noise added to every observed regret, give this geometric-mean exploitability at T = 3,000. That is 4 games × 4 seeds; payoffs are of order 1:

| Noise per entry | RM+, linear | PRM+, quadratic | PRM+, half prediction (`m = 0.5 r_{t−1}`) |
| ---: | ---: | ---: | ---: |
| 0 | 2.0e-4 | **7.6e-9** | 4.1e-9 |
| 0.03 | 1.5e-3 | 1.1e-3 | 1.1e-3 |
| 0.1 | 5.0e-3 | 4.4e-3 | 4.5e-3 |
| 0.3 | 1.5e-2 | 1.4e-2 | 1.5e-2 |
| 1.0 | 5.3e-2 | 5.5e-2 | 5.6e-2 |

- With any noise, both methods hit a floor that scales roughly linearly with the noise. That floor, not the regret minimiser, sets the result. This matches what the repo has found repeatedly: samples, not iterations, set the result.
- **PRM+ keeps a gain of about 1.4× at noise 0.03, 1.1× at 0.1, and none by 0.3–1.0.** Part of that small gain may come from quadratic averaging, not the prediction. Shrinking the prediction by half does not help, and an exponentially smoothed prediction, tried in a scratch run, did no better.

**Where we are on this scale.** A single sampled conditional advantage has noise of the same order as the payoffs (±1). Aggregating repeat visits within an iteration reduces it by `1/√n` for `n` visits. But at 30 claims most information sets are visited only a handful of times per iteration. Most of our increments therefore sit in the 0.3–1.0 rows of the table, where prediction gives nothing. The exceptions are frequently visited information sets near the root late in a run, and anything the [Q baselines](learned_history_baselines.md) or larger root counts make much less noisy.

## 6. Where our trainers stand on the order

| Code | Order | Why |
| --- | --- | --- |
| [`cfr_plus_dense.py`](../../liars_poker/algo/cfr_plus_dense.py) (exact full-tree) | **Pre** | `iterate()` recomputes a player's strategy *before* its update, and does not recompute it after. Player 2 is updated against player 1's pre-update strategy. |
| [`deep_cfr_plus.py`](../../liars_poker/algo/deep_cfr_plus.py) neural trainer | **Post** | `run_iteration()` traverses for player 1, **fits player 1's regret network**, then traverses for player 2. The traversal reads regrets live through [`NetworkRegretReader`](../../liars_poker/algo/regret_readers.py), so player 2's opponent nodes use player 1's updated network. |
| Sampled-table forks (`cfr_plus_tabular_fork.py`, `cfr_discount_tabular.py`) | **Post** | The same loop, with `TableRegretReader` reading the just-updated table. |

So the neural and sampled-table trainers already use the order PRM+ needs. Only the exact reference uses the slow order. Making `CFRPlusDense` use the post order means moving `_update_strategy_for_player(p)` to after `_update_player(p)` in `iterate()`. The current tests and stored exact curves assume the old order, so this is a change for Codex to make deliberately, not in passing.

## 7. The neural version in VR-DeepPDCFR+

The paper keeps its bootstrapped cumulative-regret network `R_θ` and adds a second network `r_φ(I, a)`. Each iteration, `r_φ` is **reinitialised** and fitted with squared error to that iteration's sampled advantages. The strategy is regret matching on:

```text
σ_t(I) ∝ max(0, d_t · max(0, R_θ(I)) + r_φ(I)),     d_t = (t−1)^α / ((t−1)^α + 1),  α = 2.3
```

Averaging uses weight `t²`. Two points connect to section 5:

- **Fitting `r_φ` across information sets is a denoiser.** A network trained by squared error on one iteration's samples predicts something closer to the conditional mean than any single sample. That may be why a predictive step helps them at all with outcome sampling. Their Q baselines also reduce the noise in the advantages before `r_φ` sees them.
- **It did not help at their largest scale.** On Flop Hold'em against rule-based agents, VR-DeepPDCFR+ scored 11.3 ± 0.9 against 11.6 ± 1.2 for VR-DeepDCFR+. Their larger gains were on the small OpenSpiel games, where the advantage estimates are cleanest.

## 8. Cost in our pipeline

- **Traversal.** The strategy at every visited node needs `R + m`. Traversal is 96% of late 30-claim iteration time, and 92% of its forward passes are opponent-node strategy queries. A separate `r_φ` network would add another forward pass to almost all of them. A second output head on the regret network adds very little, at the cost of sharing the hidden layers between two targets.
- **Fitting.** One more regression per player per iteration, on the same rows the regret network already sees.
- **Averaging.** The average must record the strategy actually played, the predictive one. Our strategy records already store whatever the traversal used, so nothing changes there, apart from the averaging weight if we follow the paper's `t²`.

## 9. How to test it, cheapest first

1. **Exact order and prediction (done above, 6 and 12 claims).** Noise-free PCFR+ did not beat post-order CFR+. Separately, a post-order rerun of the 18-claim exact reference would show how much of the exact-versus-sampled gap is the order.
2. **Sampled table, 18 claims, no network.** Add the prediction as another update rule in the [exact-average sampled-table trainer](../../liars_poker/algo/cfr_discount_exact_average.py) and its [runner](../../scripts/run_cfr_plus_18_tabular_discount_exact_average.py), which already compare regret rules without network error:
   - The prediction is last iteration's **mean conditional advantage** per information set. Use zero where the set was not visited, which is that iteration's increment in the table update.
   - The strategy is `max(0, R + m)`, and the state update is unchanged.
   - Compare at matched measured time with exact averaging, at two root counts (for example 1,024 and 4,096). The prediction's value should rise with the root count if section 5 is right.
3. **Only if step 2 wins: neural.** Add a second head on the regret network, fitted to the aggregated advantages, with the same matched-time comparison at 18 claims before any 30-claim run.

**Recommendation: park predictive matching.** It gave no gain on exact Liar's Poker without noise (section 4), and sampling noise removes most of what remains (section 5). If it is ever revisited, step 2 is the test. If step 2 shows no gain at 4,096 roots, prediction is unlikely to help at 30 claims, where increments are noisier still. The same pattern held for discounting and power averaging, which helped on tables in the papers and were flat here ([tabular discounting](../experiments/18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md)).

## Sources

- Farina, Kroer and Sandholm (2021), *Faster Game Solving via Predictive Blackwell Approachability: Connecting Regret Matching and Mirror Descent*, AAAI. [arXiv:2007.14358](https://arxiv.org/abs/2007.14358). Defines PRM+ and PCFR+; uses `m_t = ℓ_{t−1}`, alternation and quadratic averaging.
- Farina, Grand-Clément, Kroer, Lee and Luo (2023), *Regret Matching+: (In)Stability and Fast Convergence in Games*, NeurIPS. [arXiv:2305.14709](https://arxiv.org/abs/2305.14709). RM+ and PRM+ can be unstable; stabilised variants.
- Syrgkanis, Agarwal, Luo and Schapire (2015), *Fast Convergence of Regularized Learning in Games*, NeurIPS. [arXiv:1507.00407](https://arxiv.org/abs/1507.00407). Optimistic learners and `1/T` convergence in games.
- Xu, Li, Fu, Fu, Xing and Cheng (2026), *Deep (Predictive) Discounted Counterfactual Regret Minimization*, AAAI. [arXiv:2511.08174](https://arxiv.org/abs/2511.08174), [code](https://github.com/rpSebastian/DeepPDCFR).
- Burch, Moravčík and Schmid (2019), *Revisiting CFR+ and Alternating Updates*, JAIR. [arXiv:1810.11542](https://arxiv.org/abs/1810.11542).
