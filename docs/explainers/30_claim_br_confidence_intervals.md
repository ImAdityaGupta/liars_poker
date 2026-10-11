# Why the 30-claim best-response confidence intervals are wide

The plotted number is **not an exact exploitability**. It is the Monte Carlo estimate of the value found by a fixed, depth-limited best responder against a saved policy. There are two distinct uncertainties:

1. **Evaluation noise:** How precisely have we measured *this responder's* expected score? The plotted 95% interval addresses this.
2. **Responder weakness:** How much better could an exact best response do? The interval says nothing about this gap. More evaluation sweeps shrink (1), not (2).

## What one sample is

For each seat, a *sweep* evaluates all 35 responder hand types once. Each hand's game starts with a sampled opponent hand and then samples the opponent's actions. At a terminal call, the scorer averages the payoff over the possible opponent hands conditional on the observed public history. It then weights the 35 outcomes by the exact deal probability of each responder hand and adds them. That weighted sum is **one sweep score** between 0 and 1.

Stratifying over our own hands and averaging the terminal payoff remove two sources of luck, but the sampled opponent hand and public action trajectory still vary. A shard contains 58 sweeps **per seat**, hence 58 weighted sweep scores, or 58 × 35 = 2,030 hand trajectories per seat. The confidence calculation uses the variance of the **complete weighted sweep scores**, not the 2,030 constituent trajectories as identical Bernoulli trials. Measuring variance after forming each weighted sweep automatically includes any covariance among its 35 trajectories; we do not need to estimate their covariances separately. Different shard IDs provide further sweeps with separate random streams. The two seats also use separate random streams.

## The calculation

Let `X_s` be the weighted score of sweep `s` when the responder plays first, and `Y_s` its score when the responder plays second. With `n` sweeps per seat, the code computes

```text
p_first  = mean(X)
p_second = mean(Y)
E_hat    = p_first + p_second - 1
SE_first  = sample_sd(X) / sqrt(n)
SE_second = sample_sd(Y) / sqrt(n)
SE_E      = sqrt(SE_first² + SE_second²)
95% half-width = 1.96 × SE_E
```

The displayed interval for the **fixed responder pair's expected sum-minus-one score** is `E_hat ± 1.96 × SE_E`; the reported conservative lower bound is `max(0, E_hat − 1.96 × SE_E)`. An approximate responder pair can have a negative expected sum-minus-one score; exact exploitability itself cannot be negative. The normal approximation and independence of the two seat streams underlie this nominal interval. It is not an exact 95% guarantee for the true game's exploitability, nor does it include uncertainty from choosing the best-looking snapshot after inspecting many of them.

## A real 960-minute example

The saved first `1e-4` fork policy at 960 training minutes had **99 completed shards**: `99 × 58 = 5,742` sweeps per seat, encompassing `200,970` scored hand trajectories per seat. From the stored sweep arrays:

| Quantity | First seat | Second seat |
| --- | ---: | ---: |
| Mean sweep score | 0.509232 | 0.503919 |
| Sweep standard deviation | 0.081842 | 0.076940 |
| Standard error of the mean | 0.001080 | 0.001015 |
| 5th–95th percentile of individual sweeps | 0.3754–0.6447 | 0.3791–0.6314 |

Thus `E_hat = 0.509232 + 0.503919 − 1 = 0.013151`. Combining the seat standard errors gives `SE_E = 0.001482`, and the 95% half-width is `0.002905`. The nominal interval is approximately **[0.01025, 0.01606]** for this depth-two responder's expected score. The conservative lower bound is `0.01025`.

The key intuition: **the mean exploitability is small because two values near 0.5 add to only slightly more than 1; individual sweeps are not near 0.013.** Each seat's sweep score still moves by roughly 0.08 as opponent hands and actions change. Even thousands of sweeps therefore leave a few-thousandths of uncertainty in the sum.

## How to make comparisons sharper

At fixed sweep variance, the interval shrinks only as `1/sqrt(number of sweeps)`. Using this policy's observed variance as a rough projection:

| Shards | Sweeps per seat | Projected 95% half-width |
| ---: | ---: | ---: |
| 30 | 1,740 | 0.0053 |
| 90 | 5,220 | 0.0030 |
| 180 | 10,440 | 0.0022 |
| 360 | 20,880 | 0.0015 |

These are projections, not new measurements. Cutting a half-width in half requires roughly **four times** as many sweeps. A much cheaper way to compare *two* saved policies is to score both on the same shard and sweep IDs, subtract their scores sweep by sweep, and calculate the standard error of those **paired differences**. Shared random opponent deals/action uniforms can cancel some luck, though the policies may choose different paths and then decorrelate. For a single policy's absolute score, pairing does not help.

The scorer and interval calculation are in [`scripts/evaluate_cfr_plus_30_precise.py`](../../scripts/evaluate_cfr_plus_30_precise.py): `evaluate_seat()`, `stats()`, and `report()`. The worked example comes from the old VM's saved `0960m` policy shards, not a new run.
