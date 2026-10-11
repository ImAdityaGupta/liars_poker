# 30 claims: can a few opponent hands approximate call averaging?

**Status: completed CPU-only estimator audit, 8 October 2026.** No trainer was changed and no GPU/VM was used. The [reproducible script](../../../scripts/experiment_cfr_plus_30_call_hand_sampling.py) loads two locally archived 30-claim O4 policies. Raw [on-policy](../../data/cfr_plus_30_call_hand_sampling_20261008.json) and [deep-history](../../data/cfr_plus_30_call_hand_sampling_deep_20261008.json) summaries, including every tested hand count, are retained.

## Question and prediction

Exact call averaging replaces a sampled 0/1 call outcome with its expectation over the opponent's hidden hand after observing their claims. It reduced training noise at 18 claims, but the current 30-claim implementation took about **18 seconds per iteration instead of 0.9** in a 512-root pilot: it updates a posterior using network probabilities for **all 35 opponent hand types** on many traversal rows. Before trying to optimise that implementation, we asked whether evaluating only a few plausible hands might recover much of the variance reduction.

If the posterior stays broad, a small, well-chosen sample could be useful. If a few rare hands dominate after several claims, sampling from the blocker-corrected deal prior will often miss them. We tested both ordinary policy-reached histories and deeper histories deliberately selected to expose this failure mode. A small call-value error **does not by itself imply** better CFR+ policies: the nonlinear regret clip, repeated updates, and wall-clock cost still matter.

## Method

The policies are the RTX 5090 original run's **120-minute O4 average** and its `1e-4` fork's **1,110-minute O4 average**. For each policy we sampled public claim histories by playing 1,000 games against itself, then selected 600 claim events. At an event we know the observer's hand and the opponent's latest claim. We enumerate the 35 possible opponent hand types, weight each by its exact blocker-adjusted prior and by the likelihood of **each observed action made by that opponent** under the saved policy. This yields the exact posterior *for that policy and public history*. The reference call value is its probability that the latest claim is false. We do not compile a dense 30-claim policy.

We compared two approximate estimators. Each was repeated 128 times **at each of the same 600 events** for `m = 2, 4, 8, 16, 35` hand-likelihood queries:

1. **Prior sampling:** draw `m` opponent hands with replacement from the blocker-adjusted prior; self-normalise their observed-action likelihoods and average the false-claim indicator. We also test `m = 1`. Finite-sample self-normalisation is biased, despite its asymptotic consistency.
2. **Claim-stratified sampling:** the game rules tell us, without policy inference, which candidate hands would make the claim false. Split the `m` draws between the false and true hand classes, sampling from the prior *conditional on each class*. Estimate each class's evidence as its prior mass times mean action likelihood, then take the ratio. This too is a biased ratio estimator. If either class has zero blocker-adjusted prior mass, the call value is known exactly without querying the policy.

`m = 35` here still means **35 draws with replacement**, not enumeration of all 35 distinct hands. The dashed one-dealt-hand line in the first figure measures the existing sampled 0/1 call outcome. The ideal-posterior-sampling RMSE, calculated from the exact call values, is a theoretical yardstick; drawing from that posterior itself requires the expensive likelihood computation. We precomputed all 35 likelihoods once per event and reused them for the Monte Carlo repetitions: **this measures estimator error, not implementation speed**. Samples sharing a history and repetitions at one event are not independent game states.

For a stress test we played 2,000 further games per policy, **forcibly suppressing calls through the first six claims** when raises were available, and selected 600 events at claim depth at least four. The policy's original action probabilities, not the forced-behaviour probabilities, define the reference posterior. These are intentionally **off-policy histories**; their distribution and the actually dealt hand cannot be interpreted as ordinary self-play samples.

## Results: policy-reached histories

![On-policy call-value sampling error](../../figures/experiment_cfr_plus_30_call_hand_sampling_20261008.png)

The mean selected claim depth was **1.93** at 120 minutes and **1.85** at 1,110 minutes. Across events, the exact posterior's effective number of hand types was about **12 of 35**. About **15–17%** of calls were already determined by the observer's cards and the claim. One actually dealt opponent hand gave an RMSE of **0.417–0.424** against the exact conditional call value; its mean signed errors were −0.012 and −0.029, a useful sanity check but not an exact zero in only 600 events.

| Hand queries `m` | 120m prior RMSE | 120m stratified RMSE | 1110m prior RMSE | 1110m stratified RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.435 | **0.315** | 0.434 | **0.326** |
| 4 | 0.369 | **0.253** | 0.367 | **0.262** |
| 8 | 0.288 | **0.195** | 0.286 | **0.202** |
| 16 | 0.212 | **0.143** | 0.208 | **0.153** |
| 35, with replacement | 0.149 | **0.093** | 0.145 | **0.108** |

Claim stratification is consistently better at these common, shallow histories. Four stratified hand queries cut call-value RMSE by roughly **40%** relative to one actually dealt hand, while eight cut it by about **52%**. But four queries leave substantial error (~0.26), and neither method gets close to exact call averaging with eight. The overall signed errors at these shallow events are small (usually below 0.01); that does not mean per-event call targets are accurate.

The [second-seed data](../../data/cfr_plus_30_call_hand_sampling_20261009.json) repeat the ordering on independently sampled histories. At `m = 8`, prior versus stratified RMSE is **0.296 versus 0.199** for 120m and **0.298 versus 0.216** for 1110m. The [second-seed plot](../../figures/experiment_cfr_plus_30_call_hand_sampling_20261009.png) shows the full curves.

## Results: deliberately deep histories

![Deep-history call-value sampling error](../../figures/experiment_cfr_plus_30_call_hand_sampling_deep_20261008.png)

The selected mean depth was **4.86–4.88**. The exact posterior now had only **3.7–4.2 effective hands**, and **32–36%** of calls were already deterministic from blockers and claim truth. The *theoretical* RMSE of one correctly posterior-drawn 0/1 outcome was only **0.18–0.20**, versus ~0.41 at shallow histories. Because calls were artificially suppressed, the actual dealt-hand outcomes are **not** a valid posterior-sample baseline for this cohort.

| Hand queries `m` | 120m prior RMSE | 120m stratified RMSE | 1110m prior RMSE | 1110m stratified RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 2 | **0.272** | 0.396 | **0.269** | 0.411 |
| 4 | **0.250** | 0.349 | **0.252** | 0.361 |
| 8 | **0.225** | 0.300 | **0.234** | 0.309 |
| 16 | **0.197** | 0.245 | **0.210** | 0.252 |
| 35, with replacement | **0.163** | 0.172 | **0.177** | 0.179 |

The ordering reverses: claim-stratified sampling is **worse** than ordinary prior sampling on these deep histories. At `m = 8` it also has a mean positive error of about **+0.05**, while prior sampling has a mean negative error around **−0.02 to −0.03**. Both methods miss low-prior, high-likelihood hands; forcing half the samples into each truth class is not enough to cover the hands carrying that class's *posterior* mass. More important, a properly posterior-drawn single outcome is already relatively low-noise after a strong history, so a crude multi-hand substitute may not help at all there.

The [second-seed deep data](../../data/cfr_plus_30_call_hand_sampling_deep_20261009.json) replicate this reversal: at `m = 8`, prior versus stratified RMSE is **0.238 versus 0.309** for 120m and **0.248 versus 0.319** for 1110m. The [second-seed deep plot](../../figures/experiment_cfr_plus_30_call_hand_sampling_deep_20261009.png) contains all hand counts.

## Interpretation and next experiment

**The useful opportunity may be selective exact call averaging, not a fixed small hand sample everywhere.** Early calls are noisy, and the first return from an opponent raise is exactly where a traverser's call action first becomes available. Later calls can be less noisy, but the existing implementation pays all-hands inference at every opponent layer. In a saved 30-claim trained-checkpoint traversal profile at batch 1,024, only **5.6%** of player-1 traverser's opponent rows and **0.8%** of player-2 traverser's opponent rows are at their first opponent layer; through the next opponent layer those shares are **39.4%** and **20.7%**. These row fractions are *not* measured call-averaging speedups, but they motivate a depth-limited implementation: maintain the exact posterior only until the traverser's **first call opportunity**, use sampled outcomes after that, and compare with both no averaging and full averaging.

This pilot does **not** tell us whether a depth-limited call-averaging trainer improves exploitability per hour. Nor does it establish a cost-effective self-normalised estimator: in actual code, evaluating `m` sampled hands still requires neural queries along the history, and its ratio bias can interact with CFR+'s clip. The next decisive test needs the trainer on a GPU and **matched-time policy evaluation**, starting on the exactly evaluable 18-claim game before spending on 30 claims. A separate alternative is to share computation across hand-conditioned outputs in one all-hands network, rather than sample from a sharply peaked posterior.

## Reproduction

Run `scripts/experiment_cfr_plus_30_call_hand_sampling.py --help` to change repeats, games, selection or outputs; the tested hand counts are defined in `SAMPLE_COUNTS`. The on-policy command used two `--policy LABEL=POLICY_DIR` arguments pointing at the locally archived `0120m` and `1110m` average policies, `--games 1000 --max-events 600 --repeats 128 --threads 4 --seed 20261008`. The deep command used the same flags except `--games 2000 --force-raises-until 6 --min-depth 4`. For the replication, change only `--seed` to `20261009`. Each result JSON file records the exact policy paths and cohort settings. A ten-event smoke test also completed before the full audit.
