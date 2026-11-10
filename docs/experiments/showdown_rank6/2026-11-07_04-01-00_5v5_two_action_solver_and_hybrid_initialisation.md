# 5v5 PBS: specialised two-action solver and hybrid initialisation

## Question and status

The user requested these two investigations before deciding the overnight run.
Completed on research VM 58333403 at 04:13:07 UTC, 7 November 2026, after
launching at approximately 04:01. Original research round 59 remains paused.
The GPU is idle; no overnight run was launched. Results are on
[18810](http://localhost:18810).

All configurations use the same frozen compact 616-input value network from
the earlier screen. There is no fitting, representation change or depth change
within this comparison. The reference opponent/proposal is the frozen showdown
5v5 hybrid at update 74,000.

## Specialised solver

The generic tree is retained for input/output indexing. Each CFR update instead
uses two direct arrays:

- root action probabilities/regrets: `[batch, CALL + raises, hand]`;
- opponent replies: `[batch, first raise, CALL or later raise, hand]`.

Illegal reply slots are masked. Neural evaluation includes only legal,
nonterminal raise pairs, never padded action slots. All CALLs, including forced
calls after the maximum claim, use exact payoff matrices. Each player has only
one nontrivial decision along a path in this local tree.

Direct reductions replace generic parent gathers, scatters, reaches at every
node, full-tree backup arrays and regret normalization. Global alternating-seat
order, counterfactual reach weighting, accumulated value targets and private
linear iterate sampling retain the existing definitions.

Fifteen CPU checks passed. These cover both actors, opening/middle/final roots,
individual action values, complete CFR traces and targets in double precision,
tiny ranges, padding/reset, sampled iterate extraction, full public histories
in proposals, and counterfactual scaling of seeded regrets.

The GPU changes reduction order. Full 512-update comparisons therefore record
value differences and reachable-hand-weighted root-policy TV rather than
claiming bitwise equality. These TVs compare the final individual iterate in
the timing test, not the entire deployed mixture. The pilot uses the existing
`high` matmul precision.

## Hybrid policy initialisation

For each public history, query the hybrid for every possible private hand at
the root and after every possible first raise. The proposal uses the **full
public history**, including the local prefix. Duplicate histories within a
request share policy inference. No actual private hand determines the proposal
or the set of actions in the solve.

The principal initializer sets positive pseudo-regrets:

`R(I,a) = strength * opponent_compatible_mass(I) * hybrid_probability(I,a)`.

Regret matching then reproduces the proposal where that counterfactual mass is
positive. The opponent's reply mass includes the proposed root player's reach
for that first raise. Ordinary CFR+ updates subsequently modify these regrets.
Zero-mass reply rows use the existing uniform fallback.

Strengths 1 and 15 bracket a weak and a stronger prior in conditional payoff
units. They are experimental settings, not a tuned optimum. The code also
provides a deviation-derived initializer, tested for arithmetic correctness,
but it is not one of the whole-game configurations below.

This is **not a reproduction of ReBeL Appendix J's complete warm start**. It
does not seed virtual averages or include virtual values in training targets.
Only the actual subsequent CFR iterations enter the existing linear sampling
law `P(t) = t / sum(1,...,T)`. The policy is a defined finite-compute heuristic;
no new equilibrium or safety guarantee is claimed.

## Finite measurements

1. Paired generic/direct 512-update timings at latest claim 8, 32 and 56;
   test actor 1 as well, and test evaluation without target accumulation.
2. Sweep direct batches 8, 16, 32, 64 and 128 at the same three claim locations,
   extending the late-root sweep through 256, 512 and 1,024.
   Include setup, two timing repeats and peak allocated memory.
3. Compare these policies against frozen 74k, 256 trajectories per seat:

| Configuration | Initial regrets | Actual CFR updates per solve |
|---|---|---:|
| cold512 | Zero / uniform initial strategy | 512 |
| hybrid15_128 | Hybrid prior, strength 15 | 128 |
| hybrid15_512 | Hybrid prior, strength 15 | 512 |
| hybrid1_512 | Hybrid prior, strength 1 | 512 |
| cold128 | Zero / uniform initial strategy | 128 |
| hybrid_only | Play the hybrid itself | None |

Keep numerical batch eight throughout the first policy comparison, with batch
one at the opening. A request's length does not change its numerical batch.
The capacity sweep is reported separately; small real groups can make large
batches wasteful despite higher throughput when full.

Matches integrate over private-hand pairs with blockers and use the existing
independently fitted action-control coefficients. Random uniforms are paired
by seat, trajectory, ply and draw channel. Each policy uses its own specified
linear iterate distribution. Differences against cold512 receive paired 95%
sampling intervals. These are fixed-opponent scores, not exploitability; the
proposal and evaluation opponent sharing an identity further limits generality.

## Completed speed and correctness results

At batch eight, the direct solver is 1.66x faster at claim 8, 2.10x at claim 32,
and 2.44x at claim 56 than the already optimised compact generic solver.
These are additional gains over the compact generic implementation.
The early-root final-iterate TV is 17.6%, with averaged value-target RMSE
difference 0.0135. Middle/late TVs are much smaller. Correct double-precision
updates do not imply identical long float32 CFR trajectories.

A separate full-size GPU double-precision backup check used all **246 hands**,
both actors, real ranges and random legal strategies. Every action-value check
passed; maximum root-value error was **4.07e-20**. The first attempt at this
check failed because the diagnostic had left part of the network on the CPU;
moving the whole model to CUDA fixed the harness. This did not affect any match.

The complete collection comparison used the same frozen model, seed, 128
trajectories and 512 CFR updates per local solve:

| Collection implementation | Seconds | PBS targets | Targets/second |
|---|---:|---:|---:|
| Compact generic | 61.70 | 162 | 2.63 |
| Compact specialised | 35.88 | 170 | 4.74 |

This is **1.72x faster complete collection**, or **1.80x target throughput**.
Floating-point differences change sampled paths, so the number of targets is
not identical. Existing exploration fallbacks occurred in both branches; one
impossible joint state was rejected in the direct branch. This comparison does
not include network fitting and is not a measured whole-training speedup.

![Specialised solver timings and complete target collection](../../figures/pbs55_two_action_speed_20261107.png)

### Batch sweep

Times below are milliseconds per root per CFR update, including target
accumulation. Claim indices are zero-based. Each measurement ran 128 updates;
the smaller of two repeats is shown. These are full batches, unlike many real
collection groups.

| Batch | Latest claim 8 | Latest claim 32 | Latest claim 56 |
|---:|---:|---:|---:|
| 8 | 0.3066 | 0.1360 | 0.0730 |
| 16 | **0.2993** | 0.1053 | 0.0382 |
| 32 | 0.3535 | **0.0977** | 0.0228 |
| 64 | 0.3863 | 0.1173 | 0.0155 |
| 128 | 0.3890 | 0.1315 | 0.0122 |
| 256 | — | — | **0.0106** |
| 512 | — | — | 0.0109 |
| 1,024 | — | — | 0.0128 |

Early roots plateau around 8–16; middle roots favour 32; late roots favour
256 among tested capacities. Late batch 256 improves full-batch throughput
about 6.9x versus batch eight, but that is **not** an additional overall speedup:
real requests must contain enough compatible roots to fill it. All policy and
collection comparisons above retained their fixed batch-eight convention.

## Completed policy results

All rows use the same frozen compact network and fixed 74k opponent, with 256
public trajectories per seat. Brackets are 95% sampling intervals. Times cover
both seats, including proposal inference. These are win rates, not exploitability.

| Policy | P1 win rate | P2 win rate | Match time |
|---|---:|---:|---:|
| Uniform initialisation, 128 updates | 48.255% [47.042, 49.467] | 44.922% [43.767, 46.077] | 22.31s |
| Uniform initialisation, 512 updates | 49.397% [48.304, 50.490] | 44.000% [42.584, 45.416] | 74.25s |
| Hybrid prior 15, 128 updates | 49.801% [48.784, 50.818] | 45.742% [44.565, 46.919] | 23.62s |
| Hybrid prior 15, 512 updates | 49.696% [48.347, 51.044] | 46.122% [44.915, 47.330] | 87.17s |
| Hybrid prior 1, 512 updates | 49.409% [48.076, 50.742] | 45.440% [44.074, 46.807] | 79.27s |
| Hybrid itself, no search | 49.503% [48.226, 50.780] | 50.534% [49.678, 51.391] | 3.21s |

![Whole-game policy comparisons with sampling intervals](../../figures/pbs55_two_action_policy_20261107.png)

The hybrid-only row is a self-play sanity/reference measurement: it is the same
frozen hybrid as the opponent. Separate seat estimates need not sum to exactly
100% because their sampled public trajectories differ.

### Paired differences

| Comparison | P1 difference, pp | P2 difference, pp |
|---|---:|---:|
| Hybrid 15 / 128 minus uniform / 128 | +1.546 [0.206, 2.886] | +0.820 [-0.619, 2.260] |
| Hybrid 15 / 128 minus uniform / 512 | +0.404 [-0.881, 1.689] | +1.742 [0.130, 3.355] |
| Hybrid 15 / 512 minus uniform / 512 | +0.299 [-1.343, 1.941] | +2.122 [0.470, 3.775] |
| Hybrid 1 / 512 minus uniform / 512 | +0.012 [-1.626, 1.650] | +1.441 [-0.120, 3.001] |
| Hybrid itself minus uniform / 512 | +0.106 [-1.429, 1.642] | +6.534 [4.818, 8.250] |

Intervals are nominal, without correction for testing several configurations.
This small screen identifies promising settings; it does not rank them reliably
across opponents or establish lower exploitability.

## Interpretation and next decision

1. **Adopt the specialised solver as the depth-two implementation.** Its algebra
   passes direct checks, and the complete collection speed gain is substantial.
   Retain the generic path for deeper trees and numerical comparisons. Float32
   trajectory identity is not guaranteed by this rearrangement.
2. **Hybrid initialisation is worth carrying forward as a candidate.** At 128
   updates it improves P1 against the same-budget uniform baseline; against
   uniform/512 it improves P2 at roughly one third the match time. It preserves
   the intended sampling over actual CFR iterations. More updates alone do not
   show a reliable monotonic improvement with the current frozen values.
3. **Search still gives up much of the hybrid's P2 strength.** The hybrid itself
   wins 50.53% in that seat versus 45.74–46.12% with the stronger initialisation.
   The experiment supports a useful prior, not the claim that search improves
   its proposal. Imperfect continuation values and shallow search remain
   plausible causes; this experiment does not separate them.
4. **No overnight configuration was silently changed.** Initialisation is wired
   into the full-history match evaluator. Using it in target collection still
   requires carrying those full histories through the collector; the measured
   collection speedup uses zero initial regrets. The large-batch capacities
   were benchmarked, not installed as a new production batching policy.

The next training decision should use these savings to test better learned
values/search, rather than assuming a longer frozen-value solve is sufficient.

## Artifacts

Remote directory: `artifacts/pbs55_two_action_20261107`.

- `summary.json`, `status.json`, `events.jsonl`, `runner.log`, `tests.log`.
- `*_evaluation.json`: scores and raw paired trajectory/control observations.
- Original run's `two_action_experiment.json`: small dashboard payload.
- Solver: `scripts/pbs_two_action.py`.
- Runner: `scripts/run_pbs55_two_action.py`.
- Tests: `tests/test_pbs_two_action.py`.
- Full-size/collection check: `scripts/check_pbs55_two_action_collection.py`.
- Same-budget and hybrid-only checks: `scripts/check_pbs55_hybrid_controls.py`.
- Local summary: `docs/data/pbs55_two_action_20261107.json`.
- Reproducible figures: `scripts/report_pbs55_two_action.py`.
- Small raw-results backup on the laptop:
  `artifacts/pbs55_two_action_results_20261107.tgz` (about 152 KiB), including
  all six evaluation files and logs. SHA-256 verified against the remote copy:
  `9842ad873d7e81f5adeaf9729cedd0f86e293d34373ec5e8cf400be7e21f27c0`.

The generic evaluator has an optional history-context hook for this proposal.
Existing search classes without that hook keep their previous behaviour.
