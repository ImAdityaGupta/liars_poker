# First-move rules suggested by the 5v5 experiments

Review snapshot: 2026-11-25T22:26:13.302664+00:00.

## What the latest evaluation says

The refit has not established an improvement. Ordinary-D1 estimates use exact opening integration, a fixed CALL frontier baseline and suffix controls. Minimum-raise rows retain the original scorer. These restricted attack scores do not establish Nash equilibrium play.

| Policy | Attacker prefix | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |
|---|---:|---:|---:|---:|
| Refit4k | 0 | 49.236% [48.350, 50.122] | 50.197% [49.822, 50.572] | 0.567 [-0.395, 1.529] |
| Refit4k | 1 | 49.339% [47.955, 50.724] | 49.161% [48.105, 50.217] | 1.500 [-0.241, 3.241] |
| Refit4k | 2 | 52.467% [51.213, 53.722] | 47.080% [45.517, 48.644] | 0.452 [-1.553, 2.457] |
| Large4k | 0 | 49.519% [48.990, 50.049] | 50.064% [49.944, 50.185] | 0.416 [-0.127, 0.960] |
| Large4k | 1 | 49.864% [48.848, 50.881] | 48.229% [47.261, 49.196] | 1.907 [0.504, 3.310] |
| Large4k | 2 | 51.676% [50.576, 52.775] | 49.210% [48.283, 50.137] | -0.886 [-2.324, 0.553] |
| Large8k | 0 | 49.892% [49.390, 50.393] | 50.086% [49.976, 50.196] | 0.023 [-0.490, 0.536] |
| Large8k | 1 | 49.261% [48.368, 50.154] | 48.870% [48.084, 49.657] | 1.868 [0.679, 3.058] |
| Large8k | 2 | 51.541% [50.545, 52.537] | 47.823% [46.902, 48.744] | 0.636 [-0.721, 1.993] |

## Exact opening inspection

CPU-only inspection of all 246 rank-count hands, weighted by the exact 24-card/five-card deal distribution. Each compressed policy contributed only 67,896 bytes of root action data; metadata was hash-checked. These are exact saved strategy probabilities, not sampled frequencies. GPU evaluation continued throughout.

![Opening distribution and sixes-dependent pair choice](figures/2026-11-25_opening_rules.png)

| Policy | High card | Pair | Other | High 1 | High 2 | High 6 |
|---|---:|---:|---:|---:|---:|---:|
| C2 | 51.29% | 48.55% | 0.159% | 1.95% | 2.04% | 40.70% |
| C4 | 69.16% | 30.69% | 0.150% | 13.00% | 1.41% | 44.89% |
| Large4k | 65.24% | 34.60% | 0.164% | 24.91% | 27.46% | 0.98% |
| Large8k | 67.41% | 32.44% | 0.146% | 29.77% | 34.08% | 0.24% |
| Refit4k | 27.17% | 72.69% | 0.145% | 0.20% | 0.20% | 26.01% |

C4 and Large8k both open high card roughly two-thirds of the time, but choose radically different ranks. C4 puts 44.89% of all opening mass on high 6; Large8k puts 63.85% on high 1/high 2 and only 0.24% on high 6. The refit then changes the total high-card share to 27.17%. This rules out claiming a stable universal opening mix from the current evidence.

The refit comparison changes M and cold-versus-growth initialization; it is not a clean causal isolation of M. The cancelled matched control is not reconstructed here.

## The useful partial rule

1. **Most openings are high card or pair.** In all these saved search policies they account for more than 99.8% of deal-weighted play. Two pair, trips and full houses are almost never announced immediately; rare quad hands are an exception.
2. **Do not simply announce your strongest made hand.** Low pairs/trips often lead to high-card openings. Holding more sixes, especially three, consistently shifts probability toward claiming 66.
3. **Mix and bluff.** The named rank need not be in your hand; this pattern persists across the very different aggregate mixes. This is a description of learned/search policies, not a recommendation to use independent random bluffs.

| Sixes held | C2 opens 66 | C4 opens 66 | Large8k opens 66 | Refit4k opens 66 |
|---:|---:|---:|---:|---:|
| 0 | 15.8% | 20.5% | 17.8% | 27.7% |
| 1 | 12.9% | 16.3% | 14.4% | 22.4% |
| 2 | 35.2% | 46.4% | 39.1% | 62.5% |
| 3 | 84.1% | 85.4% | 83.3% | 94.6% |

These rows average over the other cards; they are not a complete decision rule. Four sixes are excluded because claiming quads is then an important option.

| Private hand | C4: high-card probability | Large8k | Refit4k | Large8k most likely moves |
|---|---:|---:|---:|---|
| 12345 | 85.3% | 81.9% | 38.7% | 2 high: 45.3%, 1 high: 31.9% |
| 11226 | 90.3% | 86.4% | 28.2% | 1 high: 41.2%, 2 high: 41.2% |
| 11126 | 94.6% | 90.0% | 47.3% | 2 high: 49.4%, 1 high: 34.7% |
| 12366 | 40.9% | 47.4% | 15.1% | 66: 48.6%, 2 high: 27.3% |
| 44666 | 41.4% | 49.6% | 16.0% | 66: 47.6%, 2 high: 32.6% |
| 16666 | 17.3% | 8.5% | 14.2% | 6666: 88.1%, 2 high: 3.5% |

### Support and stability

| Policy | High-card named rank absent | Pair named rank absent | Pair named rank held once |
|---|---:|---:|---:|
| C2 | 37.0% | 28.6% | 30.2% |
| C4 | 37.9% | 30.8% | 30.9% |
| Large4k | 37.3% | 30.3% | 30.9% |
| Large8k | 37.4% | 30.4% | 31.0% |
| Refit4k | 38.4% | 29.7% | 30.8% |

Percentages in this table are conditional on choosing the corresponding opening category. The combined ten-card claim may still be true when P1 lacks the named rank.

## What we still cannot infer

- Near-zero D1 gap does not imply near-zero true exploitability. The minimum-raise tests expose additional weaknesses, particularly in P2.
- A tightly converged CALL/M opening game can still have inaccurate continuation values. The reported fixed-game residual fell from 0.0495 pp to 0.0172 pp between 4k and 8k; that certifies neither the full game nor the leaf model.
- Equilibrium action frequencies need not be unique. Large frequency changes can also arise from nearly indifferent choices; frequencies alone do not distinguish this from a wrong continuation model.
- The old 4v4 M/mu tendency toward almost all pair openings does not transfer directly to this 5v5 game.

## Most direct next diagnostic for the opening question

Measure per-hand action-value differences, not only opening percentages: high card versus pair, and which rank within each. First compute them cheaply against the saved opponent in each frozen CALL/M tree, then check robustness across credible continuation models and stronger attackers. Small value differences would explain unstable frequencies; large differences that reverse with M would implicate continuation modeling. Neither alone proves full-game equilibrium. This review only reads existing policies and does not launch that diagnostic.

Evidence: `docs/data/pbs_opening_rules_20261125.json`; extraction `scripts/analyze_pbs_opening_rules.py`; report/figure `scripts/report_pbs_opening_rules.py`. Earlier hybrid/neural comparison: [13 November report](2026-11-13_15-15-00_5v5_opening_policy_comparison.md).

### Relative hand choices survive some aggregate changes

- C4 versus Large8k: deal-weighted correlation of per-hand high-card probability **0.925**.
- Large8k versus Refit4k: deal-weighted correlation of per-hand high-card probability **0.789**.

This is descriptive: the policies largely agree on which hands are relatively more suited to high-card openings even while disagreeing on the overall rate. It is not an equilibrium guarantee.

The Large4k, Large8k and Refit4k root rows also reproduce the independent saved CFR telemetry within 0.00002 percentage points.
