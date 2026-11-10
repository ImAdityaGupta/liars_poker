# Showdown 3v2: seven-snapshot precision replay

28 October2026. Training paused cleanly at user request; it remains paused.
Extended existing D1 evaluation streams from1,048,576 to4,194,304 games per seat
for the seven latest published O4 policies. Policy hashes, seed20261028,
tensor evaluator and hand weighting are unchanged. Existing samples are reused.
The gap CI uses the paired covariance of the two attacker-score columns.

![3v2 precision curve](../../figures/showdown_3v2_precision_20261028.png)

| O4 update | P1 wins | P2 wins | D1 gap [95% sampling CI] |
| ---: | ---: | ---: | --- |
| 8,500 | 59.3083% | 40.5622% | 0.1296% [0.0794%, 0.1798%] |
| 9,000 | 59.3207% | 40.5450% | 0.1344% [0.0835%, 0.1853%] |
| 9,500 | 59.3472% | 40.5564% | 0.0964% [0.0460%, 0.1468%] |
| 10,000 | 59.3687% | 40.5384% | 0.0930% [0.0419%, 0.1440%] |
| 10,500 | 59.3779% | 40.5602% | 0.0619% [0.0126%, 0.1112%] |
| 11,000 | 59.3972% | 40.5251% | 0.0777% [0.0259%, 0.1295%] |
| 11,500 | 59.4044% | 40.5368% | 0.0587% [0.0082%, 0.1093%] |

## Paired changes

Negative values mean the latest snapshot has a lower gap. All comparisons
use the same4,194,304 counter-stream positions.

| Latest vs earlier | Gap change [95% CI], percentage points |
| --- | --- |
| 11,500 vs 11,000 | -0.0190 [-0.0473, +0.0094] |
| 11,500 vs 10,500 | -0.0032 [-0.0317, +0.0253] |
| 11,500 vs 10,000 | -0.0342 [-0.0635, -0.0050] |
| 11,500 vs 9,500 | -0.0377 [-0.0723, -0.0030] |
| 11,500 vs 9,000 | -0.0756 [-0.1129, -0.0384] |
| 11,500 vs 8,500 | -0.0708 [-0.1110, -0.0307] |

## Interpretation and next decisions

A small D1 gap is evidence against this restricted attacker, not a certificate
of Nash equilibrium. Near-zero estimates justify checking attacker strength
before spending more on the same training recipe. Do not clip intervals at zero.
No allocation was removed or resumed during this evaluation.

The2v4 and4v2 late-fitting plans are still pending their next visits; their
flat recent curves do not yet test those plans.3v3 remains the clearest case
for more training;2v3 appears to have substantially slowed.

Execution:8,192/32,768/65,536 trajectory batches checked;65,536 selected,
65,536 inference rows. Save262,144-game blocks, one GPU owner, no Python game loop.
VM artifacts: `artifacts/showdown_rank6_rotation_20261028/precision_3v2`.
[Saved scores and comparisons](../../data/showdown_3v2_precision_20261028.json).

## Accepted allocation decision, 28 October

3v2 is done for the current training phase; 2v3 is parked. Both retain their checkpoints and policies. Resume the repeating **3v3 -> 2v4 -> 4v2** rotation, with a fresh 75-minute visit for 3v3, 4M intended edges/update and O4 publication/evaluation every 2B intended edges. Existing 2v4 fitting changes and the conditional 4v2 fitting change remain scheduled. No changes to the separate rho diagnostic. Dashboard: http://localhost:18804.
