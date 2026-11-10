# Overnight review: 31 October, approximately 11:20 UTC

Read-only review of all three queues. No training, recipes, stopping rules or
publication schedules changed. Saved [score histories](../../data/showdown_overnight_20261031.json).

![Direct-D1 learning curves against measured training hours](../../figures/showdown_overnight_20261031.png)

## Results

All rows use completed1,048,576-game/seat evaluations. Gap is
`1 - P1 win rate - P2 win rate`, against each seat's own direct-D1 attacker.
CIs cover sampling uncertainty, not missed exploits.

| Game | Published update | Gap [95% CI] | Earlier reference | Interpretation |
| --- | ---: | ---: | ---: | --- |
| 4v4 | 13,000 | 3.977% [3.893%,4.061%] | 21.440% at2,000 | Large improvement; now slower, still learning |
| 2v5 | 25,000 | 1.030% [0.944%,1.116%] | 1.260% at17,000 | Diminishing return, recent curve nearly flat |
| 5v3 | 16,500 | 2.173% [2.089%,2.257%] | 3.168% at10,000 | Steady useful improvement |
| 3v5 | 17,500 | 2.296% [2.216%,2.375%] | 3.379% at11,000 | Steady useful improvement |
| 5v4 | 6,000 | 10.582% [10.507%,10.656%] | 15.131% at4,000 | Young policy, clear continued improvement |
| 4v5 | 6,000 | 11.253% [11.178%,11.328%] | 15.713% at4,000 | Young policy, clear continued improvement |

The completed5v3 update10,000 score is3.168%, differing from the earlier
chat observation of3.113%; use the completed-score reference above.

No additional game reached the0.5% stopping target overnight. The previously
parked5v2/4v3 and other parked games remain excluded from training.

## Interpretation

1. **Keep5v3 and3v5 running.** Their decreases are much larger than sampling
   uncertainty. Both are about one percentage point better than the late-night
   completed references, with continued improvement in the recent tail.
2. **2v5 is the clearest candidate to park or change deliberately.** It gained
   only0.23 percentage points from17k to25k. From22k to25k, the change is
   about0.039 points, small relative to the individual intervals. This is
   evidence of diminishing returns, not proof that further training cannot help.
3. **4v4 has not yet vindicated or ruled out the fresh hybrid approach.** Its
   P1/P2 direct-D1 wins are47.336%/48.687%. At13k it has only about3.6hours
   of measured training and remains at4M edges/update; the other active games
   use8M. A promotion to8M is a reasonable next step to discuss, not applied.
   Do not compare its3.98% direct-D1 gap directly to the historical2.274%
   mu/rho gap, which uses optimized-start attacks.
4. **5v4/4v5 are materially harder for this recipe at matched early updates.**
   At6k their gaps exceed10%, compared with6.60% for4v4,5.28% for5v3 and
   6.35% for3v5 at6k. Schedules differ, so these are descriptive comparisons,
   not controlled ablations. Their latest decreases still justify continuing.

## Operations and efficiency

All three queues were live and advancing, with no new scheduler errors.
Instantaneous GPU utilization was99–100% on this inspection (not an overnight
average). Edge controllers reported no limiting conditions. Free space was
approximately59GiB,36GiB and128GiB on18804/18805/18806 respectively.
The18805 machine's clock is about9.5minutes behind the laptop/other workers;
its older-looking timestamps did not indicate a stale or stopped queue.

The new games accumulated about2.3–2.5hours of measured training each, plus
about0.5hours of O4 fitting each. Remaining wall time includes evaluation,
checkpoint/load work, initial smoke and traversal/inference sweeps.
At update6k, the final65,536-game/seat evaluation blocks took31.87s for5v4
and23.75s for4v5. Extrapolating sixteen similar blocks gives about8.5/6.3minutes
per full publication evaluation, before additional setup overhead. Thus the
large early throughput benchmark does not describe mature-policy evaluation.

In the last completed5v4 visit, about30.1minutes went to measured training,
5.6minutes to O4, and24.8minutes to other work. The whole visit lasted60.5minutes.
This makes publication overhead a concrete efficiency opportunity. Consider
moving the mature8M runs to publication every1,000updates instead of500;
retain high-sample evaluations, but perform them less often. No such change
was made during this review.

## Proposed priorities

- Continue5v3,3v5,5v4,4v5.
- Consider8M for4v4 and a wider publication interval for mature runs.
- Discuss parking2v5 temporarily rather than assuming more of the same recipe
  will quickly reach0.5%.
- Defer launching5v5 until the new pair is better understood or a slot opens.
