# Overnight progress and credit interruption

## Correction after restarting the VMs

The initial review below used stale local caches. Access to the VM files after
restart showed that training continued well beyond 05:35 UTC; that was a
dashboard transport interruption, not the training shutdown time. **The earlier
inference about little further overnight progress was incorrect.**

- 5v4 and 4v5 both published at 19,000 updates overnight, with direct-D1 gaps
  **5.303%** and **5.345%**, respectively. Saved checkpoints extend to around
  10:06 and 09:48 UTC. Their hourly rotation resumed on 1 November around 12:41
  UTC; 5v4 was observed advancing at update 19,655, GPU utilization 100%.
- 2v5 completed P1 candidate 2 and P2 candidate 3, then reached P1 candidate 3
  update 1,500 before its disk guard stopped it. Last resumable checkpoint was
  update 1,260. Candidate 2 P1 direct-D1 wins: **33.581% [33.517%, 33.644%]**;
  optimized-start + own-D1 wins: **33.829% [33.762%, 33.897%]**. Candidate 2 P2
  optimized-start + own-D1 wins: **64.687% [64.633%, 64.741%]**. Candidate 3 P2
  direct-D1 wins: **65.298% [65.249%, 65.347%]**. All use 1,048,576 games.
- The 5v3/3v5 host rejected restart attempts because resources were unavailable;
  its later on-disk progress remains unknown. A bounded local retry helper now
  attempts the same existing VM every five minutes for at most two hours.
- User explicitly approved lossless archiving of completed intermediate meta
  exports to resolve the new space guard. Each archive is checked against every
  original file's SHA-256 before replacing the original intermediate directory.
  Final exports, active solves, checkpoints, scores and continuation tables stay
  in place. The manifest is `intermediate_compression_20261101.json` in the meta
  run; archived intermediates can be restored by extracting their `.tar.zst`.
  Compression completed for 21 intermediate exports, recovered about14GiB,
  and left28.2GiB free. The meta-only coordinator restarted around12:46 UTC.

Fresh evidence: `artifacts/overnight_credit_review_20261101/resumed_18806.json`
and `resumed_18807.json`. The following records the original cache-only review,
not the final recovered overnight results.

## Original cache-only observations

Reviewed 1 November around 12:15 UTC. Vast reports all three existing instances
as stopped/exited. No machines were restarted and no new experiments were launched
for this review. The local dashboard caches last fetched successfully around
**05:35 UTC**. Thus their old `running` labels are stale; the exact shutdown time
and final on-disk checkpoint state remain unverified until the machines restart.

Captured evidence: `artifacts/overnight_credit_review_20261101/views_18805.json`,
`views_18806.json`, and `views_18807.json`.

## Latest completed neural evaluations

Gap is 1 minus the sum of each seat's win rate against its own direct D1 attacker.
Lower is better; this is a restricted-attacker metric, not exact exploitability.
Each evaluation uses 1,048,576 games per seat. Intervals cover sampling noise.

| Game | Published update | Gap [95% CI] | Last observed training update |
|---|---:|---:|---:|
| 5v3 | 26,500 | 1.546% [1.461%, 1.631%] | 26,690 |
| 3v5 | 28,000 | 1.774% [1.693%, 1.855%] | 28,027 |
| 5v4 | 16,000 | 5.655% [5.579%, 5.732%] | 16,675 |
| 4v5 | 16,000 | 5.642% [5.565%, 5.718%] | 16,385 |

Relative to the preceding early-morning review, 4v5 produced a new publication:
5.903% at 15k to 5.642% at 16k. Both seats improved. 5v3's additional publication
was essentially flat (1.538% at 26k to 1.546% at 26.5k); that difference is small
relative to sampling uncertainty. No new completed publications were captured
for 3v5 or 5v4 after that review.

## 2v5 meta loop

P1 candidate 2 reached **2,000/2,000 CFR+ updates**, with the optimized path
running at about **0.95 seconds/update**. The last cached state did not yet mark
its final publication complete, and no candidate-2 P1 evaluation was recorded.
Do not infer that the final export/checkpoint finished from the update counter.
There are no newly recorded evaluation scores beyond the previous million-game
rescoring and no recorded round-3 continuation columns.

The established results therefore remain unchanged: P1 candidate 1's direct-D1
win rate is 33.579% versus baseline 33.546%, with overlapping intervals. For P2,
candidate 2 scores 65.307% against direct D1 versus baseline 65.424%. Candidate 1
also regressed against its optimized-start + own-D1 attacker, from baseline
63.042% to 62.121%. The meta run has not yet established a robust improvement.

See the [precision and optimization report](2026-11-01_05-00-00_2v5_cfr_optimization_and_precision.md)
for full intervals, graphs, and the distinction between the two attacker metrics.

## Interpretation

The interruption occurred shortly after the last fixes/resume, judging from the
cached readings. There was useful progress, particularly another 4v5 publication
and completion of P1 candidate 2's numerical updates, but no further completed
meta round or long overnight training stretch is evidenced. Before resuming,
check the actual checkpoint/export integrity and available disk space on each VM.
