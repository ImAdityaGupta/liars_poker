# Showdown: six-rank progress tracker

**29 November navigation note:** the dated training/VM updates below are historical. For the subsequent 5v5 work through the current G50 / 2x2_50 references, see the [research retrospective and graphs](showdown_rank6_5v5_research_journey.md) and [updating frozen-policy matrix](../experiments/showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md). Their head-to-head scores are not replacements for this table's restricted-D1 gaps.

**3 November 22:23 UTC:** current schedule and table refreshed. 5v5 is running
toward34k; completed32k D1 gap **6.470% [6.398%, 6.542%]**. 4v5 control40k:
**4.420%**; parked5v4@37k: **4.020%**. Both2v5 meta round7 own-D1 scores
are now listed below. Forks VM retired; its selected policies and meta policies
have verified laptop backups. Older dated notes below are historical.

**PBS research is a separate four-rank, ordinary18-claim game**, not a new
six-rank2v2 score. [Convergence audit](../experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md),
[deployment comparison](../experiments/showdown_rank6/2026-11-03_18-00-17_pbs18_search_deployment_comparison.md),
[bootstrap results](../experiments/showdown_rank6/2026-11-03_18-10-00_pbs18_bootstrapped_value_learning.md),
[sampled per-action comparison now running](../experiments/showdown_rank6/2026-11-03_22-20-45_pbs18_sampled_per_action_resolving.md).
[Code audit of ReBeL handoff](../experiments/showdown_rank6/2026-11-03_23-00-00_pbs18_rebel_handoff_code_audit.md)
confirms that block deployment is the relevant reference; per-action replacement
also reintroduces averaged terminal re-solving.

**2 November evening:** 5v4 parked; three matched 4v5 branches now rotate hourly
on18806: control, lower regret LR, and double regret fitting. 5v5 changes to
2,000-update publications after its pending14,500 boundary. 2v5 meta resumed
after the throughput audit: measured CFR updates1.604→1.124s, and a new packed
export takes5.244s with exactly matching policy tables. These are implementation
timings, not new policy-strength results.
[Audit, settings and evidence](../experiments/showdown_rank6/2026-11-02_18-30-00_cfr_speed_and_4v5_recipe_forks.md).

**2 November recovery:** 5v5 reached 13k updates, D1 gap **8.876%**;
5v4/4v5 reached completed 36k evaluations, gaps **4.043% / 4.520%**.
All16 allocations now have evaluated policies. Existing queues have resumed
after VM interruption; 5v5 additionally required CUDA BLAS handle
initialization before loading its full replay buffers to resume past13k.
2v5's 8k comparison finished (P2 improved; P1 nearly unchanged), and normal
meta round5 finished for both seats, with round6 P2 actively training again.
[Saved evidence](../data/showdown_recovery_20261102.json);
[longer-solve results](../experiments/showdown_rank6/2026-11-01_13-55-00_2v5_long_solve_followup.md#completed-results-2-november).

**1 November ~17:08 UTC:** 5v3/3v5 are now parked at user request, with resumable
checkpoints preserved. Their VM55757575 now runs **fresh 5v5 only**, using the
four-decision hybrid and 1M/2M/4M/8M edge ramp. GPU smoke passed; automatic
batch tuning precedes training. Dashboard18805 retains the earlier game views.
Other GPUs continue unchanged: 5v4/4v5 on18806 and 2v5 meta plus its queued8k
follow-up on18807. This supersedes the recovery/queue descriptions below.
[5v5 recipe and launch](../experiments/showdown_rank6/2026-11-01_17-08-00_5v5_fresh_hybrid.md).

**1 November restart correction:** the 05:35 dashboard caches understated
overnight progress. Live VM files show 5v4/4v5 at 19k, gaps **5.303% / 5.345%**;
their hourly queue has resumed. 2v5 reached P1 candidate 3 before its disk guard;
approved intermediate-export compression recovered about14GiB and the queue
resumed with28GiB free. The
5v3/3v5 host currently lacks restart resources; bounded retries are running.
[Recovered results and correction](../experiments/showdown_rank6/2026-11-01_12-15-00_credit_interruption_review.md).

**1 November 12:15 UTC:** all three VMs are currently stopped following the
credit interruption. Last successful dashboard fetches were around 05:35 UTC;
cached running labels are stale. Latest completed gaps: 5v3 1.546% (26.5k),
3v5 1.774% (28k), 5v4 5.655% (16k), 4v5 5.642% (16k).
2v5 P1 candidate 2 reached 2k updates but its final export/evaluation was not
confirmed. [Interruption review](../experiments/showdown_rank6/2026-11-01_12-15-00_credit_interruption_review.md).

**1 November follow-up:**5v3/3v5 resumed after approved snapshot thinning
(~59GiB free).2v5 resumed with faster parallel CFR gathers and verified lossless
checkpoint compression; all historical meta scores now have1,048,576 games.
[Precision results and optimization](../experiments/showdown_rank6/2026-11-01_05-00-00_2v5_cfr_optimization_and_precision.md).
5v4/4v5 continues unchanged. This supersedes the paused-state notes below.

**1 November review:** [Results and graphs for all three GPUs](../experiments/showdown_rank6/2026-11-01_04-45-00_three_gpu_review.md).
5v4/4v5 are still training;5v3/3v5 stopped at the disk guard.2v5 meta filled
its disk during a checkpoint save; approved cleanup recovered20.8GiB and the
meta-only worker resumed with a new pre-save space guard.4v4 remains parked.
Main table now includes all15 trained allocations.2v5 lists the frozen25k
baseline because the first meta candidates do not establish a clear gain.

**31 October refinement update:** 2v5 neural training is parked at the frozen
25k publication. Separate four-claim meta loops now refine both seats.
**GPU58333403 is dedicated to this meta run;4v4 is parked** at the user's
evening request. [Experiment, first result and measured batching](../experiments/showdown_rank6/2026-10-31_13-00-00_2v5_four_claim_meta.md);
[meta dashboard18807](http://localhost:18807). Other GPUs are unchanged.
5v4/4v5 now fit/evaluate every1,000 updates after their pending publication.

**Updated 30 October 2026 (migration and 4v2 final result).** Six ranks, four suits; rank-high, pair, two pair,
trips, full house and quads. No straights, flushes or EXACT. Start with two
cards each; the round loser gains a card and is eliminated on reaching six.

Each row is an **ordered allocation**: P1 opens, P2 responds. Thus 2v3 and
3v2 need separate training. One run learns both seats for its allocation.
**16 of 16 allocations have evaluated policies.** The original Showdown GPU was
retired after verified migration and4v2-hybrid's completed13,000-update O4/evaluation.
The retained machines run5v5 alone and PBS research. 2v5 meta is paused; the forks VM has been retired after verified backup.
5v3/3v5 are parked at user request;4v4's fresh hybrid is also parked.
5v2,2v4,3v3,3v4 and4v3 reached their stopping targets;2v3-hybrid
is parked after15,000 updates and3v2 is done for this phase.
Historical neural runs remain preserved. This tracks
single-round strength, not an equilibrium of the full multi-round match.

**31 October scheduling:** existing4v4/2v5/5v3/3v5 now park automatically on
the first completed1M-game/seat publication with D1 gap<=0.5%. A third5090
is running fresh5v4/4v5 hybrids, hourly rotation, with **no stopping rule**;
see [recipe and machine checks](../experiments/showdown_rank6/2026-10-31_01-00-00_5v4_4v5_hybrid_rotation.md)
and [dashboard18806](http://localhost:18806). Their edge ramp is1M/2M/4M/8M
at updates0/500/1500/4000, with O4/evaluation every500.

## Coverage

Latest table refresh: **3 November 22:23 UTC**. Updated5v5@32k from the live VM, 4v5 control40k and5v4@37k from verified archives, and both round7 meta D1 scores below. Other rows retain their previous references. [5v5 evidence](../data/showdown_55_32000_20261103.json), [archived scores](../data/showdown_archived_scores_20261103.json).


**29 October refresh:** the table now includes the latest completed hybrid
publications for 2v3, 2v4, 4v2, 3v3, 3v4 and 4v3. These replace the older
neural baselines in the main table; selection is by latest completed publication,
not by lowest observed gap. The saved exports retain neural baselines too:
[Showdown scores](../data/showdown_rotation_scores_20261029.json),
[3v4/4v3 scores](../data/showdown_hybrid34_scores_20261029.json).

**Current schedule (3 November, 22:23 UTC):**

- **18805 / VM55757575:** 5v5 only, 8M intended edges/update, O4 and
  1,048,576-game/seat evaluation every2,000 updates. Latest completed32k;
  next publication34k. GPU observed98% busy,24GiB free.
- **Former18806:** 4v5 forks and5v4 parked; VM retired after verified laptop
  backup. Selected control40k and5v4@37k policies retained.
- **VM58333403:** 2v5 meta paused; GPU now runs the PBS18 research comparison.
  No new six-rank meta rounds are queued.

The historical4v4 policies below remain the selected reference. Its separate
[fresh hybrid experiment](../experiments/showdown_rank6/2026-10-30_23-15-10_fresh_4v4_hybrid.md)
is parked. Neural hybrid queues retune traversal/inference batching after the
first publication and edge-budget increases.

The representative 3v4 budget pilot found only **4.5% higher update throughput
at16M than8M**; both queues retain8M. [Measurements and limitations](../experiments/showdown_rank6/2026-10-29_04-05-34_3v4_4v3_hybrid_rotation.md#29-october-does-increasing-roots-improve-throughput).

- [5v5 recipe](../experiments/showdown_rank6/2026-11-01_17-08-00_5v5_fresh_hybrid.md), [dashboard18805](http://localhost:18805).
- [5v4 / 4v5 recipe](../experiments/showdown_rank6/2026-10-31_01-00-00_5v4_4v5_hybrid_rotation.md), [dashboard18806](http://localhost:18806).
- [2v5 meta experiment](../experiments/showdown_rank6/2026-10-31_13-00-00_2v5_four_claim_meta.md), [dashboard18807](http://localhost:18807).

Win rates are the named player's wins against its own restricted attacker,
not head-to-head wins between the listed policies. Higher is better.
**Gap = 1 − (P1 win rate + P2 win rate)**, displayed as a percentage.
With exact best responses this would be exploitability in our convention;
these approximate attacks can miss exploits, even when the measured gap is zero.

**The rows do not all use equally strong evaluation.** In particular, 4v4 uses
optimized early play + own frozen D1, whereas the other allocations use direct
D1. Its larger gap is therefore not evidence that it has a worse policy.
Treat this as a coverage tracker, not a cross-game strength ranking. The
attacker column makes the distinction explicit; CIs cover sampling noise only.

| P1 cards | P2 cards | Status | P1 policy / win rate | P2 policy / win rate | Gap [95% sampling CI] | Attacker |
| ---: | ---: | --- | --- | --- | --- | --- |
| 2 | 2 | Paused; scored O4 at 4,250 | 50.0108% [49.9448, 50.0769] | 49.3458% [49.2600, 49.4317] | 0.643% [0.535%, 0.752%] | Direct D1 |
| 2 | 3 | Parked; hybrid O4 at 15,000 | 44.6641% [44.5941, 44.7341] | 55.1615% [55.0926, 55.2304] | 0.174% [0.076%, 0.273%] | Direct D1 |
| 2 | 4 | Parked; hybrid O4 at 14,500 | 37.4111% [37.3394, 37.4827] | 62.0955% [62.0470, 62.1439] | 0.493% [0.407%, 0.580%] | Direct D1 |
| 2 | 5 | Frozen hybrid25k; meta parked after round7 | 33.5462% [33.4792,33.6132] | 65.4239% [65.3706,65.4773] | 1.030% [0.944%,1.116%] | Direct D1 |
| 3 | 2 | Done; neural O4 at 11,500 | 59.4044% [59.3752, 59.4337] | 40.5368% [40.4956, 40.5781] | 0.059% [0.008%, 0.109%] | Direct D1 |
| 3 | 3 | Parked; hybrid O4 at 13,500 | 50.8253% [50.7587, 50.8918] | 48.7062% [48.6411, 48.7713] | 0.469% [0.375%, 0.562%] | Direct D1 |
| 3 | 4 | Parked; hybrid O4 at 22,500 | 44.0468% [43.9804, 44.1132] | 55.4540% [55.4003, 55.5077] | 0.499% [0.414%, 0.585%] | Direct D1 |
| 3 | 5 | Parked; hybrid O4 at 30,500 | 39.2434% [39.1779, 39.3089] | 59.0864% [59.0365, 59.1364] | 1.670% [1.588%, 1.753%] | Direct D1 |
| 4 | 2 | Parked; hybrid O4 at 13,000 | 62.9178% [62.8588, 62.9769] | 36.7661% [36.6973, 36.8349] | 0.316% [0.225%, 0.407%] | Direct D1 |
| 4 | 3 | Parked; hybrid O4 at 34,000 | 55.7737% [55.7143, 55.8330] | 43.7387% [43.6671, 43.8104] | 0.488% [0.395%, 0.581%] | Direct D1 |
| 4 | 4 | Rho final strong evaluation complete | **Mu11+S1: 48.9551% [48.9274, 48.9828]** | **Rho07 extended 5k+S2: 48.7711% [48.7436, 48.7986]** | **2.274% [2.219%, 2.329%]** | Optimized start + D1 |
| 4 | 5 | Parked; control O4 at 40,000 | 42.6981% [42.6684, 42.7278] | 52.8817% [52.8569, 52.9064] | 4.420% [4.382%, 4.459%] | Direct D1 |
| 5 | 2 | Parked; hybrid O4 at 17,000 | 65.6038% [65.5484, 65.6592] | 34.0259% [33.9574, 34.0944] | 0.370% [0.282%, 0.458%] | Direct D1 |
| 5 | 3 | Parked; hybrid O4 at 31,000 | 58.7650% [58.7098, 58.8202] | 39.8291% [39.7637, 39.8944] | 1.406% [1.320%, 1.491%] | Direct D1 |
| 5 | 4 | Parked; hybrid O4 at 37,000 | 51.5410% [51.4889, 51.5930] | 44.4387% [44.3793, 44.4981] | 4.020% [3.941%, 4.099%] | Direct D1 |
| 5 | 5 | Training; hybrid O4 at 32,000 | 45.2444% [45.1945, 45.2942] | 48.2857% [48.2332, 48.3382] | 6.470% [6.398%, 6.542%] | Direct D1 |

The fifteen non-4v4 evaluated allocations use each seat's own tensor D1 attacker:
4,194,304 games/seat for3v2 and the4v5 control, and1,048,576 for the others. Their gap CIs use the
evaluator's paired score covariance. The stronger4v4 evaluation is detailed below.

<!-- CURRENT_META_SCORES -->

**2v5 meta update (3 November):** the main row retains the frozen25k hybrid reference. Latest completed results for each seat and attack are below; rows can refer to different candidates while final diagnostics are pending. Each uses1,048,576 games. These are not head-to-head scores.

| Target seat | Attack | Latest completed candidate | Target wins [95% sampling CI] |
| --- | --- | ---: | ---: |
| P1 | Own D1 | 7 | 33.5896% [33.5262, 33.6530] |
| P1 | Optimized start + own frozen D1 | 3 | 33.8271% [33.7594, 33.8949] |
| P2 | Own D1 | 7 | 65.2926% [65.2425, 65.3427] |
| P2 | Optimized start + own frozen D1 | 3 | 65.2119% [65.1595, 65.2643] |

Meta training is paused. Round7 playable policies for both seats are backed up on the laptop; unfinished P2 round8 is not a completed policy. The optimized-start rows above retain their older candidate3 measurements and are not round7 results. [Verified backup](../experiments/showdown_rank6/2026-11-03_04-21-09_compact_backup_and_gpu_plan.md).

<!-- END_CURRENT_META_SCORES -->

**3v2 precision completed:** all seven O4 snapshots from 8,500 through 11,500
now have 4,194,304 games/seat. The latest gap is **0.0587% [0.0082%, 0.1093%]**.
It improved over 8,500, but not measurably over 10,500. 3v2 is now considered done
for this training phase. [Seven-snapshot plot, scores and paired changes](../experiments/showdown_rank6/2026-10-28_23-18-50_3v2_precision_and_allocation_review.md).

The 4v4 gap is **2.2738 percentage points [2.2186, 2.3291]**, for Mu11+S1 and **extended rho07+S2 at 5,000 updates**, each measured with
4,194,304 games against its own optimized-start + frozen-D1 attacker. The gap
CI conservatively sums marginal standard errors to allow unknown covariance.
[Calculation](../data/showdown_rank6_gap_20261029.json). This is a restricted-
attacker gap, not certified exploitability; P1 and P2 attacks use different
early decision cutoffs.

## 4v4 evidence (69 claims)

### Why its gap is not directly comparable to the other allocations

For the same extended rho07 P2 policy, direct D1 gives **49.3498%** target
wins, while optimized first two P1 decisions + own frozen D1 gives
**48.7711%**: the stronger attack finds another **0.5787 percentage points**.
That difference alone increases a combined two-seat gap by0.5787points if
the P1 measurement is held fixed. This does not quantify the corresponding
P1-side difference, or establish the true exploitability of either seat.
We retain the stronger4v4 result and label it, rather than weakening evaluation
to make its headline gap look comparable. A fairer common-method comparison
would report direct-D1 and stronger-attack gaps separately for every allocation.


**All 27 rho/reference evaluations and both P1 precision replays are complete.**
The rho meta loop is stopped by user decision: no additional menu expansion.
**Completed:** extended rho07 at 5k now has its own optimized-start + D1 score.
No further training or meta iterations are running on the rho pipeline.

| Policy | Target seat | Attacker | Win rate [95% sampling CI] |
| --- | --- | --- | --- |
| M10+B | P1 | Optimized first P2 decision + own frozen D1 | **48.6709% [48.6436, 48.6982]** |
| Mu11+S1 | P1 | Optimized first P2 decision + own frozen D1 | **48.9551% [48.9274, 48.9828]** |
| R06+B | P2 | Optimized first two P1 decisions + own frozen D1 | **47.9974% [47.9705, 48.0244]** |
| rho01+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **46.3355% [46.3058, 46.3652]** |
| rho02+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **47.9924% [47.9641, 48.0207]** |
| rho03+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.3176% [48.2908, 48.3445]** |
| rho04+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.3989% [48.3721, 48.4257]** |
| rho05+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.4179% [48.3910, 48.4448]** |
| rho06+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.4253% [48.3978, 48.4529]** |
| rho07+S2 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.4234% [48.3970, 48.4499]** |
| Extended rho07, 5,000 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.7711% [48.7436, 48.7986]** |
| Extended rho07, 5,000 | P2 | Direct own D1 (supporting diagnostic) | **49.3498% [49.3215, 49.3780]** |

All rows above use 4,194,304 games. Original rho policies use their 2,000-update snapshots.
Mu11 beats M10 against their respective saved attackers by **+0.2842 percentage
points [0.2598, 0.3087]** on matched streams. Rho07 minus rho06 is **−0.0019
points [−0.0224, +0.0186]**: no measurable meta-iteration gain.

![Rho final meta and stronger-attacker results](../figures/rho_final_meta_20261029.png)

[Full rho results and extension figure](../experiments/69_claim/2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md#final-results-completed-5k-diagnostic-29-october-write-up).

Error bars are 95% sampling CIs. The curves use different attackers. The final
point is a reconstructed extension; its 2k policy did not exactly reproduce
original rho07. The final strong score improves on original rho07 by
**+0.3477 points [0.3231, 0.3722]** on matched evaluation streams.

| Extended rho07 updates | P2 wins vs direct D1 [95% CI] | Games |
| ---: | --- | ---: |
| 500 | 48.4633% [48.4105, 48.5160] | 1,048,576 |
| 1,000 | 48.7033% [48.6497, 48.7570] | 1,048,576 |
| 1,500 | 48.8899% [48.8362, 48.9437] | 1,048,576 |
| 2,000 | 48.9848% [48.9312, 49.0385] | 1,048,576 |
| 2,500 | 49.2234% [49.1677, 49.2792] | 1,048,576 |
| 3,000 | 49.2579% [49.2028, 49.3130] | 1,048,576 |
| 3,500 | 49.2844% [49.2285, 49.3404] | 1,048,576 |
| 4,000 | 49.2977% [49.2417, 49.3536] | 1,048,576 |
| 4,500 | 49.3193% [49.2632, 49.3754] | 1,048,576 |
| 5,000 | 49.3498% [49.3215, 49.3780] | 4,194,304 |

On the shared first 1,048,576 games, 5,000 vs 4,000 updates improves by
**+0.0415 points [0.0210, 0.0621]**; vs 4,500 by **+0.0199 [0.0033, 0.0365]**.
These paired differences use the same-sized subset, so they differ slightly
from subtracting the full-sample means in the table. Gains persist but diminish.
At the measured ~5 seconds/update, another 1,000 updates costs ~85 minutes
of solving plus loading/evaluation. No further solve has been launched.

[Precision evidence](../data/showdown_rank6_precision_final_20261028.json),
[paired comparisons](../data/rho_paired_late_comparisons_20261028.json),
[implementation and validation report](../experiments/69_claim/2026-10-28_20-56-38_69_claim_rho_tensor_precision.md).
These are restricted-attacker scores, not exact exploitability. CIs cover
sampling noise only, not missed exploits or continuation-estimation error.

Sources: [policy index and artifact locations](best_policies_by_spec.md#69-claim-policies-by-seat),
[matched Mu11/M10 review](../experiments/69_claim/2026-10-27_04-38-24_69_claim_mu11_m10_matched_final_review.md),
[rho score extract](../data/showdown_rank6_rho_status_20261027.json),
[higher-sample three-policy replay](../data/showdown_rank6_precision_20261027.json).
The old 18/18e and 30-claim results use different rules and do not fill rows here.

[Recipe history](69_claim_neural_cfr_plus_recipe_and_lessons.md)
and [asymmetric implementation](asymmetric_hand_sizes.md).
