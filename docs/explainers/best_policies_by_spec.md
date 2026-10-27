# Best policies by spec

**Updated 27 October 2026.** Selected saved policies and best recorded results, with their evaluation limits. The small-spec archive is retained below; 18e and mu are archived, their VMs were destroyed with approval, and rho continues.

## Quick selection

| Game / use | Policy | Evidence and qualification |
| --- | --- | --- |
| Ordinary 18 claims: lowest recorded exact score | **ramp8m**, 885-minute O4 | **0.00029145** exact exploitability. Tabular regrets, neural average; not fully neural training. |
| Ordinary 18 claims: fully neural training | **O_inverse_P_adaptive**, update 17,500 | **0.00070785** exact. The later adaptive-LR run supersedes the old 0.000826 entry. |
| **18e**, with EXACT | **ramp8m**, 135-minute O4 | **0.00108028** exact at update 17,989; best published snapshot before pausing at update 19,767. Laptop backup below. |
| 30 claims | **5090 LR fork**, 1,110-minute O4 | **0.017200** exact; selected snapshot, not proof that every later fork is worse. |
| 69 claims: reproducible neural baseline | **B**, D8M update 42,752 | About **0.084** two-seat D1 discovered exploitability; no exact evaluation. |
| 69 claims: completed P1 reference | **M10+B**, final update 6,000 | P1 wins **48.8246% [48.6899, 48.9593]** against its own D1. M08–M10 are close; M10 is the selected reference, not a proven unique winner. |
| 69 claims: completed P2 reference | **R06+B**, final update 2,000 | P2 wins **47.8048% [47.4680, 48.1417]** against optimized first two P1 decisions + own frozen D1. Selected using the matched Q/R audit. |
| 69 claims: modestly improved P1 candidate | **Mu11 + S1**, final update 4,000 | **48.9804% [48.8603, 49.1005]** against optimized first P2 decision + own D1. Matched M10: **48.8243%**; paired gain **+0.1561 points [+0.0275, +0.2846]**. Saved attackers have different construction approximations; this is not exact exploitability. |

For 69 claims, percentages are **target-player wins**, so higher is better. The P1 and P2 optimized-early tests have different cutoffs; do not rank seats by these percentages or combine them into an exact exploitability. [69-claim details and files](#69-claim-policies-by-seat) below also explain S and rho.

## How to read it

**Spec names**, for example `r4_s4_h2_hp2pt_ss`:
- **r** ranks, **s** suits, **h** hand size;
- **claim kinds:** `h` rank-high, `p` pair, `2p` two pair, `t` trips, `fh` full house, `q` quads;
- `ss` means suit symmetry, so hands are rank multisets.

"Claims" counts distinct claims, excluding CALL and optional EXACT. "Hand types" counts distinct rank multisets a player can hold. [EXACT](exact_action.md) is an additional terminal action, not another claim.

**Exact exploitability** = p_first + p_second − 1: the exact best responder's win rate moving first, plus its win rate moving second, minus 1. It is 0 at equilibrium, and equals OpenSpiel's NashConv/2 for ±1 payoffs. The small-spec table uses exact saved-policy evaluations; 30 and 69 claims have separately labelled metrics. A saved policy may be a selected intermediate snapshot, rather than a run's final policy.

The historical small-spec tabular rows use their final logged evaluations. Subsequent 18-claim rows identify the selected snapshot. Restricted-responder scores and their Monte Carlo CIs do not measure the unobserved gap to an exact best response.

**Paths** are relative to the repo root, under `artifacts/` (not tracked by git). Standalone serialized policies load with `liars_poker.serialization.load_policy`. Tabular policies are `DenseTabularPolicy`; neural ones are `NeuralPolicy`. The 69-claim composites require their early tables **and** the matching suffix through the experiment's policy wrapper. Loading only their neural network gives a different policy. VM paths below are explicitly labelled; an artifact path is not a guarantee of a local copy.

## Historical small-spec table

| Spec | Claims | Hand types | Best tabular: method | Exploitability | Tabular path | Best neural: method | Exploitability | Neural path | Other runs on this spec |
| --- | ---: | ---: | --- | ---: | --- | --- | ---: | --- | --- |
| `r2_s2_h1_h_ss` | 2 | 2 | FSP, 1,000 it. | **0.000500** | `artifacts/benchmark_runs/fsp_runs/r2_s2_h1_h_ss___20260102-020732/policy` | – | – | – | – |
| `r3_s2_h1_h_ss` | 3 | 3 | FSP, 3,000 it. | **0.000171** | `artifacts/benchmark_runs/fsp_runs/r3_s2_h1_h_ss___20260102-022027/policy` | – | – | – | – |
| `r2_s2_h1_hp_ss` | 4 | 2 | FSP, 1,000 it. | **0.001917** | `artifacts/benchmark_runs/fsp_runs/r2_s2_h1_hp_ss___20260102-020803/policy` | – | – | – | – |
| `r2_s3_h2_hp_ss` | 4 | 3 | FSP, 1,000 it. | **0.000525** | `artifacts/benchmark_runs/fsp_runs/r2_s3_h2_hp_ss___20260102-020836/policy` | – | – | – | – |
| `r2_s4_h2_hp_ss` | 4 | 3 | FSP, 1,000 it. | **0.000514** | `artifacts/benchmark_runs/fsp_runs/r2_s4_h2_hp_ss___20260102-020859/policy` | – | – | – | – |
| `r4_s2_h1_h_ss` | 4 | 4 | FSP, 10,000 it. | **0.000062** | `artifacts/benchmark_runs/fsp_runs/r4_s2_h1_h_ss___20260102-025642/policy` | – | – | – | – |
| `r5_s2_h1_h_ss` | 5 | 5 | FSP, 1,000 it. | **0.000644** | `artifacts/benchmark_runs/fsp_runs/r5_s2_h1_h_ss___20260102-045537/policy` | – | – | – | – |
| `r2_s4_h2_hpt_ss` | 6 | 3 | FSP, 10,000 it. | **0.001151** | `artifacts/benchmark_runs/fsp_runs/r2_s4_h2_hpt_ss___20260102-021210/policy` | – | – | – | – |
| `r3_s2_h1_hp_ss` | 6 | 3 | FSP, 3,000 it. | **0.001400** | `artifacts/benchmark_runs/fsp_runs/r3_s2_h1_hp_ss___20260102-022108/policy` | – | – | – | – |
| `r3_s3_h2_hp_ss` | 6 | 6 | FSP, 5,000 it. | **0.001438** | `artifacts/benchmark_runs/fsp_runs/r3_s3_h2_hp_ss___20260102-022316/policy` | – | – | – | – |
| `r3_s4_h2_hp_ss` | 6 | 6 | FSP, 5,000 it. | **0.000735** | `artifacts/benchmark_runs/fsp_runs/r3_s4_h2_hp_ss___20260102-022533/policy` | – | – | – | – |
| `r6_s2_h1_h_ss` | 6 | 6 | FSP, 1,000 it. | **0.000695** | `artifacts/benchmark_runs/fsp_runs/r6_s2_h1_h_ss___20260102-050752/policy` | – | – | – | – |
| `r7_s2_h1_h_ss` | 7 | 7 | FSP, 1,000 it. | **0.000735** | `artifacts/benchmark_runs/fsp_runs/r7_s2_h1_h_ss___20260102-052129/policy` | – | – | – | – |
| `r4_s2_h1_hp_ss` | 8 | 4 | FSP, 10,000 it. | **0.000524** | `artifacts/benchmark_runs/fsp_runs/r4_s2_h1_hp_ss___20260102-030014/policy` | – | – | – | – |
| `r4_s3_h2_hp_ss` | 8 | 10 | FSP, 4,000 it. | **0.001331** | `artifacts/benchmark_runs/fsp_runs/r4_s3_h2_hp_ss___20260102-031855/policy` | – | – | – | – |
| `r4_s4_h2_hp_ss` | 8 | 10 | FSP, 5,000 it. | **0.001669** | `artifacts/benchmark_runs/fsp_runs/r4_s4_h2_hp_ss___20260102-032717/policy` | – | – | – | – |
| `r3_s4_h2_hpt_ss` | 9 | 6 | FSP, 10,000 it. | **0.009403** | `artifacts/benchmark_runs/fsp_runs/r3_s4_h2_hpt_ss___20260102-023338/policy` | – | – | – | – |
| `r3_s4_h3_hpt_ss` | 9 | 10 | FSP, 31,000 it. | **0.002411** | `artifacts/benchmark_runs/fsp_runs/r3_s4_h3_hpt_ss___20260104-001011/policy` | – | – | – | – |
| `r3_s4_h4_hpt_ss` | 9 | 15 | FSP, 22,500 it. | **0.000109** | `artifacts/benchmark_runs/fsp_runs/r3_s4_h4_hpt_ss___20260104-001258/policy` | – | – | – | – |
| `r5_s2_h1_hp_ss` | 10 | 5 | FSP, 5,000 it. | **0.001396** | `artifacts/benchmark_runs/fsp_runs/r5_s2_h1_hp_ss___20260102-082213/policy` | – | – | – | – |
| `r5_s3_h2_hp_ss` | 10 | 15 | FSP, 6,000 it. | **0.001991** | `artifacts/benchmark_runs/fsp_runs/r5_s3_h2_hp_ss___20260102-132944/policy` | – | – | – | – |
| `r5_s4_h2_hp_ss` | 10 | 15 | FSP, 5,000 it. | **0.003046** | `artifacts/benchmark_runs/fsp_runs/r5_s4_h2_hp_ss___20260102-090632/policy` | – | – | – | – |
| `r2_s4_h3_hp2ptfhq_ss` | 11 | 4 | CFR+, 800 it. | **0.000754** | `artifacts/benchmark_runs/cfr_plus_runs/r2_s4_h3_hp2ptfhq_ss___20260115-155605/policy` | – | – | – | – |
| `r3_s4_h4_hp2pt_ss` | 12 | 15 | FSP, 800 it. | **0.000895** | `artifacts/benchmark_runs/fsp_runs/r3_s4_h4_hp2pt_ss___20260106-110753/policy` | – | – | – | – |
| `r4_s4_h2_hpt_ss` | 12 | 10 | FSP, 10,000 it. | **0.005003** | `artifacts/benchmark_runs/fsp_runs/r4_s4_h2_hpt_ss___20260102-052328/policy` | Deep CFR (June, seed 17) | **0.067213** | `artifacts/deep_cfr_long_runs/r4_s4_h2_hpt_ss___20260614-031920/seed_17/policy` | – |
| `r4_s4_h3_hpt_ss` | 12 | 20 | FSP, 100,000 it. | **0.001882** | `artifacts/benchmark_runs/fsp_runs/r4_s4_h3_hpt_ss___20260104-001444/policy` | – | – | – | FSP 0.04484 |
| `r4_s4_h4_hpt_ss` | 12 | 35 | FSP, 100,000 it. | **0.001980** | `artifacts/benchmark_runs/fsp_runs/r4_s4_h4_hpt_ss___20260104-001603/policy` | – | – | – | – |
| `r6_s2_h1_hp_ss` | 12 | 6 | FSP, 1,500 it. | **0.005678** | `artifacts/benchmark_runs/fsp_runs/r6_s2_h1_hp_ss___20260102-093019/policy` | – | – | – | – |
| `r6_s3_h2_hp_ss` | 12 | 21 | FSP, 5,000 it. | **0.003851** | `artifacts/benchmark_runs/fsp_runs/r6_s3_h2_hp_ss___20260102-095536/policy` | – | – | – | – |
| `r6_s4_h2_hp_ss` | 12 | 21 | FSP, 5,000 it. | **0.005109** | `artifacts/benchmark_runs/fsp_runs/r6_s4_h2_hp_ss___20260102-165547/policy` | – | – | – | – |
| `r7_s2_h1_hp_ss` | 14 | 7 | FSP, 2,000 it. | **0.006339** | `artifacts/benchmark_runs/fsp_runs/r7_s2_h1_hp_ss___20260102-163847/policy` | – | – | – | – |
| `r7_s3_h2_hp_ss` | 14 | 28 | FSP, 3,000 it. | **0.005803** | `artifacts/benchmark_runs/fsp_runs/r7_s3_h2_hp_ss___20260102-165920/policy` | – | – | – | – |
| `r7_s4_h2_hp_ss` | 14 | 28 | FSP, 3,000 it. | **0.007071** | `artifacts/benchmark_runs/fsp_runs/r7_s4_h2_hp_ss___20260102-162828/policy` | – | – | – | – |
| `r5_s4_h2_hpt_ss` | 15 | 15 | FSP, 10,000 it. | **0.004248** | `artifacts/benchmark_runs/fsp_runs/r5_s4_h2_hpt_ss___20260103-112955/policy` | – | – | – | – |
| `r5_s4_h3_hpt_ss` | 15 | 35 | FSP, 47,750 it. | **0.004976** | `artifacts/benchmark_runs/fsp_runs/r5_s4_h3_hpt_ss___20260104-002215/policy` | – | – | – | – |
| `r5_s4_h4_hpt_ss` | 15 | 70 | FSP, 36,350 it. | **0.004051** | `artifacts/benchmark_runs/fsp_runs/r5_s4_h4_hpt_ss___20260104-002357/policy` | – | – | – | – |
| `r4_s4_h2_hp2pt_ss` | 18 | 10 | Sampled tabular CFR+, K ramped by time, exact average (ramp-exact arm, 16,608 it.) | **0.000449** | `artifacts/cfr_plus_18_root_o4_followup/r4_s4_h2_hp2pt_ss___20261003-030754/ramp_exact/1200m/exact_policy` | Fully neural CFR+, O_inverse_P_adaptive, 17,500 it. | **0.000708** | `artifacts/vm_20261012_final_backup/cfr_plus_18_adaptive_stage1/O_inverse_P_adaptive/policy_snapshots/17500/average_policy` | Best overall is hybrid ramp8m, **0.000291**; see below. Full-tree CFR+ 0.001971; FSP 0.01776. |
| `r4_s4_h3_hp2pt_ss` | 18 | 20 | CFR+, 6,600 it. | **0.000984** | `artifacts/benchmark_runs/cfr_plus_runs/r4_s4_h3_hp2pt_ss___20260108-213001/policy` | – | – | – | FSP 0.05155 |
| `r4_s4_h4_hp2pt_ss` | 18 | 35 | CFR+, 9,050 it. | **0.000911** | `artifacts/benchmark_runs/cfr_plus_runs/r4_s4_h4_hp2pt_ss___20260108-192548/policy` | – | – | – | CFR 0.003059; FSP 0.1027 |
| `r6_s4_h2_hpt_ss` | 18 | 21 | FSP, 7,003 it. | **0.006584** | `artifacts/benchmark_runs/fsp_runs/r6_s4_h2_hpt_ss___20260103-234539/policy` | – | – | – | FSP 0.01631 |
| `r6_s4_h3_hpt_ss` | 18 | 56 | CFR+, 5,750 it. | **0.000805** | `artifacts/benchmark_runs/cfr_plus_runs/r6_s4_h3_hpt_ss___20260113-004305/policy` | – | – | – | FSP 0.01325 |
| `r9_s4_h2_hp_ss` | 18 | 45 | FSP, 2,500 it. | **0.009009** | `artifacts/benchmark_runs/fsp_runs/r9_s4_h2_hp_ss___20260105-222334/policy` | – | – | – | – |
| `r3_s4_h4_hp2ptfhq_ss` | 21 | 15 | CFR+, 1,260 it. | **0.008975** | `artifacts/benchmark_runs/cfr_plus_runs/r3_s4_h4_hp2ptfhq_ss___20260115-162925/policy` | – | – | – | – |

**18-claim spec (`r4_s4_h2_hp2pt_ss`), more detail.** This is where all the method work happened, so it has more candidates:

| Policy | Type | Exploitability | Path |
| --- | --- | ---: | --- |
| **ramp8m**: tabular regrets with an O4 **neural average** (Part B O4 follow-up, 885 min) | Hybrid | **0.000291**, best overall | `artifacts/cfr_plus_18_root_o4_followup/r4_s4_h2_hp2pt_ss___20261003-030754/ramp8m/0885m/average_policy` |
| Ramp-exact: sampled tabular CFR+ with an exact average | Tabular | **0.000449**, best table | `artifacts/cfr_plus_18_root_o4_followup/r4_s4_h2_hp2pt_ss___20261003-030754/ramp_exact/1200m/exact_policy` |
| Root-schedule ramp, exact average (Part B, 1,140 min) | Tabular | 0.000707 | `artifacts/cfr_plus_18_root_schedules/r4_s4_h2_hp2pt_ss___20261002-000859/ramp_up/1140m/average_policy` |
| Full-tree CFR+, 10,350 it. (January) | Tabular | 0.001971 | `artifacts/benchmark_runs/cfr_plus_runs/r4_s4_h2_hp2pt_ss___20260108-213016/policy` |
| **O_inverse_P_adaptive**: call averaging + rebalanced roots + adaptive regret LR, 17,500 it. | Neural | **0.000708**, best fully neural recorded | `artifacts/vm_20261012_final_backup/cfr_plus_18_adaptive_stage1/O_inverse_P_adaptive/policy_snapshots/17500/average_policy` |
| O_inverse_P: fully neural, call averaging + 1/t regret learning-rate decay + rebalanced roots, 16,500 it. | Neural | 0.000826 | `artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/16500/average_policy` |
| O_inverse: fully neural, call averaging + 1/t regret learning-rate decay, 17,000 it. | Neural | 0.000881 | `artifacts/cfr_plus_18_regret_schedules/r4_s4_h2_hp2pt_ss___20261005-173319/O_inverse/17000/average_policy` |
| P: fully neural, rebalanced roots, 15,000 it. (best of the run: 0.00156 at 18,000) | Neural | 0.001820 | `artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss___20261005-051513/P/15000/average_policy` |
| Neural CFR+ June reference (optimised) | Neural | 0.0241 | `artifacts/deep_cfr_plus_reference_runs/r4_s4_h2_hp2pt_ss___optimized_24r6s___20260621-201555/policy` |
| Deep CFR June reference | Neural | 0.0837 | `artifacts/deep_cfr_reference_runs/r4_s4_h2_hp2pt_ss___20260620-115102/policy` |

The [adaptive-controller result](../experiments/18_claim/2026-10-12_10-00-00_18_claim_adaptive_regret_lr_controller.md) is 0.000707846 at update 17,500. Its final point improves on the older fixed schedule, but the unmatched historical control and modest last-five-snapshot gain do not establish a general benefit from the controller. Ramp8m remains the overall recorded minimum; see the [method comparison](claim_exact_reference_comparison.md). Ramp8m and adaptive-A policy directories were verified locally for this update. The Deep CFR June reference's saved policy scores 0.0837; its run logged a best of 0.0815 earlier in training.

## 18e: ordinary 18 claims plus EXACT

Same 4 ranks, 4 suits, 2 cards per player and 10 hand types as ordinary 18, with `allow_exact=True`. There are **20 action outputs**: 18 claims, CALL and EXACT. EXACT wins when the last claim is the highest true configured claim; this is a different game, so its score is not a direct comparison with ordinary 18.

The [ramp8m run](../experiments/18_claim/2026-10-27_00-12-00_18e_ramp8m.md) uses tabular sampled regrets, an 8M strategy reservoir per player, increasing roots and neural O4 averaging. Its best published O4 score is **0.0010802804**, at **135 measured training minutes / update 17,989**. Both seat best responses are exact; no sampling CI is needed. The user paused training at **172.2126 minutes / update 19,767** for laptop archival and eventual VM retirement. The last published O4 (165 minutes) scored 0.0011606987; the best and latest training states are distinct.

- **Best policy in the laptop backup:** `artifacts/cfr18e_archive_20261027/files/artifacts/cfr18e_ramp8m_20261027/ramp8m/policy_snapshots/0135m/average_policy/`.
- **Resumable checkpoint:** `artifacts/cfr18e_archive_20261027/files/artifacts/cfr18e_ramp8m_20261027/ramp8m/latest_checkpoint.pt`, at update 19,767. Backup README includes restoration steps; `local_verification.json` records checksums and load checks.
- **Recorded evaluation:** [all snapshot scores before pausing](../data/cfr18e_paused_evaluations_20261027.json). Instance 57888713 was destroyed with approval on 27 October; dashboard 18804 is retired. The verified laptop archive is the retained copy.
- The [15-minute probability-tail audit](../experiments/18_claim/2026-10-27_00-53-10_18e_o4_probability_tail_audit.md) tested postprocessing, but did not replace the saved policy. Its 0.005421 thresholded result is an audit result, not the latest policy recommendation.

## 30-claim spec (one exact result; other scores are lower bounds)

Spec `r5_s4_h3_hp2ptq_ss`: 5 ranks, 4 suits, hand size 3, claim kinds rank-high, pair, two pair, trips and quads, with suit symmetry; 30 claims and 35 hand types.

The 1,110-minute policy has **exact exploitability 0.017200** (`p_first = 0.512552`, `p_second = 0.504648`) from the [streaming exact-BR experiment](../experiments/30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md). Its depth-one score is **0.007691 +/- 0.002463** and its depth-two score is **0.012447 +/- 0.002847** (95% Monte Carlo half-widths); their paired difference is 0.004755 +/- 0.002921 in favor of depth two. Other policies have only **depth-2 responder** scores from the [two-VM workflow](cfr_plus_30_two_vm_workflow.md): expectimax over two responder decisions with exact opponent beliefs, scored through complete games with stratified hands and terminal belief averaging. Each depth-2 score is a discovered lower bound on exploitability. Its interval covers Monte Carlo noise only, not the gap to a full best response. The first two rows come from the same evaluation queue, on shared shard IDs.

| Policy | Type | Exact exploitability | Depth-2 score (95% half-width, shards) | Path |
| --- | --- | ---: | ---: | --- |
| **30-claim 5090 LR fork, 1,110 min** | Neural | **0.01720** | 0.01245 (±0.00285, 99) | `artifacts/cfr_plus_30_5090_archive/extracted_policies/cfr30_5090_export_20261007/cfr30_5090_lr1e4_fork_0210_20261006/snapshots/1110m/average_policy` |
| 30-claim first run, W2048, 1,440 min | Neural | Not measured | 0.01765 (±0.0030, 90) | `artifacts/cfr_plus_30_claim_first_run/r5_s4_h3_hp2ptq_ss___20261003-103800/w2048/1440m/average_policy` |
| 30-claim first run, W512, 1,440 min | Neural | Not measured | 0.0253 (±0.0052, 30) | `artifacts/vm_old_20261006/cfr_plus_30_claim_first_run/main_20261003/w512/snapshots/1440m/average_policy` |

- **How they were made.**
  - **5090 fork:** 2,048×2,048 regret network with the regret-fit LR held at `1e-4` from the original 5090 run's 210-min checkpoint, a 1,024×1,024 O4 average network, and 54,016 iterations by 1,110 min.
  - **First run:** 2,048- or 512-wide regret networks with a 512×512 O4 average network; the W2048 arm reached 15,608 iterations.
- **The fork beats the first run.** On 90 shared shards, the 1,110-min fork policy minus the first run's W2048 1,440-min policy is −0.0047, with a 95% interval of [−0.0080, −0.0014].
- **The 1,110-min pick is flattered by selection.** It is the lowest of the fork's snapshots, chosen after seeing them all. On shared shards, every fork snapshot from 840 to 1,350 min is within about 0.002 of it, inside the paired noise. Its true depth-2 score is probably nearer 0.013.
- The W512 entry was scored on 30 shards in the [precise checkpoint evaluation](../experiments/30_claim/2026-10-03_17-30-00_30_claim_precise_checkpoint_br.md), with the same responder. See the [5090 run report](../experiments/30_claim/2026-10-06_16-30-00_30_claim_rtx5090_current_run.md) for the full trajectory. A second fork (regret-fit LR `5e-5` from 960 min) was evaluated separately; its 1,050-minute depth-2 score was 0.01364 ± 0.00307.

## 69-claim policies by seat

Spec `r6_s4_h4_hp2ptfhq_ss`: 6 ranks, 4 suits, 4 cards per player, 126 hand types; rank-high, pair, two pair, trips, full house and quads. **No exact exploitability is available.** M10+B and R06+B remain reproducible references. Mu11+S has a modest positive matched P1 result and is preserved as a candidate; rho continues the corresponding P2 experiment with S later play.

### References, candidates and scores

| Policy | What is played | Evidence / use |
| --- | --- | --- |
| **B** | D8M O4 neural policy throughout | Baseline for both seats, approximately 0.084 two-seat D1 discovered exploitability. [Recipe and archive](69_claim_neural_cfr_plus_recipe_and_lessons.md). |
| **M10+B** | Learned P1 opening and first response, then B | Original final test: **48.8246% [48.6899, 48.9593] P1 wins** vs own fresh D1, 524,288 games. [M02–M10 trajectory](../experiments/69_claim/2026-10-23_06-16-00_69_claim_nested_m09_continuation.md#outcome-review-recorded-26-october-2026). |
| **R06+B** | Learned P2 first two decisions, then B | **47.8048% [47.4680, 48.1417] P2 wins** vs optimized first two P1 decisions + own frozen D1, 65,536 games. [R results](../experiments/69_claim/2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md#outcome-review-recorded-26-october-2026) and [matched Q/R selection](../experiments/69_claim/2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md). |
| **S**, hybrid update 13,500 | Trainable early tables and neural suffix, now frozen | Own D1: **48.358% P1 / 49.344% P2 wins**. Stronger optimized-early + own-D1 tests give **46.861% P1 / 45.094% P2**. S2's D1 gain does not survive the stronger test; use S as the documented continuation experiment, not as an established replacement for R06. [Final report](../experiments/69_claim/2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md). |
| **Mu11 (μ11)** | Learned P1 first two decisions, then frozen S1 | Own D1 **49.2488% [49.1290, 49.3687]**; optimized-first + own D1 **48.9804% [48.8603, 49.1005]**, 524,288 games. Small positive paired advantage over M10; mu now paused. [Matched final review](../experiments/69_claim/2026-10-27_04-38-24_69_claim_mu11_m10_matched_final_review.md). |
| **Rho (ρ)** | Learn P2's first two decisions, then frozen S2 | Initial continuation columns are being built; no rho01 result in this review. Its S2 baseline is **45.094% [44.790, 45.397]** against optimized early + own D1. Remains at **2k** updates per solve. [Report](../experiments/69_claim/2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md). |

The [M10 stronger-attack audit](../experiments/69_claim/2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md) found P1 wins of 48.691% (D1), 48.498% (one optimized P2 decision) and 48.671% (two). The paired intervals did not demonstrate a stronger attack from the second optimized decision. These fresh 65,536-game results use a different evaluation stream from the original M10 final row above.

Mu's historical index-time scores are archived [here](../data/experiment_monitor_review_20261027/mu_18802_index_update.json). The subsequent [matched panel](../data/cfr69_mu11_m10_matched_20261027.json) supports a small mu11 advantage against the measured attackers. Replay CIs do not include attacker construction error, and the different P1/P2 cutoffs still prevent comparing their distance to equilibrium.

### Playable files and loading

| Policy | Required files, relative to repository root | Availability checked / source |
| --- | --- | --- |
| B | `artifacts/cfr69_plateau_D8M_42752i/average_policy/` | Verified local. Its `blobs.npz` matches the nested-run copy at `artifacts/cfr69_opening_rollout_bench_20261020/base_policy/`. |
| M10+B | `artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000/` (`opening.npy`, `response.npy`) **plus B** | Tables and B verified local. |
| R06+B | `artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000/` (`p2_first.npy`, `p2_second_packed.npy`) **plus B** | Documented original 5090 run location; no copy at this exact local path. |
| S | `artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/`: `average_policy/`, `p1_tables.pt.zst`, `p2_tables.pt.zst` | Documented original 5090 snapshot; not at this exact local path. Both early-table files are part of complete S. |
| Mu | `artifacts/cfr69_mu_meta_20261026/solve_muNN/snapshot_02000/` through mu07, `snapshot_04000/` from mu08 **plus S1's neural suffix** | Laptop: `artifacts/cfr69_mu_archive_20261027/mu_snapshots_logs_resume.tar.zst`, kept compressed; paths shown are archive members. Selected scored candidate: `solve_mu11/snapshot_04000/`; mu12 is also retained. Keep `frozen_s.json`. VM 57859537 was destroyed; unarchived continuation columns require rebuilding. |
| Rho | `artifacts/cfr69_rho_meta_20261026/solve_rNN/snapshot_02000/` **plus S2's neural suffix** | Expected output on original 5090; not yet a scored candidate. Keep `frozen_s.json`. |

Use the composite loaders exercised by [the suffix-policy wrapper](../../scripts/cfr69_neural_suffix_policy.py), [R evaluation](../../scripts/evaluate_cfr69_r.py) and [mu evaluation](../../scripts/evaluate_cfr69_mu.py). The tables replace the named player's first **two decisions**, not the first two public claims. The suffix network applies from that player's third decision onward. See [remote experiment records](../../REMOTE_EXPERIMENTS.md) for current machine locations; VM addresses and tunnel availability can change.

### Superseded recommendations

- **P22+B** remains a useful historical opening-only control (45.9225% P1 wins vs corrected own D1). It predates the joint two-decision M solves.
- Early guarded/unguarded response-table scores were inflated by an evaluator that bypassed saved response tables. Use the [corrected rescore](../experiments/69_claim/2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md), not their withdrawn 49–54% figures, to judge those policies.
- **Q** optimizes only P2's first decision; **R** optimizes its first two. The matched audit supports R06 over Q08. Plain P1 D1 at the opening was too weak to judge P2 reliably; optimized early play + own frozen D1 is the principal P2 diagnostic.
- Fixed B/J win rates answer a different question from resistance to a tailored attacker. M/R's progress against attackers did not imply improvement against every fixed policy.

## How each was made (historical small-game recipes)

### Tabular

- **FSP: fictitious self-play, dense** ([`dense_fsp.py`](../../liars_poker/training/dense_fsp.py)).
  - Each iteration computes an **exact best response** to the current average policy and mixes it in with weight η_t = 1/(t + 2) by default (`basic_eta_control`).
  - It is simple and exact, but converges slowly. It was the January workhorse for small specs, and is clearly beaten by CFR and CFR+ on larger ones (for example 0.103 against 0.000911 on `r4_s4_h4_hp2pt_ss`).
- **CFR: vanilla CFR over the full tree** ([`cfr_exact_dense.py`](../../liars_poker/algo/cfr_exact_dense.py)): exact counterfactual regrets every iteration for every information set, regret matching, both players updated from the same strategy, and an exact average. It was used once, on `r4_s4_h4_hp2pt_ss`.
- **CFR+: full-tree CFR+** ([`cfr_plus_dense.py`](../../liars_poker/algo/cfr_plus_dense.py)): exact reach-weighted regrets floored at zero (regret matching+), **alternating** player updates, and a **linear** average. This was the best exact method in January.
- **Sampled tabular CFR+ (18 claims only, September–October).**
  - **Sampling:** K sampled deals per player per iteration. The traverser expands all its own actions; opponent actions are sampled.
  - **Regrets:** cumulative **conditional** regrets in a table, aggregated per set then clipped.
  - **Roots and averaging:** K ramped over training and never decreased, with an **exact** linear average.
  - **Why it beats full-tree CFR+:** per iteration, its conditional update moves rarely reached sets faster. Ramping K adds samples where they count.
  - See [Part B](../experiments/18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md) and the [exact reference comparison](claim_exact_reference_comparison.md).

### Neural

- **Deep CFR (June)** ([`deep_cfr.py`](../../liars_poker/algo/deep_cfr.py)): advantage networks trained on sampled regrets (external sampling), and a strategy network trained on a reservoir of played strategies. It plateaued at about 0.07–0.08, limited by the advantage networks.
- **Neural CFR+, 5 October recipe** ([`deep_cfr_plus.py`](../../liars_poker/algo/deep_cfr_plus.py) with [`neural_cfr_plus_gpu.py`](../../liars_poker/algo/neural_cfr_plus_gpu.py)). Each component, and why it is there:
  1. **Regret network:** 512×512 MLP, **bootstrapped** targets: the new target is relu(old output) + this iteration's mean advantage, clipped. 24 Adam steps per iteration, batch 1,024, plain masked MSE.
  2. **Regret learning rate:** `1e-3` to iteration 1,000, then 1e-3 × 1,000/t, floored at `1e-4`. A fixed `1e-3` swamps late updates with fitting noise ([probe](../experiments/18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md), [schedules](../experiments/18_claim/2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md)).
  3. **Sampling:** batched GPU traversal with full traverser expansion and sampled opponent actions. K is **ramped by iteration** from 512 to 16,384 over 20,000 iterations.
  4. **Exact call averaging:** each call is scored by its exact expectation over the opponent's possible hands given its actions, not 0/1 from one sampled hand.
  5. **Averaging:**
     - an online average network (256×256, six steps per iteration) trained on an **8M-record reservoir per player**, with linear weights;
     - plus an **O4 refit** at each snapshot: warm-started from the online network, 5,000 steps, batch 16,384, cosine `1e-3` → `1e-5`.

     The saved neural policy is the O4 refit. Section 1 of the [recipe explainer](neural_recipe_lessons_and_30_claim_plan.md#1-where-we-started-the-recipe-before-5-october-arm-c) explains step by step how strategy records, the reservoir, the online network and O4 fit together.
  6. **Later combinations:** O_inverse_P added rebalanced roots (player 1 at 0.6K, player 2 at 3K); adaptive-A then adjusted the regret learning rate per seat. Claim-probability features were a separate small-effect ablation, not part of the selected adaptive policy.

  See the [recipe explainer](neural_recipe_lessons_and_30_claim_plan.md) for the evidence behind each component.

## Gaps and caveats

- **Evaluation coverage differs by game.** Ordinary 18, 18e and smaller archived games can be evaluated exactly; one selected 30-claim policy also has an exact result. The 69-claim ranking remains attacker-dependent.
- **Several January CFR+ runs on vast.ai** (listed as "Done" in `bluff_poker.xlsx`) are not in `artifacts/benchmark_runs`; their policies don't appear to be saved locally. For example `r6_s4_h2_hpt`, `r5_s4_h3_hpt`, `r5_s4_h4_hpt` and `r9_s4_h2_hp` have only FSP locally.
- **Exploitabilities on small specs are not comparable across specs.** Small specs reach 10⁻⁴ easily, so a larger number on a bigger spec doesn't mean a worse method.
- **Availability is separate from a historical score.** Selected local paths were checked above, but the full January archive was not re-audited, and no new policy evaluations or training jobs were launched for this index update.
