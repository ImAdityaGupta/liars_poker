# Best policies by spec

**Status: index (updated 9 October 2026).** For every spec with exact exploitability, this lists the best **tabular** policy and the best **neural** policy, with paths and the method that made them. The 30-claim spec has its own [section](#30-claim-spec-one-exact-result-other-scores-are-lower-bounds): one policy has now been evaluated exactly, while the other scores remain depth-2 lower bounds. The 69-claim policies have no exact evaluation.

## How to read it

**Spec names**, for example `r4_s4_h2_hp2pt_ss`:
- **r** ranks, **s** suits, **h** hand size;
- **claim kinds:** `h` rank-high, `p` pair, `2p` two pair, `t` trips, `fh` full house, `q` quads;
- `ss` means suit symmetry, so hands are rank multisets.

"Claims" is the number of distinct claims (the action count, apart from call). "Hand types" is the number of distinct rank multisets a player can hold.

**Exploitability** = p_first + p_second − 1: the exact best responder's win rate moving first, plus its win rate moving second, minus 1. It is 0 at equilibrium, and equals OpenSpiel's NashConv/2 for ±1 payoffs. All values are **exact**, from the dense best-response solver (`best_response_dense`), for the **saved** policy. That is the final policy of each run, not the best point of its curve.
- The main table's tabular values are each run's final logged evaluation, recorded when the policy was saved.
- The 18-claim entries and the Deep CFR policies were re-evaluated from the saved files on 5 October, and matched.

**Paths** are relative to the repo root, under `artifacts/` (not tracked by git). Every policy loads with `liars_poker.serialization.load_policy`. Tabular policies are `DenseTabularPolicy`; neural ones are `NeuralPolicy` and are compiled to a dense table for exact evaluation (`compile_neural_to_dense`).

## The table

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
| `r4_s4_h2_hp2pt_ss` | 18 | 10 | Sampled tabular CFR+, K ramped by time, exact average (ramp-exact arm, 16,608 it.) | **0.000449** | `artifacts/cfr_plus_18_root_o4_followup/r4_s4_h2_hp2pt_ss___20261003-030754/ramp_exact/1200m/exact_policy` | Neural CFR+ (6 October recipe, O_inverse_P) | **0.000826** | `artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/16500/average_policy` | Full-tree CFR+ 0.001971 (`artifacts/benchmark_runs/cfr_plus_runs/r4_s4_h2_hp2pt_ss___20260108-213016/policy`); FSP 0.01776 |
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
| **O_inverse_P**: fully neural, call averaging + 1/t regret learning-rate decay + rebalanced roots, 16,500 it. | Neural | **0.000826**, best neural | `artifacts/cfr_plus_18_combined_recipe/main_20261006/O_inverse_P/16500/average_policy` |
| O_inverse: fully neural, call averaging + 1/t regret learning-rate decay, 17,000 it. | Neural | 0.000881 | `artifacts/cfr_plus_18_regret_schedules/r4_s4_h2_hp2pt_ss___20261005-173319/O_inverse/17000/average_policy` |
| P: fully neural, rebalanced roots, 15,000 it. (best of the run: 0.00156 at 18,000) | Neural | 0.001820 | `artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss___20261005-051513/P/15000/average_policy` |
| Neural CFR+ June reference (optimised) | Neural | 0.0241 | `artifacts/deep_cfr_plus_reference_runs/r4_s4_h2_hp2pt_ss___optimized_24r6s___20260621-201555/policy` |
| Deep CFR June reference | Neural | 0.0837 | `artifacts/deep_cfr_reference_runs/r4_s4_h2_hp2pt_ss___20260620-115102/policy` |

Every policy in this table was re-evaluated exactly on 5 October. The Deep CFR June reference's saved policy scores 0.0837; its run logged a best of 0.0815 earlier in training. The VM holds more snapshots of the running arms; this list will need updating when they finish.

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

## How each was made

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
  6. **Not yet combined with the above:**
     - rebalanced player roots (arm P: player 1 at 0.6K, player 2 at 3K), which helps player 2;
     - claim-probability input features, with a small effect.

  See the [recipe explainer](neural_recipe_lessons_and_30_claim_plan.md) for the evidence behind each component.

## Gaps and caveats

- **Neural policies exist for only three specs.** Since June, neural work has covered 18, 30 and 69 claims. Exact evaluation is available for 18 claims and one selected 30-claim policy, but not for the remaining 30-claim policies or 69 claims.
- **Several January CFR+ runs on vast.ai** (listed as "Done" in `bluff_poker.xlsx`) are not in `artifacts/benchmark_runs`; their policies don't appear to be saved locally. For example `r6_s4_h2_hpt`, `r5_s4_h3_hpt`, `r5_s4_h4_hpt` and `r9_s4_h2_hp` have only FSP locally.
- **Exploitabilities on small specs are not comparable across specs.** Small specs reach 10⁻⁴ easily, so a larger number on a bigger spec doesn't mean a worse method.
- **The 18-claim neural entries** come from finished runs; the combined arm (O_inverse_P) was paused at 17,697 iterations.
