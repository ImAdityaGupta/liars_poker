# V: fixed-menu Brown continuation adjustment

Started 26 October 2026, local Europe/London time. Status: all three solves and evaluations completed on the existing RTX 5090; opening-behavior figures and final scores are below. This is a bounded comparison, not yet a responder-generating V meta series.

## Question and hypothesis

The M solver optimizes P1's opening and first response while P1 follows B thereafter. Its generated opponent continuations can exploit B. Some early behavior may therefore avoid sequences that B handles badly, even if stronger later play could make those sequences useful.

Test whether subtracting part of each generated responder's reference-range advantage from P2's surrogate leaf values yields useful real policies. This is a heuristic correction to an approximate continuation, not a safety guarantee. See the [worked explainer](../../explainers/69_claim_brown_continuation_adjustment.md).

The user correctly identified the limitation: a new V policy can elicit a new responder that is absent from the historical menu. This screen isolates the immediate adjustment cheaply; a longer V series would need its own new responders and continuation columns.

## Existing training paused

The hybrid recipe screen at `artifacts/cfr69_hybrid_screen_20261026` was asked to pause at the next arm boundary. Its current `roots10` arm is allowed to finish its final publication/evaluation, preserving completed work. The V queue waits for that pause before using the GPU. The original hybrid checkpoint at iteration 3,154 remains preserved, and completed screen arms remain available.

Local scheduled hybrid reviews were stopped with `artifacts/cfr69_hybrid_screen_reviews/STOP_REVIEW`; the watcher acknowledged `stopped_by_request`. Neither this screen nor its completion automatically resumes hybrid training.

The current hybrid **already uses full/8/8** own-action expansion. Its active constructor sets `action_schedule=[69,8,8]`, with full traverser first decision, one priority claim plus random remaining claims later, exact CALL, and ordinary sampled opponent actions. The fixed M10 prefix remains fixed in that hybrid; this is not yet a fully unrestricted two-seat hybrid.

## Inputs and matched arms

VM root: `/root/liars_poker/artifacts/cfr69_v_screen_20261026`.

| Role | Artifact / setting |
| --- | --- |
| P1 suffix and calibration reference | B, `artifacts/cfr69_opening_rollout_bench_20261020/base_policy` |
| Base continuation columns | `artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/values.npy` |
| Generated continuation columns | `leaf_table_r1_full_16` through `leaf_table_r9_full_16` under the same M root |
| Menu | B, J, R1–R9, exact immediate CALL: 12 options |
| V arms | lambda = 0, 0.5, 1 |
| Initial regrets and averages | Zero in each fresh solve; B action probabilities are the zero-regret fallback |
| CFR+ budget, each arm | 2,000 updates; two microbatches of 32,768 deals per player per update |
| Total chance samples, each arm | 131,072,000 per player |
| Update rule | Aggregate microbatch regret increments, then CFR+ clipping; existing alternating player updates |
| Training seed | 2026102611, identical across arms |
| Saved policies | Updates 1,000 and 2,000; evaluate final 2,000-update policy |

The lambda-zero solve is the matched causal control. M10 used more solve work, so its score is a historical playing-strength reference rather than a matched-budget ablation.

Historical comparison policies, all with B suffix:

- Pure B: exact exported B probabilities for the early tables, without optimization.
- M02: `solve_m02/snapshot_01000`.
- M03: `solve_m03/snapshot_02000`.
- Latest M, M10: `solve_m10/snapshot_06000`.

All V arms start afresh from the same B fallback. M02/M03/M10 are evaluation controls, not warm starts.

## Adjustment and efficient implementation

At public `(c,r,a)` and P2 hand y, form the normalized reference distribution

```text
q_B(x | c,r,a,y) proportional to chance(x,y) B1(c|x) B1(a|c,r,x).
delta_j = max(0, sum_x q_B(x) [V_B(x) - V_j(x)]).
adjusted_V_j(x) = V_j(x) + lambda * delta_j.
```

Values are P1 utilities in [-1,1] before adjustment. The same scalar shift applies across hidden P1 hands at a P2 infoset. Offsets remain fixed during CFR+. No clipping of adjusted surrogate values is applied.

- Only R1–R9 are adjusted. B, J, and exact CALL are unchanged.
- Counterfactual hand weights include the actual chance law and compatibility, not uniform hand types.
- Reference mass at or below `1e-30` gets no adjustment.
- Raw leaf files remain unchanged. The correction is applied by the shared leaf lookup used by both player updates.
- Compute offsets once in GPU batches of 128 public histories, using float64 weight/reduction arithmetic, then store float32 offsets. Reuse them across adjusted arms.
- Offset array shape: `(52,394, 126, 11)`, including zero B/J columns; about 277 MiB. No additional full hand-pair continuation columns are generated.
- Cache identity includes source paths, sizes and modification times, and adjustment-code hash. A mismatched cache is rejected.

Exact CALL is constructed outside the continuation lookup and remains exact. Known terminal outcomes are not calibrated away.

## Evaluation

Each policy plays 65,536 sampled deals against each of:

1. Its **own freshly constructed D1 responder**, with the evaluated early policy exposed to the responder's probability/reach queries.
2. Fixed B.
3. Fixed J.

All evaluation uses real, unadjusted game payoffs and the existing batched GPU path. Seed `2026102612`, batch 4,096, matched deals and random draws across policies. CALL mass is integrated by the evaluator; its per-deal contributions are fractional win values.

Report P1 win percentages, 95% sampling CIs, and paired differences versus lambda zero and historical controls. These intervals do not include training-seed uncertainty, continuation-table estimation error, or the gap between D1 and a true best response. A different own-D1 opponent is used for each candidate by design.

Also save each policy's opening claim distribution, weighted by the exact marginal hand law. Behavioral movement alone is not evidence of lower exploitability.

## Correctness gates and smoke test

Before full solves:

- Check complete hand-pair/public ordering through the existing table loader.
- Check the full calibration identity, including float32 offset storage error.
- Compare selected real infoset offsets against independent CPU float64 weighted dot products.
- Verify zero-strength lookup is exactly the raw table lookup.
- Verify B/J values are unchanged and the adjustment is constant across hidden hands within a P2 infoset.
- Check the explainer's two-hand toy example and preservation of differences across hands.
- Run two CFR+ updates and 256-game evaluations, including fresh-responder early-policy query checks.

All simulations and fitting run on the VM. Laptop work is source editing, syntax checks, documentation and the dashboard tunnel.

## Monitoring and timing

Dashboard: **http://localhost:18799**. The existing hybrid dashboard at port 18798 remains available and will show its paused queue.

The V dashboard shows calibration progress, CFR+ update counts, evaluation progress, actual numeric P1 scores with CIs, paired differences and a fresh-D1 comparison plot. VM logs and results:

```text
artifacts/cfr69_v_screen_20261026/
  manifest.json, status.json, checks.json
  calibration/complete.json, offsets.npy
  V_lambda0/, V_lambda05/, V_lambda1/
  evaluations/{B,M02,M03,M10,V_lambda0,V_lambda05,V_lambda1}/
  results.json, results.md
```

Initial estimate: 30–45 minutes for the three full solves and evaluations, plus the remaining current hybrid arm and calibration/checks. This is an estimate; measured timings will be recorded in each solve's `progress.json` and evaluation metrics.

## What would justify the next experiment?

If adjustment gives promising real scores or a useful tradeoff, run a V meta series that generates its own responders. A truly fresh B/J/CALL-only initial menu contains no generated columns to weaken, so its first solve is identical across lambda values with matched settings. The V dynamics begin when its first generated responder is added.

If adjustment improves fixed-opponent scores while worsening fresh-D1, report that tradeoff directly. Do not count a larger adjusted solve objective as real progress. No V meta series is launched automatically by this bounded screen.

## Results

The hybrid queue paused successfully after `roots10` completed update 3,404 and its final publication/evaluation. Its next arm has not started.

Correctness gates passed on the real complete table:

- Calibration took **2.61 seconds**, excluding initial leaf loading.
- Maximum discrepancy in the defining adjusted-mean identity after float32 storage: **5.96e-8 utility**.
- Independent CPU float64 checks, raw lambda-zero equality, unchanged B/J columns, and infoset-constant shifts passed.
- The complete table contains **14,160 legal hand pairs** and **12 menu options** including CALL.
- No reference infoset was below the explicit `1e-30` mass threshold; the minimum was about `7.54e-18`. Some reference histories are therefore extremely rare. Maximum offset was 1.995 utility; aggregate mean offsets across infosets/each responder column were about 0.027–0.032 utility. These are unweighted descriptive means, not predicted changes in real win rate.
- Two adjusted smoke updates finished in 7.58 seconds including loading the full table. The subsequent 256-game-per-matchup smoke evaluation passed, including the fresh responder's early-policy query checks.

Production completed the controls and all three V policies with 65,536 games per matchup. The final results and behavior analysis follow.

## Completed comparison and opening behavior

All three V arms completed. The hybrid queue remains paused. Scores below use real payoffs, 65,536 deals per matchup, and the same evaluation stream. Brackets are 95% game-sampling CIs.

| Policy | P1 vs own fresh D1 | P1 vs B | P1 vs J |
| --- | ---: | ---: | ---: |
| B | 45.830% [45.537, 46.123] | 49.758% [49.481, 50.036] | 53.338% [53.066, 53.611] |
| M02 | 46.875% [46.552, 47.199] | 49.974% [49.692, 50.256] | 52.790% [52.515, 53.065] |
| M03 | 48.223% [47.885, 48.560] | 50.091% [49.805, 50.377] | 52.606% [52.330, 52.881] |
| M10 | 49.173% [48.829, 49.517] | 50.202% [49.911, 50.492] | 52.739% [52.461, 53.017] |
| V_lambda0 | 48.825% [48.482, 49.168] | 50.081% [49.795, 50.368] | 52.639% [52.365, 52.914] |
| V_lambda05 | 48.134% [47.804, 48.463] | 50.343% [50.060, 50.626] | 53.136% [52.863, 53.410] |
| V_lambda1 | 47.364% [47.046, 47.681] | 50.308% [50.026, 50.591] | 53.310% [53.034, 53.587] |

### Exact opening family frequencies

These are claimed families, not the family of cards held. Frequencies are calculated from the saved policy weighted by the actual marginal deal distribution. They have no rollout-sampling CI; differences across training seeds were not tested.

![Opening family frequencies, changes relative to lambda zero, and individual high-card/pair claims](../../figures/cfr69_v_opening_behavior.png)

| Policy | High card | Pair | Two pair | Trips | Full house | Quads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 48.383% | 50.780% | 0.612% | 0.198% | 0.025% | 0.002% |
| M02 | 42.475% | 55.273% | 1.414% | 0.781% | 0.000% | 0.056% |
| M03 | 14.600% | 80.250% | 3.094% | 2.003% | 0.000% | 0.052% |
| M10 | 0.513% | 92.162% | 4.027% | 3.247% | 0.000% | 0.051% |
| V_lambda0 | 1.948% | 90.167% | 4.999% | 2.833% | 0.000% | 0.053% |
| V_lambda05 | 8.343% | 88.519% | 2.355% | 0.727% | 0.000% | 0.056% |
| V_lambda1 | 46.285% | 52.871% | 0.584% | 0.206% | 0.000% | 0.055% |

### Interpretation

- Half weakening increases high-card openings from **1.948% to 8.343%** (+6.395 percentage points). Pair openings decrease by 1.648 points; two-pair and trips openings decrease by 2.644 and 2.106 points respectively.
- Full weakening increases high-card openings to **46.285%**, close to B's **48.383%**. The large individual-claim change is high 6: it accounts for about 30% of all openings under full weakening. Similar family totals do not establish identical hand-conditioned strategies.
- This supports the narrower claim that calibrating responder continuation values can substantially change early bidding. It is consistent with the fixed-B-suffix explanation for M's behavior, but does not establish that these lower openings are closer to equilibrium or that whole games become longer.
- In this fixed-menu screen the behavioral change trades off against fresh-D1 robustness. Relative to lambda zero, lambda 0.5 changes own-D1 P1 win by **-0.692 pp [-1.015, -0.368]**; lambda 1 changes it by **-1.462 pp [-1.850, -1.073]**. Both improve point estimates against B/J. A fresh-responder V meta series could have different dynamics; it has not been run here.
- The plot's bottom panel separates individual high-card and pair claims. The top two panels include all 69 claims, including very small full-house/quads frequencies.

Raw opening summary: [JSON](../../figures/cfr69_v_opening_behavior.json). Reproducible plotting: `scripts/analyze_cfr69_v_openings.py`; dashboard uses the same claim-family definitions. No new games were required for the behavior analysis.

### Storage update, 26 October

With explicit user approval, the four `checkpoint.pt` files under `V_lambda0`,
`V_lambda05`, `V_lambda1` and `smoke` were deleted from the VM (about 3 GiB).
Playable policies, continuation tables, scores, plots and logs remain. Resuming
those exact four CFR solves is no longer possible from their former checkpoints.
