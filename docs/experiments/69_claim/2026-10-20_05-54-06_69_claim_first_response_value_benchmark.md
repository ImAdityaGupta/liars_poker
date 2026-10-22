# 69 claims: timing local first-response leaf values on the 5090

**Measured:** 20 October 2026 on Vast instance `55757575` (RTX 5090).  
**Status:** timing and correctness pilot only; no guarded/unguarded response policy or whole-game result. The opening meta run was interrupted during P27's solve, after completed P26. The instance remains running and the meta job is stopped.

**Follow-up:** [GPU CFR+ and a one-step responder option](2026-10-20_06-08-21_69_claim_first_response_speed_followup.md) remove much of the avoidable cost below. The day-scale estimate here applies to the exhaustive full-R22/CPU prototype, not the preferred next design.

## Question and setup

We want to know whether a first-response resolver can obtain its continuation values **when a public root `(c,r)` is requested**, rather than materializing values for every possible root. P1 uses the frozen P22 opening at the first decision and blueprint B after its next raise. The local resolver would compare `CALL` and every legal P1 raise `a>r`, ending its tree immediately after `a`. At each resulting P2 leaf information set `(c,r,a,h2)`, P2 chooses a continuation from B, J, always-call, R22, and later generated responders. That choice must be shared across possible hidden P1 hands. `CALL` is an exact terminal truth-table lookup; raised-claim values need continuation rollouts.

The benchmark enumerates every legal ordered private-hand pair at each local raise and uses a batched GPU rollout to the end. It analytically averages CALL probabilities along the continuation; continuing raises use one Monte Carlo draw per row per replicate. It times the **leaf-value engine** and separately times the existing tabular CFR+ solve on a synthetic payoff tensor of the same shape. It does not time constructing a real tensor, a root guard, a fresh responder to the modified policy, or repeated meta iterations.

P22 is `artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy`, SHA256 `52e2f64d8e75ae7f213e11d95c19212cbbd8fd35b8414891c5b591dc23691294`. B is the pinned D8M 42,752-iteration average; J is the June comparison policy. R22 is the frozen depth-one P2 responder to P22+B, not a fresh responder to the proposed composite policy. All trials below used the same 5090 and seed 4242; the first rollout timing excludes policy loading and input generation (roughly 0.5–0.7 s setup in these reports). Timings vary between cold runs, so they are estimates, not latency guarantees.

## Measured costs

`(c,r)=(11,12)` is a useful common opener: P22 chooses claim 11 with 16.90% marginal probability over deals. This is **opening-claim mass**, not the probability that P2 raises to 12. P22 supports that opening on 123 of 126 P1 hands, leaving 13,950 legal ordered hand pairs and 56 P1 raises: **781,200 raised-leaf rows** for one full local option column. The early `(0,1)` root has 67 raises and 948,720 rows.

| Work on 5090 | `(11,12)` | `(0,1)` | What dominates |
| --- | ---: | ---: | --- |
| B, all raised leaves, first pass | 0.80 s | Not measured | Batched fixed-policy continuation |
| J, all raised leaves, first pass | 0.77 s | Not measured | Batched fixed-policy continuation |
| B/J, each additional independent rollout | 0.19–0.25 s | Not measured | Same rows and fixed policies |
| R22, all raised leaves, cold first pass | **29–77 s** across two identical runs | **129 s** | Generating cached depth-one P2 choices at suffix histories |
| R22, next two rollouts after first pass | 6.17 + 3.86 s in one run; 5.85 + 3.57 s in another | Not measured | New suffix histories; cached ones are cheaper |
| R22, eight rollouts total in one run | **97 s** | Not measured | Cost falls as the responder-choice cache fills |
| CFR+ tabular solve, 500 iterations, synthetic values | **17.7 s** with four options; **18.2 s** with eight; **20.7 s** with sixteen | Not measured | Existing Python/NumPy solver |

The R22 cold spread is real in these measurements; it has not been explained. The 29 s run generated 59,075 unique responder choices and 30.3 million network rows over three rollouts. The separate 97 s eight-rollout run generated 69,632 unique choices and 35.3 million network rows. The `(0,1)` first pass generated 122,397 choices and 118.3 million network rows; GPU reserved memory reached 7.0 GiB. At `(11,12)`, reserved GPU memory reached 3.2 GiB for R22 and 1.7 GiB for B/J. The measurement therefore gives no sign of a 5090 VRAM limit at these roots.

In a separate 131,072-row R22 trial, 29.03 of 29.35 s went into obtaining later responder choices, and 21.17 s of that was neural-network query time (10.43 million queried network rows across 197 queries). This pins the main cost on suffix response generation, rather than terminal rollout arithmetic. The batch-size pilot found fixed B/J throughput around 3.0–3.8 million rows/s at 131,072 rows per batch. R22 improved much less with larger outer batches; its nested history queries dominate. A 65,536–131,072 outer batch is a sensible initial setting without adding more scheduling machinery.

The 100-iteration synthetic solves took 3.7–5.5 s across menus of four, eight, and sixteen. These timings include no guard and say nothing about CFR+ convergence or strategic gain. Three P1 hands have exactly zero P22 support at opening claim 11; the existing opening solver divides by per-hand chance mass. The timing harness adds negligible mass to those legal deals **only for timing**. A real resolver must handle such unreachable rows explicitly, with B as a defined fallback, rather than rely on that numerical trick.

Batch-vs-scalar continuation checks passed: maximum absolute error was below `1e-6` for sampled B and J rows, and zero for the sampled R22 rows. This validates a few traversals, not the counterfactual root weights, guard, or full composite best response.

## Algorithm choice for the first real pilot

Use **on-demand batched Monte Carlo local values**. At an actual or counterfactual public root `(c,r)`, enumerate the local legal raises and hand pairs, calculate exact CALL values, and estimate one raised-leaf column for each current menu option. Keep only local means and uncertainty counts in a versioned public-root cache. Reuse B/J columns and frozen R22 choices for independent continuation replicates; a new menu policy adds one local column. The solver still represents all P1 hands at that public root jointly. No particular private hand or leaf is selected because it happened in one game.

The fixed-policy columns are cheap. The depth-one option currently sets the wall time, especially at early roots. The first optimization should be **reuse of already computed responder choices and batched neural queries**, which the current engine already partly does; do not build an all-root value table or a value network merely to avoid a sub-second B/J traversal. A single common-root estimate with R22 and a 500-iteration solve appears feasible on the order of tens of seconds to a couple of minutes, depending on cold-run variation and replicate count. The early root is already over two minutes for **one** R22 rollout, so a real rollout budget should be adaptive and accompanied by held-out uncertainty checks. These figures are local-root costs, not whole-game test-time latency estimates.

**Full-meta cost correction:** the current `BatchedLimitedBestResponse.depth_one_choices_many` prefetches P1's reply after *every* legal P2 first raise. P22 has positive support on all 69 opening claims, so a complete fresh responder requests **all 2,346 public `(c,r)` roots**, including ones ordinary play rarely reaches. Across them are 52,394 raised public leaves and about 724 million raised-leaf/hand-pair rows after filtering P22-zero P1 hands. That is about 927 times the `(11,12)` raised-row workload. Straight row scaling puts one cold R22-like column at roughly 7.5–20 hours, or about 25 hours for eight replicates using the observed eight-replicate run; changing suffix lengths and cold-run variation make this only an order-of-magnitude estimate. Scaling the synthetic 500-iteration solve by local action count suggests around 5 hours **per solve arm** over all roots. Two solve arms and two newly generated responder columns could therefore approach 2–3 days for a full later meta iteration on this machine. Measure a representative spread of roots and the composite responder end to end before committing to that budget. Evaluate apparent gains on independent rollout draws, because a CFR+ solve can exploit Monte Carlo errors in the leaf table. The guard's outside values can use the same local columns, but their accuracy and the guard's strategic effect remain unmeasured.

## Reproducibility and data

Scripts: [batched leaf benchmark](../../../scripts/benchmark_cfr69_first_response_leaves.py) and [synthetic solve benchmark](../../../scripts/benchmark_cfr69_first_response_solve.py). Raw JSON reports are in `artifacts/cfr69_first_response_bench_20261020/`, including `top_c11_r12_b_enumerated_3reps.json`, `top_c11_r12_j_enumerated_3reps.json`, `top_c11_r12_r22_enumerated_3reps.json`, `top_c11_r12_r22_enumerated_8reps.json`, `early_c0_r1_r22_enumerated.json`, `top_c11_r12_r22_network_breakdown.json`, and `solve_menu_scaling.json`. P22 and the R22 value table were copied into local ignored `artifacts/cfr69_meta_20261020/` and checked by hash. The [resolver experiment plan](2026-10-20_05-00-27_69_claim_p22_first_response_resolve_plan.md) has been updated to use local on-demand values.
