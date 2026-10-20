# 30 claims at a 69-claim budget: own-claim expansion when almost nothing is expanded

**Revised 13 October:** the per-node B4/B2 budgets below still compound with depth. Use the decision schedules (full/4/1, full/2/1, full/1) and the full-expansion control in [own expansion by decision](../69_claim/2026-10-13_02-22-41_69_claim_own_expansion_by_decision.md) instead. The estimator, inclusion-probability and determinism details here still apply.

**Status: proposed (12 October 2026), for Codex to implement and launch.** Stage 1 needs only a saved checkpoint and can run on any GPU; stage 2 is training and must not preempt the running [full-expansion recursive-Q run](2026-10-11_22-46-19_30_claim_full_expansion_recursive_q.md). Keep the regret learning-rate rule fixed here; the [adaptive learning-rate proposal](../18_claim/2026-10-12_10-00-00_18_claim_adaptive_regret_lr_controller.md) is a separate experiment.

## Why the 30-claim results so far do not answer the 69-claim question

Every capped 30-claim run so far expanded most of the available own-claim edges. The risk-guided run expanded about 68% of them on its sampled layers ([work comparison](../../explainers/30_claim_recursive_q_work_comparison.md)), under caps of 30/12/6 by own decision. In that regime nearly every claim gets a sampled target anyway. That is why:

- own-action Q, risk-guided and decision-aware allocation showed no clear gain;
- the fraction expanded barely mattered.

At 69 claims and beyond, the number of own nodes per root multiplies with each own decision, so the fraction of claims we can expand must fall towards zero. The question that matters there has not been tested: **with only a few claims expanded per own node, which allocation rule and which baseline keep the regret estimates usable, and how much policy quality is lost?**

## What the estimator needs

At an own node with both hands known, the current traverser uses, for each legal claim `a`:

```text
expanded with inclusion probability p(a):   Q̂(a) = b(a) + (V̂(ha) − b(a)) / p(a)
not expanded:                               Q̂(a) = b(a)
```

Here `b` is the Q baseline (zero without Q). `CALL` is always scored exactly. The estimate is unbiased for any `p > 0`. Each claim adds variance of about `(1 − p)/p · E[(V − b)²]`.

Regret matching needs precise estimates only for:

- **the support:** claims the current policy plays;
- **the frontier:** claims whose cumulative regret could plausibly turn positive.

A clearly dominated claim only needs its regret to stay at or below zero. With `b = Q` and no expansion, its increment is `Q(a) − V̂`. That is low-noise, and correctly negative whenever Q gets the gap roughly right. The [allocation audit](2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md) found that the current `sqrt(m)` risk rule spends **83–87% of optional slots on provisionally dominated claims**. At 30 claims that waste was affordable; at a 69-claim budget it would not be.

## Candidate rules

All rules expand every legal claim at each player's **first** own decision. That is one node per root, affordable even at 69 claims. They evaluate `CALL` exactly, and differ only at second and later own decisions:

| Rule | Selection at second and later own decisions | Inclusion probabilities |
| --- | --- | --- |
| **U** (current default) | Top 2 claims by regret, plus uniform draws from the rest up to the budget | 1 for the top 2; `k_rest / n_rest` for the rest |
| **R** | Top 2, plus `sqrt(m)` risk-weighted fixed-size draws | As in the [risk-guided run](2026-10-10_23-55-16_30_claim_risk_guided_expansion.md) |
| **D** | Top 2, plus decision-aware risk weights | As in the [decision-aware run](2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md) |
| **T(c)** | Three tiers. **Support:** claims with current-policy probability ≥ 0.02, plus the top 2 by regret, always expanded. **Frontier:** claims with `Q(a) ≥ max(Q_best, call) − 2·max(σ_a, 0.05)` (σ from the risk model), each expanded with probability 0.5. **Tail:** each remaining claim expanded independently with probability `c / n_tail`, so `c` tail claims per node in expectation. | Exact marginals: 1, 0.5, `c/n_tail` |
| **U0** | U with a zero baseline (Q off at own nodes; recursive Q at opponent nodes unchanged) | As U |

Run T at `c ∈ {0.25, 0.5, 1}`. The thresholds 0.02, 2σ and 0.5 are starting values. If stage 1 shows the support or frontier tier routinely exceeds the budget, adjust them once, before stage 2, and record the change.

**Budgets:** compare all rules at two matched mean budgets of optional claims per node, after the first decision:

- **B4:** 4 claims per node on average, about 10–15% of available edges;
- **B2:** 2 claims per node on average, the regime 69 claims will need deep in the tree.

U, R and D take the budget directly as their cap. For T, the tiers set the count, so report its realised mean and tune `c` to land each run within about ±15% of B4 or B2.

## Stage 1: estimator audit on a frozen checkpoint (no training)

**Checkpoint:** the paused risk-guided run at 617.01 measured minutes (iteration 68,366) under `/root/liars_poker/artifacts/cfr30_risk_guided_20261011`. It has regret networks, Q256 and the risk model, and `audit_cfr_plus_30_risk_allocation.py` already loads it. Freeze every network.

**States:**
- Sample deals and play on-policy with the current regret policies to reach own decision nodes at the second, third and fourth own decision of either player.
- Draw about 2,048 distinct (both hands, history) states per (decision index, player) cell. Deduplicate as the allocation audit does.

**Reference:**
- For each state, run 64 independent traversals from that node with **full own expansion** below it and one sampled opponent reply per opponent node, with recursive Q as in training.
- The mean gives the reference action values `Q_ref(a)` and regret increments `r_ref(a) = Q_ref(a) − Σ σ(a′) Q_ref(a′)`.
- The full-expansion estimator's own variance across these runs is the noise floor that no rule can beat.

**Each rule × budget:**
- Run 32 independent traversals from each state, applying the rule at the audited node **and at every own node below it**, as training would.
- Record per state:
  - the regret-increment error against `r_ref`, split by tier: support, frontier, and tail, using the reference's support (`σ ≥ 0.02`) and frontier (`r_ref + max(0, R_net) > 0` under any of the 64 reference draws);
  - **false positives:** the share of tail claims whose estimated increment would make `max(0, R_net(a) + r̂(a)) > 0` when the reference does not. These are the errors that put bad claims into the policy;
  - **policy error:** the total variation distance between `RM(max(0, R_net + r̂))` and `RM(max(0, R_net + r_ref))`, where `R_net` is the regret network's output at that information set. This weights errors by whether they change play;
  - **cost:** expanded own edges, opponent nodes visited, forward passes and wall time per traversal;
  - inverse-inclusion weights: maximum, and effective sample size.

**Primary output:** policy error and support-plus-frontier error **× cost**, per rule and budget. That is error at equal compute. Report U0 against U separately: it measures how much the Q baseline is worth once most claims are unexpanded. That number was invisible at 2/3 expansion.

**Pass:** carry into stage 2 the best one or two rules at B4, together with U at B4 as the control. Drop any rule whose tail false-positive rate is more than twice U's at the same budget, whatever its average error.

## Stage 2: training at a forced low budget

**Prefix:** fork all arms from one shared early checkpoint of the current recursive-Q recipe, restoring trainer, reservoirs, optimizer, Q and RNG:
- 2,048² regret networks and 1,024² strategy networks;
- Q256 with recursive correction at opponent nodes;
- O4 every 30 minutes;
- regret LR `max(1e-4, 1e-3 × min(1, 1000/(t+1)))`.

Use the five-minute prefix from `cfr30_recursive_q_20261010/prefix` if it matches the current code, or make a fresh 30-minute prefix with full first decisions and the 30/12/6 caps.

| Arm | Own expansion after the first decision |
| --- | --- |
| **Cap** | Current 30/12/6 with rule U: the existing capped recipe, at about 2/3 of edges |
| **U-B4** | Rule U at B4 |
| **Best-B4** | The stage-1 winner at B4 |
| **Second-B4** | The stage-1 runner-up at B4, only if it was within its error interval of the winner |

Run each arm for 240 measured training minutes, **sequentially on the same GPU**. Take O4 snapshots every 30 minutes and score them with the same paired depth-two shards. Continue the best low-budget arm and Cap to 540 minutes if the low-budget arm is within its interval of Cap at 240. If the streaming exact evaluator's cost allows, score the final 540-minute policies exactly.

**Record per iteration:** roots per player, own claim edges available and expanded (by decision index), the expanded fraction, opponent nodes, traversal and fit seconds, regret records, unique visited sets, Q validation error, and inclusion-weight maximum and ESS.

**Compare** on three axes, as the work comparison does: measured minutes, cumulative roots, and cumulative own claim edges.

| Outcome | Meaning for 69 claims |
| --- | --- |
| Best-B4 ≈ Cap per minute, using far fewer edges per root | A viable path: low-budget expansion loses little, and the saved work buys roots. Next, B2, then a short 69-claim smoke run. |
| Best-B4 beats U-B4 clearly; both trail Cap | Allocation matters, but quality is lost at this budget. Try B4 with more roots per iteration before going lower. |
| Best-B4 ≈ U-B4, both ≈ Cap | The budget is not binding at 30 claims either. Use the simplest rule (U) at 69 claims, and test B2. |
| All low-budget arms clearly trail Cap | Sparse expansion is the bottleneck. Look at Q quality on rarely expanded claims, and at the output-structure ideas for sharing information across claims, before scaling. |

## Implementation notes for Codex

- **Selection:** `neural_cfr_plus_gpu.py`, the own-claim selection path (around lines 455–579), already supports a top-k priority, uniform remainder, risk-guided and decision-aware selection, using `fixed_size_sample` and `risk_inclusion_probabilities` from `action_risk.py`. Add a `tiered` mode:
  - the support mask is computed from the current regret-matched policy at the node;
  - the frontier mask is computed from Q, the exact call value and the risk σ, as in the decision mode;
  - tail draws are independent Bernoulli(`c / n_tail`).

  Store each expanded edge's exact marginal inclusion probability, as now.
- **Budgets:** a per-decision optional budget, or the existing schedule list, applied **after** the first decision with the first fully expanded (`action_full_first`). For T, log the realised per-node counts by tier.
- **Audit:** extend `audit_cfr_plus_30_risk_allocation.py`, or write a sibling script. It needs to:
  - run R repeated traversals from a given (hands, history) node with a given selection rule, frozen networks and independent RNG streams;
  - return the root action-value vector, plus counts of edges, nodes and forward passes.

  Reuse the batched traverser by seeding it at an interior node, rather than writing a second traversal. Run all rules on the same states and reference.
- **Determinism:** give the selection RNG its own stream per arm, so adding a rule does not change the deals or opponent samples other arms see.
