# 69 claims: own-claim expansion should shrink by decision, ending at one sampled claim

**Status: analysis and proposal (13 October 2026), for Codex to implement and launch.** It builds on the [full own-expansion pilot](2026-10-13_01-40-07_full_own_expansion_pilot.md) and revises the budget design of the [30-claim low-budget expansion proposal](../30_claim/2026-10-12_10-30-00_30_claim_low_budget_own_expansion.md). Do not preempt the running [30-claim full-expansion run](../30_claim/2026-10-11_22-46-19_30_claim_full_expansion_recursive_q.md).

## Summary

- **The pilot measured the tree a uniformly random opponent generates.** A simple expected-size calculation with a uniform opponent reproduces the pilot within about 5%. Random-init networks play uniformly, so the pilot says nothing yet about trained play.
- **Trained play shrinks the tree, but only by a few times.** At 30 claims the trained 1,110-minute policy generated about **3×** fewer full-expansion edges per root than the uniform tree. Even 3–10× smaller, full expansion at 69 claims costs roughly **100×** the per-root work of the 30-claim full-expansion runs. Full expansion is not viable at 69 claims.
- **A fixed per-node cap does not fix it.** Cap 16 still expanded **96%** of the edges available at the nodes it reached. The saving came almost entirely from the first two or three own decisions. Any fixed budget `B ≥ 2` per decision makes work grow like `B^L` with the number of own decisions `L`.
- **Proposal:** expand every claim at each player's first own decision, a small number at the second, and **one sampled claim from the third own decision on**, with the Q baseline at own nodes and `CALL` exact. Schedule full/4/1 costs about **460 / 190** expected claim edges per root (player 1 / player 2) against a uniform opponent at 69 claims: less than the 30-claim full-expansion runs spend per root.
- **This makes Q at own nodes the critical component.** With one sampled claim, every unexpanded claim's increment is `Q(a) − V̂`. The deciding test is whether 30-claim training at these schedules keeps most of full expansion's quality, and how much of that is Q. 30 claims can now reproduce the 69-claim regime, because the schedules are 10–25× cheaper than full expansion there and full expansion remains an affordable control.

## 1. What the pilot measured

`scripts/estimate_own_expansion_tree_size.py` computes, by recursion over the last claim, the expected own nodes and expanded own claim edges per root when:

- the traverser expands a schedule-given number of legal claims at its j-th own decision, drawn uniformly (`None` = all);
- `CALL` is scored exactly and not counted;
- the opponent calls or raises uniformly over its legal actions;
- player 1 opens; when player 2 traverses, the opening claim is uniform.

It ignores hands, which do not affect a uniform policy's tree. Against the pilot's 64-root runs:

| Per root | Calculation | Pilot (64 roots) |
| --- | ---: | ---: |
| Player 1, own nodes, full expansion | 115,613 | 109,546 |
| Player 1, claim edges, full expansion | 231,225 | 219,089 |
| Player 2, own nodes, full expansion | 13,543 | 13,121 |
| Player 1, claim edges, cap 16 | 6,793 | 6,849 |
| Player 2, claim edges, cap 16 | 1,712 | 1,681 |

The pilot's networks have zero-initialised output layers, so they play uniformly. The 1.5–2-minute traversal projection and the 126M-record projection are therefore properties of uniform play.

## 2. How much trained play changes the tree

The only trained-policy measurement of full expansion is at 30 claims, from the [1,110-minute traversal profile](../30_claim/2026-10-11_20-06-00_30_claim_1110_traversal_profile.md). There, strategy rows equal expanded own claim edges:

| 30 claims, per root | Trained (1,110 min) | Uniform calculation | Ratio |
| --- | ---: | ---: | ---: |
| Player 1, full expansion | 496 | 1,492 | 3.0× |
| Player 2, full expansion | 94 | 261 | 2.8× |

The capped risk-guided run is consistent with this. It sampled about 107 claim edges per recorded root with both seats combined, against a uniform-tree average of about 430 under 30/12/6: roughly 4× fewer.

Trained play can also make games **longer** on the sampled path. In the June 69-claim self-play runs (a different trainer), player 1 made 9,868 decisions per 4,096 episodes once trained, against 5,342 near-random. Trained opponents call implausible high claims sooner, which prunes the high branches that full expansion creates. But they raise by small steps after low claims, which lengthens the remaining paths. The net effect at 69 claims is unknown.

**Projection:** if trained play shrinks the 69-claim full tree by 3–10×, player 1 still expands about 25–75k claim edges per root. That is 50–150× the 496 the 30-claim full-expansion run spent. For the same traversal time, that means roughly 100× fewer roots. At 30 claims, full expansion led capped expansion by about 0.014 against 0.021 depth-two at equal roots ([work comparison](../../explainers/30_claim_recursive_q_work_comparison.md); non-causal). A two-orders-of-magnitude root deficit would not be repaid by that.

## 3. Why a per-node cap does not help

The fraction of available claim edges that cap 16 actually expanded at the player-1 nodes it reached in the pilot:

| Player-1 own decision | 1st | 2nd | 3rd | 4th | 5th | 6th and later |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded / available | 23% | 60% | 88% | 97% | 99% | ≥ 99.7% |

Past the third decision, fewer than 16 claims are usually legal, so the cap binds nowhere. Full expansion's 29× extra work came from the first three decisions compounding through every later one.

More generally, with a budget of `B` claims at each later own decision, own nodes per root grow like `B^L` until the game ends. Only `B = 1` makes work grow linearly with game length. That property also makes the cost robust to trained games being longer than uniform ones.

## 4. Cost by schedule

Expected claim edges per root against a uniform opponent. A schedule lists the budget at the first, second and later own decisions; the last entry repeats.

| Schedule | 69 claims, P1 | 69 claims, P2 | 30 claims, P1 | 30 claims, P2 |
| --- | ---: | ---: | ---: | ---: |
| Full | 231,225 | 27,085 | 1,492 | 261 |
| Cap 16 | 6,793 | 1,712 | 639 | 162 |
| 30/12/6 | 2,495 | 932 | 685 | 171 |
| full/4/2 | 677 | 257 | 180 | 64 |
| **full/4/1** | **460** | **190** | **146** | **55** |
| full/2/1 | 271 | 116 | 92 | 37 |
| full/1 | 171 | 76 | 62 | 27 |

The first decision is cheap in every schedule: one node per root, at most 69 claims. Going from full/1 to full/4/1 costs about 2.7× for player 1. The 30-claim test below should show whether those extra second-decision samples are worth it.

## 5. The proposed 69-claim rule

At each traverser own node:

1. **First own decision:** expand every legal claim (`action_full_first`).
2. **Second own decision:** expand `k₂` claims, with `k₂ ∈ {1, 2, 4}` decided by the 30-claim test, using the best allocation rule from that test's audit.
3. **Third and later own decisions:** sample **one** claim with an exact inclusion probability, and estimate every other claim from the Q baseline:

   ```text
   Q̂(a) = Q(a) + 1[a sampled] · (V̂(ha) − Q(a)) / p(a)
   ```

4. **Always:** score `CALL` exactly. Keep recursive Q at opponent nodes and one sampled opponent reply.

What the one sampled claim should be is open. Options are the current policy (on-policy), a mixture with uniform as in VR-DeepDCFR+'s ε = 0.6 outcome sampling, or the tiered rule's support. The audit in stage A1 compares them.

**What it depends on:** with one sampled claim, the regret network learns how most claims compare at deep nodes almost entirely from Q. A biased Q gives biased increments wherever the claim is rarely sampled. The unbiasedness argument holds only for claims with `p(a) > 0`, and the variance on rarely sampled claims scales with `1/p(a)`. Q's error on claims the policy rarely plays therefore becomes the main risk. It is also where sharing information across claims (action features rather than one output per claim) would matter first.

## 6. Experiment A: 30 claims at 69-claim schedules

This replaces the per-node B4/B2 budgets in the [12 October proposal](../30_claim/2026-10-12_10-30-00_30_claim_low_budget_own_expansion.md) with decision schedules. Its estimator, inclusion-probability bookkeeping and determinism notes still apply.

### A1. Estimator audit on a frozen checkpoint (no training)

As in the 12 October proposal's stage 1, but with the schedule applied at the audited node **and every own node below it**:

- **Checkpoint:** the paused risk-guided run at 617.01 minutes, or, when it finishes, the full-expansion recursive-Q run's latest checkpoint. That checkpoint matches the control in A2.
- **States:** about 2,048 on-policy states per (own decision index 2–4, player).
- **Reference:** 64 full-expansion traversals per state.
- **Arms:**
  - full/4/1, with the decision-2 rule set to uniform, risk-guided or tiered;
  - full/2/1;
  - full/1 with the sampled claim drawn on-policy, ε-mixed (ε ∈ {0.2, 0.6}) or uniform;
  - full/1 with a zero baseline (U0).
- **Report:** policy TV error and support-plus-frontier increment error **per unit of traversal cost**, tail false-positive rate, inclusion-weight maximum and ESS. Report U0 against Q at full/1 separately, as the direct measure of what Q is worth in this regime.

**Pass:** carry the best decision-2 rule and the best one-claim sampler into A2. If Q is not clearly better than U0 at full/1, stop and fix Q before A2. Look at its error on rarely played claims, by seat and depth.

### A2. Training forks

Fork every arm from one shared early checkpoint of the current full-expansion recursive-Q recipe, restoring trainer, reservoirs, optimizers, Q and RNG. The recipe: 2,048² regret networks, Q256, regret LR `max(1e-4, 1e-3 × min(1, 1000/(t+1)))`, O4 every 30 minutes.

| Arm | Own expansion | Own-node baseline |
| --- | --- | --- |
| **Full** (control) | Every claim at every own decision | None needed |
| **S4** | full/4/1 with the A1 decision-2 rule and one-claim sampler | Q |
| **S1** | full/1 with the A1 sampler | Q |
| **S1-U0** | full/1 | Zero (Q only at opponent nodes) |

Run 240 measured minutes each, sequentially on the same GPU, with O4 snapshots every 30 minutes scored on the same paired depth-two shards. Continue the best schedule arm and Full to 540 minutes if the schedule arm is within its interval of Full at 240.

**Roots:** keep the same root ramp in every arm. The schedule arms' traversals are 10–25× cheaper, so their iterations may become dominated by fitting and Q. If traversal is under 30% of S1's iteration time, add **S1-4×**: S1 with four times the roots per iteration. That makes the cheaper traversal buy more data rather than more fits.

**Record per iteration**, by own decision index: available and expanded claim edges, own nodes, roots per player, opponent nodes, traversal / fit / Q seconds, regret records, unique visited sets, Q validation error, and inclusion-weight maximum and ESS. Compare on measured minutes, cumulative roots and cumulative own claim edges.

| Outcome | Meaning for 69 claims |
| --- | --- |
| S4 or S1 ≈ Full per minute | Viable. Use the cheaper schedule at 69 claims. |
| S4 > S1, both trail Full | Second-decision width matters. Use full/4/1, and consider a larger `k₂` or a third-decision budget of 2 at 69 claims, priced with the table above. |
| S1 ≫ S1-U0 | Q carries the deep regret estimates, as expected. Invest in Q quality before scaling. |
| S1 ≈ S1-U0, both trail Full | Q is not helping at own nodes. Investigate Q before 69 claims rather than widening the schedule. |
| All schedule arms clearly trail Full | Losing the expansion costs more than the roots gained. Revisit before 69 claims: action features in Q and the regret net, or more first-decision work. |

## 7. Experiment B: 69-claim workload re-pilot

Before any long 69-claim run, repeat the [pilot](2026-10-13_01-40-07_full_own_expansion_pilot.md) with realistic settings:

- **Schedules:** the A2 winner, full/1 and cap 16.
- **Scale:** 1,024 roots per player, as one batch if memory allows, and records **committed** to the real reservoirs.
- **Policies:** random init, and the current policies after about 30 measured minutes of training with the chosen schedule. The second gives realistic game lengths, which uniform play does not.
- **Report:**
  - per own decision index: own nodes, available and expanded claim edges;
  - on-policy game length;
  - regret and strategy records per root;
  - reservoir turnover, meaning the iterations a 16M regret reservoir holds;
  - the full iteration time, split into traversal, Q, fitting and insertion.

Against uniform play under full/4/1, the calculation predicts about 420 own nodes (regret records) and 650 claim edges (strategy records) per root, both seats combined. At that rate a 16M regret reservoir holds roughly 38k roots. Check that against the measured figure, and size the reservoirs and root ramp from it. Keep the 18-claim lesson of giving player 1 fewer roots than player 2: player 1's tree is about 2.5× larger under these schedules.

## Implementation notes for Codex

- **Schedules:** indexing includes the first own decision, even when `action_full_first` overrides it. Use `[69, 4, 1]` for full/4/1 at 69 claims, or `[30, 4, 1]` at 30 claims, not `[4, 1]`. The final entry repeats at every later own decision. The projections above describe the written schedules, not the mislabelled historical 69-claim run whose `[4, 2]` actually means full/2/2/.... Check inclusion probabilities and exact `CALL` separately.
- **Own-node Q:** the full-expansion recipe skips own-node Q inference. Every schedule arm must run it at every own node with unexpanded claims.
- **One-claim sampler:** add on-policy, ε-mixed and uniform options for the single sampled claim, with the inclusion probability `p(a)` stored for the importance weight.
- **Logging:** add per-decision-index edge and node counters to `training.jsonl` in every trainer. That also fixes the missing edge counts that limited the [work comparison](../../explainers/30_claim_recursive_q_work_comparison.md).
- **RNG:** keep the selection RNG on its own stream per arm, so that arms see the same deals and opponent samples.

## Limits

- The uniform-opponent calculation ignores hands and the actual policy. Only the trained 30-claim profile checks it, and only at one checkpoint.
- The trained-tree ratio at 69 claims (3–10× assumed here) is unmeasured; experiment B measures it.
- The 30-claim per-root advantage of full expansion comes from historical runs that differed in checkpoint, hardware and root schedule. It is context, not a causal estimate.
- Schedules ending in one sampled claim move almost all deep-tree information into Q. If Q generalises poorly to rarely played claims at 69 claims, a 30-claim success may not transfer. Report Q error by claim frequency in both experiments.
