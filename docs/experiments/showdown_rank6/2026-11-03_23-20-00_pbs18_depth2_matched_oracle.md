# Depth-two opening with matched terminal oracle continuations

## Question

Can a depth-two opening solve produce a low-exploitability complete policy when
its handwise continuation values come from accurately solved subgames and its
deployment retains the matching continuations?

This tests the shallow-oracle premise behind the ReBeL discussion. It is an
ordinary 18-claim diagnostic, not a scalable training recipe. The opening search
is two public actions deep; the diagnostic oracle solves the remaining game to
terminal outcomes. Later play uses those terminal policies, **not repeated
depth-two online solves**. Success would justify testing learned replacements;
it would not establish that our current network or continual resolving works.

## Construction

1. Start the opening CFR+ solve from uniform legal strategies. At every leaf
   query, use both current hand-reach factors together with the correlated deal
   distribution. Opponent and own reach remain separate.
2. Group the continuation roots by last claim and solve each group in batches
   using the existing fused GPU terminal CFR+ implementation. Start at 256
   updates. Retry only roots whose exact local gap exceeds **0.02 percentage
   points**, with 1,024, 4,096, then at most 16,384 updates. Fail explicitly if
   this threshold cannot be met; do not silently accept a poor oracle.
3. Return conditional **best-response hand values against the solved opposing
   strategy**, including for hands assigned zero own reach. Store the matching
   terminal strategies for this query. All-zero range factors use the existing
   uniform fallback; counterfactual mass is still applied by the trunk backup.
4. After each complete alternating opening update, join that opening strategy
   to its matching terminal policies. Accumulate complete strategies with linear
   iteration weights and each player's own reach. This integrates every opening
   iterate exactly, rather than estimating a hidden mixture with 32 or 64 seeds.
   The two players' private mixtures are independent.
5. Run 256 opening updates. Save full policies and exact unrestricted best-response
   scores at 8, 32, 64, 128 and 256 updates. Independently check the final policy
   with the separate CPU/FP64 evaluator.

There is no action-probability smoothing and no second, lower-budget continuation
solve during deployment. Consecutive identical oracle queries reuse their values
and policies. Only the latest continuation policies and the running complete
mixture are held in GPU memory.

## Accuracy and interpretation

The teacher is approximate, not literally exact. Its measured local Nash gap is
an acceptance criterion; it is **not** a uniform all-hand value-error certificate.
The independent whole-game exploitability calculation is the decisive result.
We also record the maximum handwise BR-minus-on-policy value as a diagnostic.

The frozen capacity-rich value network is evaluated on the exact PBS queries
made by this run. It does not drive the opening search. These measurements give
matched-query prediction errors, not a neural-policy comparison by themselves.

If the complete-policy gap falls substantially with more opening updates, the
old depth-two result was not evidence of an inherent depth-two limitation. A
controlled network substitution is then the next useful comparison. If it does
not, examine oracle tolerance, zero-reach treatment and solver/averaging contracts
before blaming value-network capacity.

## Checks and operation

Five local tests passed: stitching covers the full tree, counterfactual leaf
values agree with an independent full-tree backup (including zero-own-reach
hands), repeated identical queries reuse the same policies, inadequate teacher
accuracy is rejected, and private mixtures retain own-reach semantics. The GPU
launcher also runs the fused terminal arithmetic tests before the experiment.

- VM: 58333403, existing research RTX 5090; separate 5v5 unaffected.
- Serialized with other PBS jobs using `artifacts/pbs18_20261103/owner.lock`.
- Launcher: `scripts/start_pbs18_depth2_oracle.sh`.
- Runner: `scripts/run_pbs18_depth2_oracle_benchmark.py`.
- Oracle: `scripts/pbs18_matched_oracle.py`.
- Remote log: `artifacts/pbs18_20261103/depth2_matched_oracle.log`.
- Remote outputs: `artifacts/pbs18_20261103/depth2_matched_oracle/`:
  `status.json`, `events.jsonl`, `scores.json`, policies and queried value labels.
- Final report/figure generated automatically after independent verification.

## Results

Completed. Final score independently verified with CPU/FP64 full best responses.

![Depth-two oracle convergence](../../figures/pbs18_depth2_matched_oracle_20261103.png)

| Opening updates | Exact gap | P1 wins vs BR | P2 wins vs BR | Elapsed minutes | Largest accepted leaf gap |
|---:|---:|---:|---:|---:|---:|
| 8 | 12.585634% | 44.975193% | 42.439175% | 1.06 | 0.019041% |
| 32 | 4.990739% | 51.191376% | 43.817883% | 4.34 | 0.019959% |
| 64 | 3.429657% | 51.901573% | 44.668770% | 8.82 | 0.019959% |
| 128 | 2.368381% | 52.414017% | 45.217602% | 18.07 | 0.019959% |
| 256 | 1.560928% | 52.867550% | 45.571522% | 37.65 | 0.020000% |

[Raw scores](../../data/pbs18_depth2_matched_oracle_20261103.json). These are exact full-game scores of saved policies, so there is no sampled-game CI.
