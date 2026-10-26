# R series: learn both P2 decisions with an expanding continuation menu

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

**24 October 2026, Europe/London.** Follow-up to the [four-action storage and CFR+ benchmark](2026-10-24_15-15-00_69_claim_p2_four_action_storage_and_cfr_benchmark.md). Uses the existing RTX 5090. Q remains paused. This is a new run, with no Q/M strategy initialization and no J continuation column.

## Live run and dashboard

- Dashboard: [R-series monitor, port 18794](http://127.0.0.1:18794/).
- Tunnel script: `scripts/tunnel_cfr69_r_dashboard.ps1`.
- VM working directory: `/root/liars_poker`.
- Run directory: `artifacts/cfr69_r_meta_20261024/`.
- Runner: `scripts/start_cfr69_r_meta.sh`, orchestrating `scripts/run_cfr69_r_meta.py`.
- Dashboard: `scripts/monitor_cfr69_r.py`, reads files without modifying the run.
- Restart the runner with the same command/root. It skips completed stages, reuses checksummed column blocks, and restores the current CFR+ checkpoint.
- Create `STOP_AFTER_STAGE` inside the run directory to request a stop at the next stage boundary. The VM itself is left running. No experiment artifacts are automatically deleted.

## The game we solve

| Decision | Acting player | Treatment |
| --- | --- | --- |
| Opening `c` | P1 | Optimized inside CFR+ |
| CALL or raise `r` | P2 | R's first saved decision |
| CALL or raise `a` | P1 | Optimized inside CFR+ |
| CALL or raise `b` | P2 | R's second saved decision |
| Cut at `(c,r,a,b)` | P1 | Chooses continuation option by its own hand and public history |
| Remaining game | Both | P1 follows its selected frozen option; P2 follows B |

The initial P1 continuation menu is **B and always CALL**. A later round retains these and every previously generated full receding D1(R) continuation. J is an evaluation opponent only. The playable R policy saves P2's first and second decisions and follows B after those decisions; it does not execute a hidden continuation menu itself.

Each CFR+ solve starts fresh regrets and averages with the existing default B fallback where regret mass is zero. We do not initialize it from any Q or M snapshot. The saved policy is the accumulated average, not the last instantaneous regret-matching strategy.

## Continuous stage order

1. Build B's continuation column once.
2. Train R01 using B + CALL.
3. Evaluate R01 against B, J, M02, M10 and its own fresh D1. Also evaluate intermediate CFR+ snapshots against their own fresh D1.
4. Generate D1(R01)'s four-claim continuation column, with P2's B suffix held fixed during the rollouts. D1's hand ranges use **both** saved R01 decisions.
5. Optimize P1's early play against frozen R01 and that frozen D1 continuation. Independently replay the resulting attacker against R01.
6. Train R02 with B + CALL + D1(R01). Repeat, adding one responder per round.

The main diagnostic is completed before the next policy solve starts. A missing dashboard point means that its column or independent replay has not finished.

## Settings

| Component | Setting |
| --- | --- |
| Public four-claim histories | 864,501 |
| Compatible ordered hand pairs/history | 14,160 |
| B column entries | 12,241,334,160 |
| Rollouts/compatible entry | 16; immediate CALL branches integrated exactly |
| Column workers | 8, shared dynamic queue |
| Public histories/task | 32 |
| Responder inference fetch batch | 512 histories |
| Random draws | GPU; independent trajectory draws, deterministic per-root seed |
| Continuation storage | Float16, lossless compressed blocks with checksums |
| CFR+ updates | 2,000 every meta iteration |
| Deals/update/player traversal | 2 × 32,768 for updates 1–1,000; 3 × 32,768 thereafter |
| CFR parent batch | 524,288 |
| Continuation query batch | 2,000,000 |
| Native gather threads | 32 |
| Regret clipping | After summing all microbatch increments for that player |
| Playable snapshots | Updates 500, 1,000, 1,500, 2,000 |
| Rolling restart checkpoint | Every 100 updates and at completion |
| Intermediate snapshot evaluation | 4,096 games versus its own D1 |
| Final supporting evaluations | 16,384 games/opponent |
| Main optimized-early diagnostic | 65,536 fresh games |

Snapshots at every 500 updates keep the learning curve visible without saving 20 large second-decision tables per round. Checkpoint evaluations happen after that round's CFR stage. The dashboard shows update progress during training and the checkpoint score curve as evaluations finish.

The earlier benchmarks projected roughly 4 hours to build the one-time B column, around 2.7 hours for a new responder column, and 26–64 minutes for a 2,000-update CFR schedule at eleven menu options. These are projections, not promises; actual R strategies change branch counts. R01 starts with only two menu options. The dashboard records measured stage durations and throughput.

## Main diagnostic: direct early optimization instead of another CFR solve

With R fixed and the continuation fixed to D1(R), only P1's first two decisions need optimizing. This is a single-agent decision problem with a known stochastic opponent. We can calculate it by backward induction, eliminating an additional CFR convergence budget.

For each P1 hand `x`, first use the exact conditional chance distribution `P(y | x)` over compatible P2 hands. At each `(c,r,a)`, sum P2's CALL payoff and its raised-claim continuation values, weighted by both saved P2 action probabilities. Compare those values with P1's immediate CALL at `(c,r)`. Choose the best response separately for each public history and P1 hand. Finally sum P2's first-action branches to choose P1's opening.

Opponent-hand weights include `P(y | x) × R(r | c,y)` and, for a four-claim continuation, `R(b | c,r,a,y)`. There is no averaging uniformly over compatible hands and no exposure of the opponent's hand to the attacking policy.

This is **exact for the stored Monte Carlo leaf table**. It does not make the underlying continuation values exact. Consequently, the dashboard's main point comes from independent whole-game replay, not the optimized table objective. The estimated table objective is retained separately in `optimization.json`.

## Measurements and confidence intervals

All displayed percentages are **P2 win rates**, with higher better for R. These are not full-game Nash exploitability certificates. Fixed opponents are B, J, M02 at update 1,000, and M10 at update 6,000. Direct D1 is the full receding depth-one attacker; it is not one D1 decision followed by B.

Whole-game evaluation samples correctly weighted deals, integrates stochastic CALL branches exactly, and samples continuing raises. Confidence intervals use the variance of these independent per-game payoff estimates. They cover deal/rollout sampling noise, not leaf-table estimation error, attacker incompleteness, or policy selection. The optimized-early replay uses a different RNG stream from column generation.

## Storage and restart behavior

- `column_b/column/`: compressed B values, approximately 4 GiB from the pilot estimate.
- `column_d1_rNN/column/`: compact responder values; exact CALL rows omitted and reconstructed, approximately 1 GiB/column in the pilot. Actual sizes depend on R.
- `solve_rNN/snapshot_02000/`: final playable `p2_first.npy`, `p2_second_packed.npy`, and `complete.json`. The second table is approximately 0.43 GiB.
- `rolling_checkpoint.pt`: one atomically replaced restart checkpoint for the active solve. Older playable snapshots remain saved.
- `evaluation_rNN/metrics.json`: supporting whole-game scores.
- `evaluation_rNN/curve/`: intermediate own-D1 checkpoint scores.
- `evaluation_rNN/optimized_early_d1/`: optimized early attacker, table objective, independent main score.
- `status.json`, `events.jsonl`, stage logs, per-column progress, and per-update JSONL: live monitoring and diagnostics.

The VM had **46 GiB free** before launch. The runner checks for at least 6 GiB free at each stage boundary and reports a failure/pause if that threshold is crossed. This is a capacity check, not a deletion policy. The compressed columns and policies are retained. Host lookup memory now allocates only B's dense column (22.8 GiB), rather than B+J (45.6 GiB).

## Correctness checks before launch

- Reduced-menu native storage passed bitwise all-option and selected-option lookups.
- CFR+ regret increments and both P2 average-strategy accumulators matched the independent recursive oracle within approximately 3.2e-7.
- The 69-claim packed second-decision playback matched CPU row lookup exactly.
- Modified second-decision probabilities propagated into D1's opponent reach with zero observed error against the explicit product of first and second probabilities.
- Native/vectorized D1 scoring was checked against the reference responder on 1,512 hand/history combinations, plus all 126 opening hands. Numerical ties are checked by their score gap rather than requiring identical tie-breaking.
- A B-equivalent R wrapper matched the established whole-game rollout path within 5.3e-6 on 2,048 paired games.
- Early backward optimization matched independent explicit enumeration on a structural test.

The evaluation smoke test found a native-kernel edge case: that kernel reserves a CALL column and assumes a previous claim. The opening has neither. The opening now uses the existing vectorized float64 scoring path, and has an explicit reference-choice test. This new path is tested before launching; the old Q whole-game evaluator used its separate reference path.

Source base revision: `de4f4eb6ee1b4a880076385502b909e846b0129a`, plus the explicitly transferred R implementation files. Full launch archive hash and startup status are recorded with the run artifacts.

A second smoke check exposed a numerical tie: float32 policy probabilities gave a raise a win score of 1.0000000024 against a certain-win CALL. R now clips unnormalized win scores to their exact [0, reachable probability mass] bounds before choosing, with only a 1e-12 relative summation-tie tolerance. Both column generation and evaluation use this same responder. This removes a probability-bound violation; it does not add search depth or a strategic action margin.

## Launch status

The continuous runner and dashboard were launched on the existing 5090. The matched Pure B reference evaluation completed (16,384 games per matchup), and the B continuation column is now building. The runner will automatically train R01, evaluate it, build D1(R01), perform the optimized-early diagnostic, and proceed to R02 and later rounds.

A brief startup restart enabled the deduplicated B-inference flag from the timing pilot. Already completed independent rollout blocks were retained; both paths evaluate the same frozen B policy. No old experiment data was deleted. After restart, the dashboard reported 91% GPU utilization and about 14 GiB GPU memory in one live sample. These are instantaneous measurements, not average throughput claims.

The final cached/direct continuation smoke covered 32 histories and matched within **3.785e-6**. The independent responder comparison found 1,502 identical choices and ten numerical ties, with maximum conditional score difference **5.19e-8**, in the 1,512-hand panel. Opening choices also passed their reference check. Dashboard JavaScript passed syntax and render tests with score tables, CIs, and plotted points; both the VM API and the local forwarded URL were checked.

The new main diagnostic has no Pure B point yet. The Pure B row on the dashboard is explicitly a supporting matched-opponent reference, not a claimed optimized-early own-D1 measurement.

### Sustained-startup memory fix

Eight simultaneous early histories exposed a CUDA allocation peak absent from the stratified timing panel. The rollout's neural forward passes are now limited to **32,768 rows per inference chunk**, retaining all eight workers and all sixteen replicas. Deduplication remains enabled for B. Completed blocks were preserved through the restart. Cached/direct rollout parity remained within 3.785e-6 after this change.

The multiprocessing failure path now cancels queued-task feeder joins before closing workers, so a failed column exits and the runner reports it instead of hanging with stale running status. These changes affect execution and monitoring, not the specified game or continuation menu.

## Pure B reference: optimized early play with B + CALL

Added after B's full continuation column completed, while R01 continued training. This diagnostic reuses that column and does not generate another continuation table.

P2 is fixed to pure B. P1 optimizes its opening, its second decision, and its private-hand choice between B and CALL at each four-claim public history. At the cut, the calculation is:

`reach[y] = P(y | x) ? B(r | c,y) ? B(b | c,r,a,y)`

Compare `sum_y reach[y] * V_B(c,r,a,b,x,y)` with the corresponding weighted exact CALL payoff, then select one option for that public history and P1 hand. Taking the maximum separately for each hidden P2 hand would be invalid and is explicitly checked against. The selected options are stored as a 16-byte bitset per public history (about 13.2 MiB total), and early decisions are found by backward induction.

The optimization streams compressed blocks on the VM's CPU using one thread at reduced scheduling priority, alongside the existing CFR+ run. Independent GPU replay uses 65,536 correctly weighted deals with seed 20267000. It follows the optimized early decisions, selects B or immediate CALL at P1's third decision, and follows B thereafter if selected. Confidence intervals cover independent replay sampling noise; the optimized table objective is kept separate.

Artifacts: `artifacts/cfr69_r_meta_20261024/evaluation_b/optimized_early_b_call/`. The `replay/metrics.json` result is exposed as a blue Pure B reference at x=0 on the main dashboard, and in the Pure B table row. It is labeled **optimized early + B/CALL**, because later R points use **optimized early + own frozen D1(R)**. The attacker continuation menus differ, so this is a useful baseline rather than an identical-attacker comparison.

Implementation: `scripts/optimize_cfr69_b_call_reference.py`, `scripts/run_cfr69_b_call_reference.sh`, and the optional B/CALL handoff in `scripts/evaluate_cfr69_r.py`. The default D1 evaluation path is unchanged. A 4,096-game replay check matched all-B and all-CALL reference paths bitwise; 4,007 games exercised a difference between those options in the forced-early-raise test. R training was not paused or restarted for this diagnostic.

### B/CALL reference result

| Defender | Attacker | P2 win rate | 95% CI | Independent games |
| --- | --- | ---: | ---: | ---: |
| Pure B | Optimized early + B/CALL | **44.7821%** | **[44.4864%, 45.0777%]** | 65,536 |

The table objective predicted 44.6029% P2 wins; the separately replayed score above is the reported measurement. Optimization took 253.1 seconds on one VM CPU thread, and replay took 2.17 seconds. This reused the existing B column, generated no new leaf table, and did not pause R01. R01 finished its 2,000 updates and started its own D1 continuation column during this work.

For context, the existing direct-D1 supporting baseline was 46.5693% [45.9959%, 47.1426%] P2 wins over 16,384 games. The new restricted attacker finds a lower B win rate despite having only B/CALL continuations, illustrating the value of optimizing early play. These use different seeds and sample counts; the comparison is not paired.

The selected early policy and compressed-bitset menu are archived locally in `artifacts/cfr69_b_call_reference_result.tgz`, together with metrics and replay checks. The dashboard's blue reference point and Pure B row report the independent 44.7821% result.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.


### Hypothesis and completed trajectory

Jointly improving P2's first two decisions should address weaknesses that a
one-decision Q policy cannot repair. B remains the P2 suffix; the initial
continuation menu is B + CALL, then full D1 responders are added.

R01-R07 completed. The following D1(R07) column was paused at **286,336 /
864,501 histories** for neural suffix work. Thus R07 has no completed own
optimized-early diagnostic here. All percentages below are **P2 wins**.
Optimized-early scores use **65,536 games**; the saved direct-D1 and M10
scores use **16,384 games** each, with different round seeds.

| Policy | Optimized early + own D1 [95% CI] | Direct own D1 [95% CI] | Against M10 [95% CI] |
|---|---|---|---|
| R01 | 39.6307% [39.3289, 39.9324] | 50.3380% [49.6653, 51.0108] | 50.6449% [50.0541, 51.2358] |
| R02 | 44.7267% [44.4044, 45.0490] | 49.2436% [48.5909, 49.8963] | 50.0611% [49.4939, 50.6283] |
| R03 | 47.2190% [46.8877, 47.5503] | 49.0492% [48.4054, 49.6930] | 49.5581% [48.9969, 50.1193] |
| R04 | 47.5741% [47.2392, 47.9091] | 48.4155% [47.7717, 49.0592] | 49.3779% [48.8184, 49.9374] |
| R05 | 48.0673% [47.7316, 48.4030] | 48.6819% [48.0416, 49.3221] | 49.0118% [48.4542, 49.5695] |
| R06 | 47.8048% [47.4680, 48.1417] | 49.1564% [48.5171, 49.7956] | 50.0499% [49.4904, 50.6094] |
| R07 | Not completed | 48.2093% [47.5654, 48.8532] | 48.9954% [48.4350, 49.5558] |

### Interpretation and selection

R01's 39.6307% against its optimized early attacker showed substantial exposed
weakness, despite attractive fixed-opponent scores. Subsequent rounds reached
roughly 48%; R05/R06 differences are within their sampling intervals. The
separate [matched Q/R panel](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md)
found R05-R07 similar, and selected **R06** as the documented suffix-training
starting point because its own optimized attack was complete.

That common panel also shows why learning the second decision mattered:
against Q08's fixed optimized attack, R06 scores **48.752%**, but replacing
its second decision with B gives **45.036%**. This is concrete evidence that
the second table helps against that attacker. It does not imply R06 dominates
B or Q08 against every opponent, nor that changing either table preserves
the ranges for which the other was trained. Pure B's B/CALL-menu reference
above uses a different attacker and is not a matched exploitability baseline.
