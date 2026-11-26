# Persistent growing-tree CFR+ on 18 claims

## Question

Follow-up completed: [frontier selection study](2026-11-25_01-00-00_frontier_selection_study.md).
An important refinement is to keep **selection averaging** separate from the
fresh average published for play: historical selection preserves useful coverage.

Can we repeatedly grow a public tree and keep training, retaining useful regrets **and a correctly defined average policy**, instead of repeatedly starting the average over? Can we measure the benefit of growth versus simply doing more updates?

This is a small algorithm and correctness testbed. Success here does not establish that a recipe transfers to the 69-claim game or six-rank 5v5. The user explicitly raised that concern; a larger-game confirmation remains necessary.

## Status and locations

- Existing C2/adaptive equal-edge evaluation paused in memory, with all openings and scores retained. Pause receipt: `artifacts/pbs18_persistent_20261124/pause.json` on VM61054688.
- Testbed: [persistent engine](../../../scripts/pbs18_persistent.py), [runner](../../../scripts/run_pbs18_persistent.py), [tests](../../../tests/test_pbs18_persistent.py).
- Remote study: `/root/liars_poker/artifacts/pbs18_persistent_20261124/main/`; live `status.json`, `events.jsonl`, `results.json`, and one compact resumable checkpoint per arm.
- **Completed.** Eight tests passed on the 5090, including CUDA graph parity and read-only evaluation. The initial five CPU tests also passed locally, with the CUDA test skipped there.
- All finite diagnostic jobs have finished. The old C2/adaptive evaluation remains paused; no long training run was started. Total remote study artifacts are only **36 MiB**, including resumable states.

## Game and scale

Ordinary 18 claims: four ranks, four suits, two cards per player, high card/pair/two pair/trips, without EXACT. Ten rank-count hands per player; chance probabilities include deck compatibility.

| Quantity | Test setting |
|---|---:|
| Starting full two-ply tree | 206 real edges |
| Target grown tree | 5,714 real edges, approximately one uniform four-ply tree |
| Growth stages | 8 |
| CFR+ updates before each growth | 16 |
| Final fixed-tree checkpoints | 64, 256, 1,024 additional updates |
| Maximum expansion depth | 12 plies |
| Complete game for exact evaluation | 524,286 real edges |

Uses the production `MemoryChoiceEngine`: deterministic, alternating CFR+, all private hands and all currently expanded public edges on every update. These are **exact restricted-tree updates**, not sampled traversals. Linear averaging uses each player's own realization reach. CUDA graphs remove repeated Python/kernel dispatch overhead.

## A deliberate simplification: make historical CONTINUE playable

The first diagnostic uses an exactly calculated matrix M for a fixed **uniform legal-action suffix**. At a frontier, the actor chooses CALL or CONTINUE. CONTINUE makes both players use that fixed suffix through the end of the game. The final policy commits to the stored tree and then this completion; it does not run another resolver after the frontier.

This is not the production suffix recipe. Its purpose is to define precisely what every old iteration would have played at a newly expanded decision. Otherwise retaining an old average at formerly virtual leaves can silently invent historical actions.

M is cached once per latest claim and private-hand pair. It is the exact payoff of the fixed suffix, not a fitted equilibrium-value function. Values at a frontier still depend on the supplied hand weights when integrated against M. The runner also supports interpolating M with CALL to study value error later.

### Retaining the average through growth

Existing real-action rows retain their cumulative regrets and weighted action sums. Unchanged frontier nodes retain their two-action regrets and averages.

When an old CALL/M frontier becomes real decisions:

1. Historical virtual CALL mass goes into the real CALL action.
2. Historical CONTINUE mass is distributed using the fixed suffix's actual action probabilities, including its chance of immediately calling.
3. Below that node, each player's cumulative action sums use **only their own** historical realization reach. Opponent probabilities are not multiplied into their average weights.
4. New decisions start with zero regrets. The global averaging counter continues.

The test explicitly materializes every completed historical iterate on a tiny full game, averages those policies independently, and checks equality with the transferred average after several wide and deep expansions. It also checks that a saved checkpoint can continue with identical regrets, frontier accumulators and action sums.

This makes the retained average well defined. It does not prove that retaining historical regrets across changing local games improves convergence, or that exact exploitability must decrease at every growth stage. Those are measured questions.

## Comparisons

One reach-selected expansion schedule is generated by the persistent arm and replayed by all growing arms. Thus they face the **same sequence of trees**.

| Arm | Old real regrets | Unchanged frontier regrets | Average after growth |
|---|---|---|---|
| Persistent | Retain | Retain | Preserve with exact historical completion |
| Reset average | Retain | Retain | Restart |
| Legacy reset | Retain | Restart | Restart, matching the earlier production transfer |
| Fixed final tree | Start from zero | Start from zero | Ordinary average; no growth |

The first two arms must produce identical current iterates; only their reported averages differ. That property is tested independently. The fixed-tree control includes a point with approximately the same total `sum(edges × updates)` as the growing run. Wall-clock training and tree construction are reported separately; edge-update count is a work proxy, not a FLOP count.

## Evaluation

Expand the played policy onto the full 18-claim tree and calculate each player's **unrestricted exact best response**. Report P1 win rate versus its best responder, P2 win rate versus its best responder, and `100% − P1 win% − P2 win%`. No sampled games or confidence intervals are involved.

Also report the restricted CALL/M game's best-response gap. The two gaps can differ substantially: an actual opponent can deviate within the uniform suffix. This comparison prevents a tiny surrogate-game gap from being mistaken for a solved whole game.

## Validation completed

1. Cached suffix matrix equals explicit full suffix evaluation for all private-hand pairs on a tiny game.
2. Persistent average equals the independently averaged, fully completed historical policies, before and after growth.
3. Keeping versus resetting the average leaves current iterates/regrets unchanged.
4. Checkpoint save/load preserves continued training.
5. Exact completed-policy self-play value equals the CALL/M calculation when M is exact.
6. CUDA graph execution and growth agree with eager GPU execution within small float32 tolerances.
7. Scoring and inspection leave all training tensors unchanged, checked on CPU and CUDA.
8. The final tiny whole-game gap agrees under float32 and float64 full-tree evaluation of the same saved policy.

## Results and decisions

### First comparison: retaining the average is correct, but not automatically better

The original four-arm comparison took **27.3 seconds**, including 41 full-game exact scores and checkpoint checks. A full-game score takes approximately **0.12 seconds**. The final 5,714-edge solver runs about **345 updates/second**; eight tree rebuilds/graph captures cost roughly 1–2 seconds total per arm.

After 128 growth updates and 1,024 final updates:

| Arm | Exact whole-game gap | Restricted CALL/M gap |
|---|---:|---:|
| Keep regrets and historical average | 5.2842% | 0.0452% |
| Keep regrets, restart average | 5.2420% | 0.0035% |
| Also restart unchanged frontier regrets | 12.5860% | 0.0045% |
| Cold solve of the same final tree, matched edge-update budget | 2.6050% | 0.0031% |

Two cautions matter. First, all of these policies finish with the deliberately weak uniform suffix. A nearly solved CALL/M approximation can remain exploitable in the actual game. Second, an empty average immediately after reset falls back to uniform rows; those transitional scores are not useful performance comparisons. The follow-up runner records usable averages **before** growth instead.

Independent GPU reruns can make different near-tied expansion choices. A rerun differed at growth stages seven and eight, so a further comparison explicitly replays the saved original schedule. On that fixed schedule the same broad result holds (persistent 5.1462%, reset-average 5.2446%, reset-frontier-regrets 12.5997%, cold final-tree 2.5568%). Small differences in floating-point training can select different behavior in a nearly indifferent restricted game. Exact evaluation removes sampling noise; it does not make separately trained policies identical. There is no evidence here for a consistent advantage of keeping the entire historical average.

The additional uniform-four-ply control, with the same approximately 5,714 edges and uniform completion, reaches **14.4718%** actual gap despite a **0.0067%** restricted gap. This is specific to this small game's continuation approximation; it is not evidence against uniform four-ply in the production 5v5 resolver.

### Resume and keep growing: much more useful than polishing the small tree

Loaded the original persistent checkpoint, including all regrets and averages. Added three cycles, each with four growth stages ×32 updates followed by 512 updates on the enlarged tree. One arm preserves all historical averaging; the other preserves regrets but starts a fresh average after each growth. Both replay the same expansion schedule.

| Expanded edges | Additional updates since reload | Keep historical average: exact gap | Restart average, keep regrets: exact gap |
|---:|---:|---:|---:|
| 5,714 | 0 | 5.2842% | 5.2842% |
| 11,426 | 640 | 2.2598% | 1.1670% |
| 22,854 | 1,280 | 0.8076% | 0.00528% |
| 45,710 | 1,920 | 0.3224% | **0.00204%** |

Both arms together took **28.4 seconds**. Per arm, the extra CFR work took **7.92 seconds**, with about **3.7–4.5 seconds** of tree construction/state transfer/graph capture. The final tree contains 8.72% of the full game's real edges. The rest is still completed by the fixed suffix; the exact best response can attack anywhere in that completion.

The full historical average remains a valid average of fully specified policies. Its disadvantage here is straightforward: it still assigns weight to the much weaker policies from before expansion. Restarting the published averaging window is mathematically well defined too; it simply averages a more recent sequence. Neither choice requires throwing away the accumulated regrets.

**Interpretation clarification:** the 0.3224% versus 0.00204% comparison does not show that persistent regret training converges worse. Both retain regrets and update all expanded decisions. The historical arm has 3,072 total updates, but only the last **512** were on the final 45,710-edge tree. With global linear weights, iterations 1–2,560 still supply **69.45%** of the raw averaging weight; the last 512 supply 30.55%. These are also the weights at the opening; later information sets additionally use own realization reach. The restarted arm reports only the final 512 policies, with local linear weights 1–512, so the comparison changes both the averaging window and its relative weights.

Continuing on the final tree should dilute the older weak policies if the new iterates remain strong. Another 4,096 updates would reduce the pre-final-tree raw weight from69.45% to12.76%. This is not a prediction that the gap follows that exact proportion or decreases monotonically. **The follow-up below now tests this directly**, using one continuing solver and two simultaneous reporting averages. It supports the averaging-lag explanation; persistent training does not require resets to reach a very low gap here.

### Equal-compute controls

| Starting point and extra work | Approx. extra public-edge updates | Exact gap |
|---|---:|---:|
| Keep the small 5,714-edge tree; 1,920 more updates, fresh average | 10.97 million | 5.20190% |
| Same small tree; **8,399** more updates, fresh average | 47.99 million | 5.20165% |
| Resume and grow to 45,710 edges, retaining regrets / fresh averages | 47.99 million | **0.00204%** |
| Start the already known 45,710-edge final tree cold; 1,050 updates | 48.00 million | 0.00760% |

The small-tree plateau is not fixed by many more CFR+ updates. Expanding its decisions is the effective change in this diagnostic. Once the good larger tree is already known, a cold solve also works extremely well. So this establishes a working persistent loop and a value for coverage; it does **not** establish a large warm-start advantage over solving an already selected tree from scratch. The cold control also avoids the cost of discovering that tree.

![Exact exploitability versus compute and continued growth](../../figures/pbs18_persistent_20261125.png)

### Numerical and storage checks

The final saved reset-average policy was evaluated again with full float64 backups:

- Exact gap: **0.0020410457%**.
- P1 win versus its exact best responder: **53.7350721%**.
- P2 win versus its exact best responder: **46.2628869%**.
- Float32/float64 gap difference: **0.0000007042 percentage points**.
- Maximum action-row normalization error: **2.38e-7**.

These seat scores need not individually approach 50%; this is a first-mover-asymmetric game. Their sum approaches 100% at equilibrium.

Best checkpoint: `artifacts/pbs18_persistent_20261124/extend/reset_average.pt`. Historical-average counterpart: `extend/persistent.pt`. Both contain actual regrets, action sums, frontier accumulators, topology, matrix and averaging counter. Checkpoint continuation was tested, not merely policy export.

Raw results saved locally: [initial comparison](../../data/pbs18_persistent_20261125.json), [continued growth](../../data/pbs18_persistent_extension_20261125.json), [fixed-schedule repeat and uniform-four-ply](../../data/pbs18_persistent_frozen_20261125.json), [compute controls](../../data/pbs18_persistent_controls_20261125.json). [Plot generator](../../../scripts/plot_pbs18_persistent.py).

### What I would carry forward

1. **Save and resume regrets, topology and sufficient averaging state.** That infrastructure now works, including replacing a virtual leaf with real decisions.
2. **Keep the choice of published averaging window separate from persistence.** Saving training state does not require permanently giving old weak policies substantial weight.
3. **Use this testbed for focused-update/cache correctness and allocation diagnostics.** A full exact score costs about a tenth of a second. General frozen-subtree caching and focused updates have not been implemented in this study; only the fixed suffix's payoff matrices are cached.
4. **Do not promote this exact numerical recipe to the larger game yet.** The completion is intentionally simple, the game is much smaller, and the test has no nested root gadgets. A larger-game confirmation with the production CALL/M completion is still required.

The immediate implementation question is answered: persistent grow/solve cycles are feasible and fast, and can reach a very low true gap here. The strategic transfer question remains open, as expected.

## Follow-up: cold 512 updates and continued historical averaging

**Completed 25 November, 00:32 UTC.** User requested a 512-update cold solve on the larger tree and the longer fixed-tree averaging comparison. All runs use the exact same saved **45,710-edge topology**, frozen M and uniform completion. No additional tree expansion or data collection.

### Methods

- **Cold:** zero regrets, zero average, uniform initial strategy; 512 updates on the final tree.
- **Continue:** reload the persistent checkpoint at global update 3,072, retaining regrets and its historical average. Continue updating every expanded decision.
- **Fresh reporting average:** an additional accumulator observes that same continuing solver's pre-update strategies, with local linear weights 1, 2, … for the new iterations only. It does not modify the training counter, regrets, current strategy or historical average. It is a cumulative average since this restart, not a sliding last-512 window.

The two continuing-policy columns therefore come from the **same actual training trajectory**. CPU tests independently reconstruct the fresh average's full realization plans and verify unchanged training tensors. GPU tests check eager/CUDA-graph parity. All ten combined persistent/window tests passed.

### Results: exact whole-game gap

| Additional updates on the final tree | Historical average, including all earlier policies | Fresh average of the new iterations |
|---:|---:|---:|
| 0 | 0.322405% | — |
| 128 | 0.273833% | 0.008245% |
| 512 | 0.184979% | 0.002244% |
| 1,024 | 0.120934% | 0.000842% |
| 4,096 | 0.020337% | 0.000161% |
| 16,384 | **0.0002326%** | **approximately 0.000048%** |

The separate **cold 512-update** solve reached **0.022921%** in **2.53 seconds** of CFR+ time. Retaining the existing training state and averaging the next 512 iterations reached 0.002244% in 2.67 seconds: approximately 10.2× lower gap for similar *additional* solve cost. That comparison does not charge the resumed policy again for its earlier 3,072 updates, and the cold control gets the already discovered tree for free.

The 16,384-update continuation took 85.26 seconds of CFR+ time, including the extra averaging accumulator. The entire comparison, setup, evaluations, checkpoint writes and float64 checks took 93.72 seconds.

![Cold solve and two averages of one persistent trajectory](../../figures/pbs18_averaging_continuation_20261125.png)

### Interpretation

1. **The 0.322% historical result was not a convergence barrier.** Without discarding that average, more updates brought it below 0.000233%, substantially better than the earlier 0.00204% result. The user's proposed continuation test was important.
2. **The new-iteration averages also improved.** The fresh reporting average improved from 0.002244% after 512 new updates to about 0.000048% after 16,384. This shows useful progress within the new trajectory, beyond diluting policies from the earlier, smaller trees; it does not establish monotonic improvement of individual CFR iterates.
3. **A cold solve on the good tree is already strong and cheap.** At 0.0229% in 2.53 seconds, solving a known tree is easy here. Discovering good coverage, retaining reusable state, and deciding what average to publish are distinct questions.
4. **Recent averaging helps publish strong policies sooner; resetting is optional here.** A persistent solver can maintain both averages cheaply. These measurements do not justify declaring historical averaging fundamentally worse, or assuming the same learning curves in larger games.

### Precision and saved state

Final historical gap under float64 whole-game evaluation: 0.0002325966%. Final fresh gap after converting to float64 **and renormalizing every action row**: 0.0000481402%. Maximum pre-renormalization row error: 2.38e-7. Thus the small gaps are supported by the numerical checks, with final digits subject to floating-point variation.

Runner: [run_pbs18_average_continuation.py](../../../scripts/run_pbs18_average_continuation.py). [Raw results](../../data/pbs18_averaging_continuation_20261125.json), [plot generator](../../../scripts/plot_pbs18_averaging.py).

Remote directory: `artifacts/pbs18_persistent_20261124/averaging_continuation/`. `cold512.pt` is the cold policy and resumable solver; `continued.pt` retains the complete training state at global update 19,456; `fresh_average.pt` stores the separate new-iteration reporting sums. All work has finished, and C2/adaptive evaluation remains paused.
