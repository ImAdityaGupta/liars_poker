# 69 claims: what the guarded first-response solve actually did

**Evaluation correction (21 October):** this historical explanation retains
the original depth-one scores, but batched lookahead in those evaluations
bypassed the saved P1 response tables. They are invalid as policy-strength
evidence. The [corrected 64 × 16,384-game comparison](2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md)
finds P01 at 44.6756% P1 wins against its own fresh depth-one responder,
below P22+B at 45.9225%. The construction and finite-menu audit below still
describe the saved solve.

**20 October 2026, RTX 5090, Vast instance 55757575.** This note explains the first *valid* iteration of the P22 plus one response experiment. The v2 run continues at `artifacts/cfr69_guarded_first_response_v2_20261020/` on the VM. At the user's request it was resumed without a time deadline at 13:41 UTC, retaining completed response policies and value columns. Its [live dashboard](http://127.0.0.1:18785/) is available through the local SSH tunnel. The experiment [plan](2026-10-20_05-00-27_69_claim_p22_first_response_resolve_plan.md) has the broader motivation.

## The policy we changed

In a complete game, P1 opens with **P22**. If P2's first action is a raise, the public history is the pair `(c,r)` of P1's opening claim and P2's higher claim. P1 then makes one response, either `CALL` or a higher claim. At 100 selected `(c,r)` histories, that response is a saved table indexed by P1's own hand. At every other first-response history, and at every later P1 decision, P1 uses the frozen neural blueprint **B**. There is no repeated resolver at test time in this run. The saved response tables define a complete, cheap-to-play policy.

The 100 roots were selected *before* solving, balancing game reach against B, J, and the initial depth-one responder R0. They cover 73.79%, 69.50%, and 63.44% of games against those respective P2 policies, while accounting for 10.47% of the raised-leaf/hand-pair entries in all 2,346 first-response roots. Those are source-policy coverage figures, not coverage guarantees against a newly adapted P2.

## What is in one local solve

At a fixed public root `(c,r)`, the solver considers every legal P1 response `a` and all 126 possible private hands in each seat, with impossible ordered deals weighted zero. For each response and hand pair it needs a P1 payoff under each P2 continuation option:

`V[a,h1,h2,m] = expected final P1 payoff if P1 responds a, then P1 uses B and P2 uses option m.`

The initial option menu is **B, J, always call, and R0**. R0 is the frozen depth-one P2 responder built against the original P22+B policy. It is a *full continuation option*: it can replan at later P2 decisions, not just at the first leaf action. `CALL` by P1 at this root is already terminal, so its payoff is calculated exactly. The synthetic always-call option is also calculated exactly. For the other nonterminal continuations, we enumerate the supported hand pairs and legal raises, then use eight seeded continuation rollouts per entry. These are local value tables, rather than one whole-game neural value predictor.

P2 chooses a menu option separately after observing P1's response `a` and knowing its own hand `h2`. It cannot see `h1`. This matters: allowing a choice per `(a,h1,h2)` would give P2 information it does not have and solve the wrong game.

The root chance weight is proportional to `deal(h1,h2) × P22(c | h1)`. It includes P1's opening reach and card blockers. It excludes P2's own probability of choosing raise `r`, because the root gadget must protect this P2 information set even when the current P2 policy rarely takes that raise. This is separate from the *actual* game frequency of the root.

## The guard and “mean guard entry”

Before entering the local response game, the **virtual P2 in the solver** chooses either:

1. **Enter:** face P1's newly resolved response and then choose a continuation option after seeing P1's action; or
2. **Opt out:** take a reference payoff computed against the original B response at that root.

The reference is P2's best payoff against B *within the same finite menu and estimated value table*, conditional on each P2 hand. Since P2 observes P1's response before choosing a continuation, the reference minimizes P1's menu payoff separately for each P1 action and P2 hand, after averaging over hidden P1 hands. This gadget gives P2 a way to claim at least its baseline menu value. In an exact, fully evaluated zero-sum gadget, a solved P1 policy that does not let P2 exceed that reference would be safe relative to that reference.

We run **500 CFR+ iterations** for each root on the GPU. The strategic variables are P1's action probabilities for each P1 hand, P2's enter/opt-out probability for each P2 hand, and P2's continuation-option probabilities for each `(a,h2)`. The returned P1 policy is the iteration-weighted average strategy. The active solver uses float32 GPU tensors; a separate earlier speed *prototype* compared CPU and float64 GPU arithmetic, so its timings and precision should not be mistaken for the active run's settings.

“Mean guard entry” is the average of the solver's virtual P2 **enter** probability across P2 hands and the 100 roots. In v2 iteration 1 it is **0.000465**, or **0.0465%**. This is *not* the fraction of real games entering a resolver: every selected-root game uses the saved P1 response table, and real P2 has no opt-out button. Nor is it weighted by how often roots occur in games. A low enter rate can arise because the new P1 response makes entering less attractive than the baseline payoff. It is not a reason to discard the P1 policy, and it is not by itself proof of safety.

As a check on the saved finite-menu game, we recomputed P2's best entering payoff against the *saved P1 rows* and compared it with the outside value at all 12,600 root/P2-hand information sets. 189 gaps exceeded `1e-5` P2 payoff units; the largest was **0.000843**. The mean signed entering-minus-outside gap, weighted by the root's counterfactual P1-opening and deal mass, was **−0.0527** payoff units. Thus the saved policies nearly respect the *estimated finite-menu* guard, while often making entering substantially worse for P2. This audit does not include omitted P2 strategies, continuation-value estimation error, or the rest of the game.

## How 52.16% was measured

After saving the 100 response tables, we build a **fresh P2 depth-one responder to the complete modified P1 policy**. Its P1 policy provider returns P22 at the opening, a saved row at one of the 100 first-response roots, and B everywhere else. It recomputes P1 ranges using those rows; it does not reuse R0's ranges or assume that P1 still responds with B. It considers every legal P2 first raise, including roots outside the panel, where P1 correctly falls back to B.

At each P2 information set, this responder evaluates legal actions using its limited one-step lookahead and P1's actual policy probabilities. During a *played* game it chooses again at later P2 information sets. We then run **eight replicates of 512 complete games**, or 4,096 sampled deals per policy, against that policy-specific responder. The baseline and candidate use the same deal and random-number seeds. Terminal calls are integrated analytically in the rollout, reducing noise, while continuing claims follow sampled action draws. With P1 payoff `u1` equal to +1 for a win and −1 for a loss, reported P2 win rate is `(1 − mean(u1))/2`.

| P1 policy | P2 opponent | P2 win rate | P1 win rate | Found P2 excess over 50% |
| --- | --- | ---: | ---: | ---: |
| P22 then B | Fresh depth-one responder R0 | **53.937%** | 46.063% | 3.937 percentage points |
| P22, v2 saved first response at 100 roots, then B | Fresh depth-one responder R1 | **52.163%** | 47.837% | 2.163 percentage points |

The paired P1 improvement is **1.774 percentage points**. All eight 512-game replicate differences favored v2. A simple paired Student-*t* interval across those eight replicate means is about **+1.49 to +2.05 percentage points**; it describes game-sampling uncertainty for this measurement, not uncertainty about the quality of the limited responder or the leaf-value model. The saved response distribution differs from B by mean total-variation distance **0.3306** over the 100 roots and 126 P1 hands per root. That mean is unweighted by real-game reach; it does not mean that one third of played actions changed.

The score is plausible because we alter a consequential early response at roots covering much of play under the original opponents, while retaining P22's opening and B's later play. It is also a much larger movement than the paired game-sampling error in this particular test. We have not yet isolated which response changes drive the gain, or measured v2 against J, deeper responders, or an exact best response.

### Why this is an *approximate responder evaluation*

The 52.163% is the observed win rate of **one constructed P2 policy** against v2 P1, estimated from sampled whole games. The responder has depth-one lookahead and replans as it plays; it is not an exact best response over the full 69-claim game. Another P2 policy may win more, especially outside the initial continuation menu or at off-panel roots. The number called “depth-one discovered exploitability” in the dashboard is simply this responder's P2 win rate minus 50%; it is **not exact Nash exploitability**. The sampled game score has Monte Carlo error, and the solver itself uses eight-rollout continuation estimates. The finite-menu audit and whole-game responder answer complementary questions, but neither establishes formal safety against every P2 strategy.

## Why the run became affordable

- **Solve a balanced 100-root panel.** It captures substantial play mass at about a tenth of the exhaustive raised-leaf row count. Every other root has an explicit B response, so the fresh responder can still inspect all legal first raises.
- **Reuse frozen continuation columns.** B, J, and R0 columns are built once. The v2 restart reused about 1.5 GiB of those valid columns and R0 choice-cache data. Later meta iterations generate only the column for the newly discovered responder; they do not recompute all old continuations.
- **Batch the actual work.** Leaf traversal batches up to 32,768 hand-pair rows through GPU inference and groups depth-one responder queries across up to 32 public histories. An earlier test found a 128-history group substantially slower and more memory hungry. Calls at later nodes are integrated into expected payoff; random draws are used for continuing claims.
- **Persist responder choices.** A frozen responder's `(public history, P2 hand) → action` choices are cached with a source-policy hash, then reused across hand pairs, rollout replicates, and runs. In the separate 131,072-row timing pilot, a same-draw pass dropped from 11.76 seconds cold to 0.69 seconds after loading the choice cache. New random draws still encounter unseen histories.
- **Make the local solve cheap.** The whole root's P1/P2 CFR+ tensors are on the 5090, with 500 iterations per root. The expensive part is generating continuation values for a *new* responder option, not the arithmetic of a four- or five-option shallow game.

These are **offline** costs paid to create saved response tables and continuation options. Current gameplay requires a table lookup at the selected first-response root. The ongoing collection of R1 values is the expensive step before the next meta iteration.

### Why v2 iteration 1 appeared much faster than iteration 2

The v2 restart copied approximately **1.5 GiB of already computed B/J/R0 columns and R0 choice caches** from the prior run. It therefore had to load them, run the 100 shallow GPU solves, build a fresh whole-game depth-one responder, and score 4,096 games. Its first result appeared about two minutes after restart. The prior run had already paid the hours-long cost of producing those initial continuation values; that work is part of the experiment even though it is absent from v2's wall-clock timer.

After iteration 1, the new P1 response changes P1's ranges. The fresh R1 responder is therefore a genuinely new P2 continuation policy: the R0 choices and R0 payoff column cannot stand in for it. Before **iteration 2 can solve**, the worker must roll out R1 after every supported hand pair and legal P1 raise at each of the 100 roots, with eight continuation draws per entry. It can still reuse B/J/R0 columns, but R1's own choices and payoff column start cold and are the dominant cost. The dashboard calls this phase `collecting_new_responder_column` and still displays `meta_iteration: 1`; **iteration 2 has not been scored yet**. The root counter is updated only periodically, while the recent leaf events show progress within the current root.

### Confidence intervals on the dashboard

The run had already saved a 95% game-sampling interval for each fresh responder score, but the original dashboard showed only point estimates. It now displays the interval beside both P2 win rate and “discovered exploitability.” The raw artifact key `d1_exploitability_ci95` was misleadingly named: its stored numbers are **P2 win-rate bounds**. The dashboard converts them to discovered-exploitability bounds by subtracting 50 percentage points. For the current scores:

| P1 policy | P2 win rate, individual 95% CI | Depth-one discovered exploitability, individual 95% CI |
| --- | ---: | ---: |
| P22+B | 53.94% [52.81%, 55.06%] | 3.94 pp [2.81, 5.06] pp |
| P22+v2 first response+B | 52.16% [50.99%, 53.34%] | 2.16 pp [0.99, 3.34] pp |

The run computes these *individual* intervals as `1.96 ×` the standard error across eight replicate means, converted from P1 payoff to P2 win rate. They overlap, but that is not the interval for the **paired difference**: matching deal/random seeds remove much shared game noise. The paired P1 gain interval is approximately **[1.49, 2.05] percentage points** using a Student-*t* interval across the eight replicate differences. All of these intervals quantify game-sampling noise conditional on the constructed responders. They do not make the depth-one responder an exact best response or cover the uncertainty in Monte Carlo leaf values and finite-menu choice.

### Unbounded run and higher precision rescore, 20 October 13:44 UTC

The 4,096-game figures above are retained as the original first-pass measurement. The worker was resumed from the **saved P1 policy and completed R1 value columns**, without a deadline, and separately rescored the baseline and iteration-1 policy using **16 × 8,192 = 131,072 whole games per policy**. The leaf tables were not regenerated: they still use eight continuation rollouts per entry. This larger sample changes the *evaluation precision*, not the solved P1 policy.

| P1 policy | P2 win rate, 95% game-sampling CI | Discovered depth-one excess over 50% |
| --- | ---: | ---: |
| P22+B | **53.811%** [53.549%, 54.073%] | 3.811 pp [3.549, 4.073] pp |
| P22+v2 first response+B | **52.027%** [51.748%, 52.307%] | 2.027 pp [1.748, 2.307] pp |

The paired P1 gain is **1.784 percentage points**, with an approximate 95% Student-*t* interval **[1.652, 1.915] pp** across 16 paired replicate means; all 16 favor v2. The dashboard displays the individual intervals and evaluation game count. It replaces the former time-remaining card with evaluation games because the worker now runs indefinitely. It is currently completing the new R1 continuation column before solving iteration 2. The interval still excludes uncertainty from the depth-one responder approximation and the Monte Carlo leaf values.

## Two corrections and what to trust

1. The first run applied an extra 5% “guard entry support” threshold and replaced every one of the 12,600 solved P1 hand rows with B. Iterations 1 and 2 were therefore exactly P22+B, both scoring 53.937% P2 wins. This threshold was conceptually wrong; the virtual P2's opt-out action can itself signal that entering the new policy is unattractive.
2. The next run removed that fallback and scored **52.211%** P2 wins, but an audit found that its synthetic **always-call** continuation had reversed the terminal payoff sign after a *new P1 raise*. The game evaluator used the correct real payoff; nevertheless, the solver had optimized against a wrong menu column and wrong outside values. That policy and its score are preserved for diagnosis, **not** as the intended guarded result.

The **v2** run corrects both errors. Its first valid iteration is the **52.163%** result above. The implementation is [the guarded runner](../../../scripts/run_cfr69_guarded_first_response.py); the read-only finite-menu check is [the guard audit](../../../scripts/audit_cfr69_guarded_values.py). The VM and v2 worker remain running. Subsequent meta iterations may improve or worsen this first result, because each adds a fresh responder to the menu and resolves again.
