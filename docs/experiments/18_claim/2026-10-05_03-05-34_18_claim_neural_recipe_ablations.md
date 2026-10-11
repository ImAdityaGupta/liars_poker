# 18-claim: neural recipe ablations (hand features, player roots, exact call averaging)

**Status: complete (6 October 2026).** C, F and P ran to 20,000 iterations; O was stopped at 17,500. [Results](#results-complete-6-october-2026).

## Summary

- **Question 1 (features).** Does it help to give the networks, for each claim, *the probability that it is true given my hand*? This is computed exactly from the rules for any spec.
- **Question 2 (roots).** Player 2 gets about 5× fewer regret records per iteration than player 1. Late in training, player 2's strategy carries a growing share of the exploitability. Does rebalancing roots between the players help, so each gets about the same number of regret records at the **same total traversal work**?
- **Question 3 (call averaging).** Every call in a traversal is scored 0 or 1 from the single sampled opponent hand. Does replacing that with its **exact expectation over the opponent's possible hands**, given everything the opponent did on the way, reduce noise enough to matter? It is unbiased, but it costs extra network queries.
- **Design.**
  - Four **fully neural** arms (neural regrets, network averaging), identical except for the change being tested.
  - Averaged with the online average network and **O4 averaging**, as the 30-claim runs are. Each arm is a direct test of what would go into the next 30-claim run.
  - Every O4 policy is scored by exact exploitability, split by seat.
- **Why at 18 claims.** Exact evaluation resolves effects of about 15%, and shows which seat they come from. Whatever wins goes into the next 24-hour 30-claim run.

## Background

**Hand features.** The networks now see the hand as rank counts plus one bit per claim in the history. They have to learn from data how likely each claim is given the hand. That is a fixed function of the rules, and a network only learns it well where it has seen enough samples. At 30 claims, at most a few percent of information sets are ever visited, so generalisation is the bottleneck. Supplying the function directly should help most at rarely visited sets, which is where best responses attack. The [distillation](2026-10-02_13-54-40_18_claim_regret_table_distillation.md) verdict points the same way: rarely visited sets were poorly fitted under every objective.

**The player asymmetry.** Under external sampling, the learner expands all of its own actions. Player 1's first move has the widest choice, so player 1's traversal trees are larger. In Part B's tabular runs, per iteration:

| Run | Regret records, player 1 / player 2 | Distinct sets, player 1 / player 2 |
| --- | ---: | ---: |
| K=1,024 | 19,456 / 3,416 (5.7×) | 5,975 / 830 |
| K=8,192 | 145,572 / 29,344 (5.0×) | 17,751 / 2,337 |
| Ramp at K=7,680 | 156,268 / 27,881 (5.6×) | 20,011 / 2,312 |

At 18 claims the game value is known (v* ≈ 0.5373), so exploitability splits exactly by seat. The share due to **player 2's strategy** grows late in training:
- 48% → 61% for the 8M tabular ramp;
- 44% → 51% for neural N (4k → 24k iterations, [N/T](2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md#exploitability-by-seat-v--05373));
- 39% → 65% for the CPU neural run, whose late rise was entirely player 2 ([30-claim first run, per-seat follow-up](../30_claim/2026-10-03_05-12-43_30_claim_first_run.md)).

**How a regret target is built, and where calls come in.** Take player 1 as the traverser, with one sampled deal:
- **At player 1's decisions,** every legal action is expanded.
- **At player 2's decisions,** one action is sampled from player 2's current policy *given its actual hand*.
- **Terminals:** if either player calls, the branch ends with value 1 or 0 for player 1, depending on whether the last claim is true for the two sampled hands.
- **Backing up:** values are computed from the deepest level upward.
  - A player-2 node takes the value of its single sampled continuation.
  - A player-1 node I takes v(I) = Σₐ σ(a)·v(a).
  - Each player-1 node writes one regret row: the target is relu(old) + v(a) − v(I).

**A real profile** of 512 roots at iteration 5, traverser player 1:
- the 512 root decisions expand to 9,216 player-2 nodes;
- 2,588 of those continue with a claim, the rest call;
- those 2,588 player-1 decisions expand to 27,574 player-2 nodes, and so on.

Every leaf of that tree is a call, scored as a win or loss from one sampled opponent hand (internally +1 or -1). That is the noise question 3 targets.

## The base setup

**Fully neural, combining the best settings found so far.** For reference:
- the best fully neural 18-claim policy is 0.0029 (neural O4, constant K=4,096);
- the best policy overall is 0.00029 (`ramp8m`: tabular regrets, ramped roots, O4 with an 8M reservoir).

No fully neural run has yet used ramped roots or an 8M reservoir, so **arm C also measures how much of that 10× gap those two close** with a regret network.

| Component | Setting |
| --- | --- |
| Regret network | Bootstrapped (N arm of [N/T](2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md)), 512×512, 24 Adam steps, batch 1,024, `1e-3`, 1,000,000-row buffer |
| Targets | Cumulative conditional regret, aggregate then clip, plain masked MSE |
| Sampling | GPU batched traversal, full traverser expansion. **K ramps with iteration**, linearly from 512 to 16,384 over 20,000 iterations, rounded to 64. Ramping by iteration rather than by time gives all arms identical schedules, so they compare at equal iterations. |
| Online average network | 256×256, six steps per iteration, batch 1,024, trained on the strategy reservoir |
| Strategy reservoir | **8,000,000 records per player** (Algorithm R), linear iteration weights. That is the [Part B O4 follow-up](2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)'s best setting; 2M flattened late. |
| O4 averaging | At each snapshot, warm from the online network: 5,000 steps per player, batch 16,384, cosine `1e-3` → `1e-5`, weighted cross-entropy on the reservoir. This is the averaged policy we score. |
| Seed, length | 17; **20,000 iterations** per arm |

## Arms

| Arm | Change from the base | Cost per iteration against C |
| --- | --- | --- |
| **C** | none (control) | 1× |
| **F** | **Claim-probability features** (below) in the input of **both** the regret network and the average network (online and O4), as they would be at 30 claims | About 1× (slightly larger input) |
| **P** | Roots rebalanced: player 1 traverses **0.6K** roots and player 2 **3K** per iteration (K is the scheduled roots per player) | **Equal total regret records** to C (0.6 × 5 + 3 × 1 = 6 = 5 + 1). Time could differ by ±30%. |
| **O** | **Exact call averaging** (below) at every call in the traversal | Traversal about 1.7×, iteration about 1.5× (see Expected cost) |

**Features (arm F).** For a hand h (rank counts) and each claim c, let p_c(h) be the probability that c is true over both hands, averaged over the opponent's hand under the deal distribution given h. Blockers are included, exactly as the evaluator's deal adjustments do it. This needs only the truth tables, which exist for every spec. The input becomes:
- rank counts (4);
- history bits (18);
- **p_c(h) for all 18 claims;**
- **p_last(h):** the probability that the *last* claim is true, 0 at the start. This is the vector entry picked out by the history. It is given explicitly because a small MLP finds "look up the entry matching the last set bit" hard.

That is 41 inputs instead of 22. The table is one 10 × 18 array (hand types × claims), precomputed once.

**Root rebalancing (arm P).** The ratio comes from the 5–5.7× record imbalance above. It is chosen to equalise the two players' regret records at the same total work. Player 1 gives up about 40% of its data, so the arm tests whether player 2's gain is worth player 1's loss.

**P also changes the strategy records.** Strategy records are written at the non-traverser's decisions:
- player 1's records come from player 2's traversals, so under P they rise about 3×;
- player 2's records come from player 1's traversals, so they fall to about 0.6×.

The reservoirs are per player, at a fixed 8M each, and Algorithm R keeps each one a uniform sample of everything that player's reservoir has seen. So P changes how many records pass through each reservoir and how fresh its contents are, **not what they represent**. Log records seen per player, and check that player 2's reservoir still turns over (seen ≫ 8M) by the end.

**Exact call averaging (arm O).** The traversal is unchanged: same deals, and opponent actions still sampled from the opponent's actual hand. Only the value at each call changes.

- Carry along each branch a weight for every possible opponent hand h′ (10 at 18 claims):
  - start from w(h′) = P(h′ | traverser's hand), with blockers;
  - at every opponent decision on the branch, multiply by σ_opp(a_taken | h′, history), the probability that hand h′ would have taken the action actually taken.
- At a call on claim c, the value becomes Σ_h′ w(h′)·[c's outcome for the traverser with h′] / Σ_h′ w(h′), in place of the 0/1 outcome for the sampled hand.

This is the exact expected outcome given the traverser's hand and the opponent's actions on that branch. Its expectation is the same as the 0/1 value's, so the regrets stay unbiased; only the opponent-hand part of the noise is removed. Different branches have different opponent actions, so they get different weights. Everything else (regret rows, strategy records, aggregation, fitting) is as in C.

This is the full opponent-hand averaging. A version that also carries a vector over opponent hands while *sampling* opponent actions has the same expectation and nearly the same variance, because the payoff only appears at calls.

**The cost** is the opponent's policy for **all 10 hands** at each opponent node, rather than for the sampled hand only. The profile above has about 56,000 opponent nodes per 512 player-1 roots, and 16,000 per 512 player-2 roots. That becomes 10× as many rows through the regret network's forward pass.

## Measurements

**Snapshot every 500 iterations** (40 per arm, including the final iteration). At each:
- **O4 refit,** then exact exploitability of the O4 average (the main number) and of the online average, both split by seat using v* = 0.5373;
- exact exploitability of the **current policy** (the regret network's regret-matched policy).

**Per iteration, per player:**
- regret records, distinct sets visited and rows per set;
- regret-fit loss;
- strategy records added, and records seen per reservoir.

**Target noise (C and O).** Every 500 iterations, compute the spread of the advantage across repeat visits to the same set within an iteration: the reach-weighted mean of the within-set variance of v(a) − v(I), by visit bin. **That shows directly how much noise call averaging removes.**

**Timing:**
- time per iteration and per O4 refit, measured with each arm running alone for 50 iterations before launch;
- the iteration-time ratios against C are needed to compare O at equal cost (below);
- also measure what an exact-average observer would cost.

**Optional exact-average observer.** If it adds less than about 20% to iteration time, also keep the exact own-reach linear average (the N/T runner's GPU recurrence). It doesn't affect training. It splits any arm difference into "better iterates" and "averaged better or worse by O4". If it costs more, skip it; O4 is the measurement.

## Expected cost (estimate; confirm with the 50-iteration benchmark)

**From N's timing log** at K=4,096 (iteration 12,000, two arms sharing the GPU):
- traversal 0.26 s;
- regret fit 0.10 s;
- about 1.0 s on the exact average, shadow table and diagnostics, none of which these arms have.

**Profile of one traversal** (5 October, VM GPU idle, 512 roots, 512×512 regret network, at iteration 5):
- **player 1:** 21 ms, 17 ms of it in the per-depth forward phases;
- **player 2:** 18 ms, 15 ms of it in the forward phases.

Each depth's forward phase takes about 1.3 ms whether it handles 45 rows or 27,574. **The traversal is launch-bound, not compute-bound.**

**Per arm, running alone:**

| Part | C, F, P | O |
| --- | --- | --- |
| Traversal | Scales with K. The ramp averages K ≈ 8,400, about 0.55 s per iteration on average, rising to about 1 s at K=16,384. | 10× the opponent-node rows. At 512 player-1 roots that is about 560,000 extra rows through a 512×512 network, about 0.3 TFLOP, roughly 20–30 ms on this card. So player-1 traversals roughly double and player-2 traversals rise about 1.4×: **about 1.7× traversal overall.** |
| Regret fit (24 steps), online average (6 steps), reservoir inserts | About 0.15 s per iteration | Same |
| **20,000 iterations** | **About 4 hours** | **About 6 hours** |
| O4 refits | About 20 GPU seconds each × 41, about 15 minutes | Same |

- **At 30 claims, call averaging costs more:** 35 opponent hands instead of 10, and wider trees. Expect a multiple of the 18-claim overhead, not 1.7×. Benchmark it before including it in the 24-hour run.
- **Exact evaluation** runs on CPU at about 25 s per policy. Three policies per snapshot × 41 snapshots × 4 arms is about 3.5 CPU-hours, spread over the evaluation workers.

**Run in two waves, with the strategy reservoirs in CPU memory:** first C, F and O together, then P. The stored F records contain only the 22 raw inputs; the 19 extra features are built when sampled for fitting. Each record occupies 22×4 + 19×4 + 19 + 4 = **187 bytes**. Two full 8M reservoirs therefore occupy **2.79 GiB per arm**, plus model and optimizer state. Four rolling checkpoints and a staged write would leave too little of the VM's current 18 GiB free; three in wave 1 leave several GiB of margin. O4 refits serialize on a GPU lock, and their frozen reservoirs go to `/dev/shm`, not the disk. Final wave-1 policies are saved separately. If free disk is below 10 GiB after wave 1, the supervisor removes its completed rolling checkpoints before starting P. Check the 50-iteration GPU benchmark and staged checkpoint size before launch.
- Compare by iteration, as N/T did, so the shared card doesn't bias anything.

## How to read the results

O4 refits add their own fit-seed noise on top of the run's. So compare arms on the **geometric mean of the last five snapshots** (18,000–20,000 iterations) as well as on the curves. Differences of about 15% are resolvable; smaller ones are unresolved on one seed.

**Arm O costs more per iteration, so judge it twice:**
- at matched iterations: does removing call noise help at all?
- at matched cost: C's curve at 1.5× O's iteration count, using the measured time ratio. Would the same time spent on more iterations or roots have done as well?

| Observation | Meaning |
| --- | --- |
| F below C at matched iterations | Features help. Adopt them at 30 claims (35 hand types × 30 claims, still a tiny table). |
| F equal to C | The networks already learn these probabilities at 18 claims. Still worth one arm at 30 claims, where data per set is far scarcer. |
| P's player-2 share falls and its total is below C's | Rebalance roots at 30 claims, re-measuring the ratio there (about 4× at the end of the first run). |
| P's player-2 share falls, player 1's rises, and the total is equal | The imbalance isn't the bottleneck; data per player trades off evenly. |
| O below C at matched **cost**, and target noise clearly lower | Call averaging pays for itself. Benchmark its 30-claim cost; with only 2.6–4.5 rows per set there, the noise it removes matters more. |
| O below C at matched iterations but not at matched cost | It helps, but more roots buy the same. At 30 claims it may still win, because more roots there mostly reach new sets rather than repeat visits. |
| O equal to C, target noise clearly lower | Opponent-hand noise isn't what limits the regret network at 18 claims |
| C well below 0.0029 (the old fully neural best) | Ramped roots and the 8M reservoir carry over to neural regrets, as the 30-claim recipe assumes |
| Any arm rises late | Compare with the exact-average observer if kept. A rise in O4 but not exact points at the averager, which would bear on the open question of the CPU run's late rise. |

## Implementation notes for Codex

- **Runner:** start from the Part B O4 follow-up runner ([`run_cfr_plus_18_root_o4_followup.py`](../../../scripts/run_cfr_plus_18_root_o4_followup.py)). It already has the online average, per-player 8M reservoirs and O4 refits. Then:
  - swap its tabular regrets for the bootstrapped regret network, using the N/T runner's GPU path ([`run_cfr_plus_18_regret_bootstrap_teacher_forced.py`](../../../scripts/run_cfr_plus_18_regret_bootstrap_teacher_forced.py)) without the shadow table;
  - add an iteration-indexed K schedule, per-player root multipliers, an encoder option and a call-averaging option.
- **Encoder option:** add the features to `InfosetEncoder` behind a flag recorded in the spec metadata or policy payload. Everything that encodes inputs must agree:
  - the GPU traversal's feature builder;
  - the regret fit;
  - the online and O4 average fits, built from stored rank counts at fit time;
  - `current_policy_dense`;
  - `NeuralPolicy` and `NeuralRegretMatchingPolicy`;
  - the batched best-response solver's precomputed hand inputs.

  Compute the 10 × 18 table from the same truth tables and deal adjustments the evaluator uses (`LimitedBestResponse` builds both), and check it against a brute-force enumeration.
- **Per-player roots:** the trainer currently takes one `traversals_per_player`. Arm P needs separate counts per traverser. Record both, and the strategy records added per player, in `training.jsonl`.
- **Call averaging** (in [`neural_cfr_plus_gpu.py`](../../../liars_poker/algo/neural_cfr_plus_gpu.py)):
  - **Weights:** add a `[rows, n_hands]` opponent-hand weight tensor alongside `current_path_probability`. Initialise it from the deal weights given each row's traverser hand, using the evaluator's blocker matrix.
  - **At opponent layers:** evaluate the regret network for every opponent hand at each row (rows × 10, one batched forward), regret-match, and multiply each child row's weights by the probability of the action taken. The sampled hand's own row is the one the current code already computes; use it to sample, as now.
  - **At calls:** replace `_terminal_values` with the weighted mean, over opponent hands, of the claim's truth for the pair (traverser hand, h′), from a precomputed [hand, hand, claim] truth table.
  - **Both kinds of call:**
    - *Traverser calls:* the weights must already include the opponent's last claim, the one being called.
    - *Opponent calls:* the call is itself an opponent action. Multiply by σ_opp(CALL | h′, history) **before** averaging, because the fact that the opponent called says something about its hand. This factor is easy to miss, since a calling row has no child.
  - **Initial weights** are the combinatorial deal weights of each opponent hand type given the traverser's hand: the evaluator's adjustment factors, which include each type's multiplicity. Uniform over hand types is wrong. The search pilot hit exactly this bug in its root deal distribution.
  - **Normalise the weights at each opponent layer** to avoid underflow. The constant cancels.
  - **Use the same regret-network snapshot** for the all-hands queries as for sampling.
  - **Check 1:** on a fixed policy, the mean call value over many traversals matches C's to within noise, and its per-row variance is lower.
  - **Check 2:** with one opponent hand type forced, O reproduces C exactly.
- **GPU memory:** three arms concurrently on the RTX 4060 Ti in wave 1, then P.
  - Per arm on the GPU: a 1M-row regret buffer, the networks and the CUDA context. O4 refits at batch 16,384 add a transient peak, and O adds its 10-hand forward batches.
  - Per arm in CPU memory: two 8M-record reservoirs, 2.79 GiB at capacity. Transfer only sampled online batches (1,024) and O4 batches (16,384) to the GPU.
  - Stagger the arms' snapshot iterations so refits don't coincide.
  - If three arms plus one O4 refit do not fit with margin, reduce concurrency before the full launch.
- **Evaluation:** exact exploitability on CPU workers from saved snapshots, as in Part B. Delete snapshot policies after evaluation, except the final ones.

## Run and inspect

After the GPU benchmark and smoke run, launch with `bash scripts/start_cfr_plus_18_neural_recipe_ablations.sh` in the VM. The launcher prints the run directory and starts a tmux supervisor. That supervisor trains C, F and O, then P, and starts CPU exact-evaluation workers. The experiment dashboard is served on VM port 8775 and forwarded locally to `http://127.0.0.1:18775/` by `scripts/tunnel_vm_dashboards.ps1`; the VM overview on 18765 also discovers the four arms. To pause, create `PAUSE` in the printed run directory. The launcher's output gives the resume command for the same directory. Logs, rolling checkpoints, policies and evaluation numbers remain under that directory.

The live run is `/root/liars_poker/artifacts/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_20261005-051513`. Its tmux session is `neural_recipe_18`.

### Prelaunch checks

All four arms completed a GPU smoke run, including snapshots and O4 fits. F's saved current and O4 policies also loaded in the VM exact evaluator. Isolated 50-iteration GPU benchmarks at K≈512 gave:

| Arm | Seconds/iteration | Peak reserved GPU GiB | Stored input dimensions |
| --- | ---: | ---: | ---: |
| C | 0.150 | 0.54 | 22 |
| F | 0.154 | 0.69 | 22 (41 at fit/inference) |
| O | 0.230 | 0.62 | 22 |
| P | 0.170 | 0.50 | 22 |

The measured strategy-record size is 187 bytes, so two full 8M reservoirs serialize to about 2.79 GiB. The first smoke run exposed a checkpoint bug: CPU tensor slices still shared the full reservoir storage, causing Torch to save 2.8 GiB even with almost no records. The reservoir serializer now clones the used slice. The same one-iteration checkpoint became 8.5 MiB, and free VM disk remained about 18 GiB after the corrected smoke run. These timings describe the beginning of the root ramp; later iterations will cost more.

### O early finish and P handoff (5 October 2026)

At the user's request, O stopped after its full 17,500-iteration snapshot. Its current, online and O4 policies were saved; the summary records `complete_early`. The supervisor removed completed wave-one rolling checkpoints to free disk for P, while retaining the final policies. O's exact-evaluation workers resume from the saved policies, including this final snapshot. C and F completed 20,000 iterations. The supervisor accepted O's early-final snapshot and started P. Comparisons involving O should use matched iterations through 17,500, rather than treating it as a 20,000-iteration arm.

## Results (complete, 6 October 2026)

O4 exploitability (exact, ×10⁻³), with [player-2 strategy / player-1 strategy] using v* = 0.5373. Data: [`cfr_plus_18_neural_recipe_ablations_20261005`](../../data/cfr_plus_18_neural_recipe_ablations_20261005). Figure: [exact reference comparison](../../explainers/claim_exact_reference_comparison.md).

| Iteration | C | F | O | P |
| ---: | --- | --- | --- | --- |
| 2,000 | 9.13 | 9.48 | **6.45** | 8.56 |
| 7,500 | 3.37 [1.35/2.03] | 3.38 | **2.30** [0.96/1.34] | 3.22 |
| 12,500 | 2.53 | 2.39 | 2.14 | **2.02** |
| 16,000 | 2.07 [0.93/1.14] | 1.99 | 2.00 [1.10/0.90] | **1.69** [0.75/0.94] |
| 20,000 (O: 17,500) | 2.40 [1.42/0.98] | **2.05** [1.04/1.02] | 2.01 [1.09/0.91] | 2.35 [1.54/0.81] |
| Best | 2.07 (16k) | 1.92 (18.5k) | 2.00 (16k) | **1.56** (18k) |
| Last five snapshots (geometric mean) | 2.38 [1.36/1.01] | 2.03 [0.99/1.04] | 2.04 [1.11/0.94] | 1.95 [1.10/0.87] |

**By cumulative roots per player** (log-log slope over 10–40M, then 40–130M): C −0.41, then −0.22; O −0.28, then −0.14; P −0.40, then −0.43. The table runs fall at about −0.58 throughout.

**What each arm showed:**
- **O (call averaging)** is the clear early winner: 0.6–0.7× C per iteration up to about 8,000. At 5–10M roots it matches the tables per sample. Then it flattens (−0.14 late), and by 16,000 it is level with C.
  - The [regret-fit probe](2026-10-05_11-20-00_18_claim_regret_fit_probe.md) explains why: at constant `1e-3`, the regret fit's own noise dominates once each update becomes small.
  - With a decaying learning rate, the same recipe keeps improving ([schedules](2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md)).
- **P (rebalanced roots)** keeps the steadiest slope and was best late (1.56 at 18,000, about 0.8× C). But **player 2's late rise was delayed, not prevented**: its contribution went 0.75 (16k) → 1.54 (20k), much as C's did. Player 1 improved slightly throughout, despite 40% fewer regret records.
- **F (claim-probability features)** is about 0.85× C over the last five snapshots, mostly by avoiding part of C's late player-2 rise. Earlier the arms were within noise.
- **C** was best at 2.07 (16k), then rose to 2.40 at 20k, entirely through player 2.

**Cost.** Measured training minutes to the final iteration were 447 (C), 454 (F), 560 (O, to 17,500) and 664 (P). The arms shared the GPU with varying company, so per-iteration times are only roughly comparable. O's call averaging cost about 1.3× per iteration at 18 claims.

**Decisions.**
- **Call averaging:** keep it at 18 claims, combined with a decaying regret learning rate. At 30 claims its current implementation costs about 20× per iteration ([efficiency pilots](2026-10-05_22-00-00_18_and_30_claim_recipe_efficiency_pilots.md)), so it needs a cheaper implementation first.
- **Rebalanced roots:** now being tested with the decay ([combined recipe](2026-10-05_18-00-00_18_claim_combined_neural_recipe.md)).
- **Features:** optional; a small gain.
- **The late player-2 rise** is handled by the learning-rate decay, not by rebalancing alone.
