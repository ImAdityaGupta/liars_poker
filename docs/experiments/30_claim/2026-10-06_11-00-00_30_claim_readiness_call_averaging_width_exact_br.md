# 30 claims: readiness for the next run (call averaging, machine use and width, exact exploitability)

**Status: proposal with a short trained-checkpoint traversal profile (6 October 2026).** The width and exact-BR experiments have not run. This note covers three things to settle before the next long 30-claim run:
1. what to do about exact call averaging, which costs about 20× per iteration at 30 claims;
2. how to use the VM efficiently, and how wide the regret network needs to be;
3. how to measure exploitability once policies get well below the precise depth-2 screen's resolution.

**Decision so far:** the next 30-claim run goes **without call averaging**. An 18-claim arm, **C_inverse_P**, tests whether that costs anything once the decay and rebalanced roots are in place.

## 1. Call averaging

### Why it costs 20× at 30 claims

Call averaging scores each call by its expectation over the opponent's possible hands. That needs the opponent's posterior over hands. The posterior is updated at every opponent decision on every row, which requires the opponent's probability of the action it actually took **for every hand it could hold**. `_opponent_action_likelihoods` (`liars_poker/algo/neural_cfr_plus_gpu.py`) runs the regret network once per hand type: 10 at 18 claims, 35 at 30 claims.

In the [efficiency pilot](../18_claim/2026-10-05_22-00-00_18_and_30_claim_recipe_efficiency_pilots.md) (512 roots per player, from scratch), an iteration took 18.1 s with call averaging against 0.92 s without:
- **Rows.** A CPU count of the same traversal finds about 0.8–1.1M opponent rows per iteration, so about 35M forward passes of the 2048-wide network at 35 hand types.
- **Arithmetic.** At about 8.7 MFLOP per pass, that is about 3 × 10¹⁴ FLOP. Over the 17 s of traversal, that is roughly 19 TFLOP/s, close to what the RTX 4060 Ti can do.
- **Implication.** The cost is arithmetic, not overhead. Kernel fusion, CUDA graphs or bigger batches cannot remove it; only fewer queries can.

### Deduplicating histories: rejected

The posterior depends only on the public history, so rows that share a history could share one query. A CPU count of repeated histories at opponent nodes, with untrained networks and 512 roots:

| Spec | Opponent rows per iteration | Unique histories | Rows per unique history |
| --- | ---: | ---: | ---: |
| 18 claims | 120k–144k | 35k–38k | 3.4–3.8 |
| 30 claims | 0.81M–1.09M | 0.54M–0.72M | **1.5** |

The traversing player expands every action and the opponent's moves are sampled, so histories diverge within a few claims. The gain shrinks as the game grows: 1.5× at 30 claims, and less at larger specs. **It does not scale, so we are not pursuing it.**

### What we do instead

**Go without call averaging for now.** At 18 claims, call averaging's gain was 0.6–0.7× per iteration early and faded late; on its own (arm O) it flattened from about 12,000 iterations. At 30 claims, even at 2–3× the cost of a plain iteration it would need a clear per-iteration gain, and at 20× it cannot pay for itself.

**Measure what dropping it costs, at 18 claims: arm C_inverse_P.**
- **Recipe:** identical to the running combined arm O_inverse_P, except calls are scored 0/1 from the sampled opponent hand. That means:
  - regret learning rate `max(1e-4, 1e-3 × min(1, 1000/t))`, with Adam state kept;
  - rebalanced roots (player 1 at 0.6K, player 2 at 3K);
  - traversal batch 2,048, seed 17, 20,000 iterations;
  - everything else as in the [combined recipe](../18_claim/2026-10-05_18-00-00_18_claim_combined_neural_recipe.md).
- **Runner:** add `C_inverse_P` to `scripts/run_cfr_plus_18_neural_recipe_ablations.py` (no call averaging, inverse decay, rebalanced roots). Codex launches it with the existing supervisor and queue tools.
- **When:** preferably after O_inverse_P finishes, so the two have comparable timings. If it runs alongside, compare by iteration and by cumulative roots, and take timing from solo measurements.
- **Measured:** as for the combined arm. Every 500 iterations, record:
  - O4, online and current policies, scored with exact exploitability split by seat;
  - regret and strategy records per player;
  - measured training minutes.
- **Primary comparison:** the full O4 curve against O_inverse_P, per iteration and at matched training minutes, by seat. C_inverse_P should be about 1.3–1.5× cheaper per iteration at 18 claims.

**Interpretation:**
- **C_inverse_P within about 1.15× of O_inverse_P late (last five snapshots), at matched minutes:** call averaging adds little once the decay and rebalanced roots are in place. Drop it for good.
- **Clearly worse, especially in the late slope:** sampled-call noise still limits the recipe. Then look for cheaper forms whose cost does not grow with the number of hands:
  - **sampled hands:** score each call over a few hands (the real one plus a few drawn from the prior, weighted by likelihood). This is slightly biased; check it against exact O at 18 claims.
  - **an all-hands output head:** the network takes the history and outputs regrets for every hand, so one query per history covers all hands. This is a larger change, and would also make the exact best response and search cheaper.
- **Caveat:** at 30 claims each set gets fewer visits (2.6–4.5 rows per set), so sampled-call noise may matter more there than at 18 claims. A clear 18-claim loss is decisive; a small one is not.

## 2. Using the machine, and network width

### What the VM has (read-only check, 6 October, during the combined run)

| Resource | Size | In use |
| --- | --- | --- |
| GPU | RTX 4060 Ti, 16 GB | 70–99% busy, 1.1 GB used |
| CPU | about 123 cores (container quota) | trainer about one core; load average 1.2–1.5 |
| RAM | 125 GB | 11 GB used, 113 GB available |
| Disk | 50 GB | 38 GB used, **13 GB free** |

The GPU is the training bottleneck. **About 120 CPU cores sit idle almost all the time.** Disk is the tightest limit.

### Where the 30-claim time goes

Even without call averaging, the pilot's traversal (about 1M opponent rows in 0.74 s) runs at roughly 13 TFLOP/s by the same count. That means **the 2048-wide regret network's forward passes are most of the cost.** Cost per query scales with width squared, so a 1024-wide network is about 4× cheaper and a 512-wide network about 16× cheaper. That is the largest efficiency lever available.

The first run's width result does not settle the question. W512 stalled at about 0.025 and W2048 reached about 0.019. But both ran at a constant `1e-3`, the setting in which the 18-claim runs stalled from fitting noise. Part of that gap may be learning rate, not capacity.

### Trained W2048 traversal profile (6 October)

Loaded the final 1,440-minute W2048 checkpoint and profiled one batch per traverser, without saving trainer state. This is the **no-call-averaging, full-action-expansion** path. The built-in depth profile times the regret-network forward passes separately from other traversal work. Data: [`traversal_profile_batch*.json`](../../data/recipe_efficiency_pilot_20261005/); runner: [`profile_cfr_plus_30_traversal.py`](../../../scripts/profile_cfr_plus_30_traversal.py).

| Batch | Player-1 traversal ms/root | Player-2 traversal ms/root | Peak reserved VRAM |
| ---: | ---: | ---: | ---: |
| 256 | 0.512 | 0.157 | 5.3 GiB |
| 512 | 0.513 | 0.145 | 8.8 GiB |
| 1,024 | 0.494 | 0.125 | 14.0 GiB |

At batch 512, the regret network itself took **0.236 s of 0.259 s** for player 1 and **0.057 s of 0.074 s** for player 2, excluding record insertion. Inference is about 88% of this sampled traversal time; forward passes, not backup, are the bottleneck. Player 1 produced about four times as many inference rows per root as player 2. Batches of 1,024 saved only about 8% per pair of roots against 256, while leaving about 2 GiB VRAM headroom on this 16 GiB card. A single batch at each size is not a robust full-iteration benchmark, and the checkpoint used GPU-resident strategy replay; repeat under the next run's memory configuration before changing its batch size.

This makes a wider **regret** network expensive in precisely the hot path, despite fitting taking little time. A wider **O4 average** network does not enter traversal and should be tested separately. First profile network width and architecture on matched inference inputs, then use a paired learning run to judge policy quality per hour. Bigger batches alone are unlikely to unlock a large speedup.

### Tests

**A. Profile a trained checkpoint (Codex, under an hour of GPU time).** The only 30-claim timings we have are from scratch at 512 roots, where games are long and near-uniform.
- Using the first run's W2048 checkpoint, time one iteration at K = 4,096 and 16,384, split into:
  - traversal forward passes and backup;
  - the regret fit and the strategy fit;
  - reservoir insertion;
  - O4 refit time per snapshot.
- Also record opponent and traverser rows per root, and peak GPU memory.
- Repeat the traversal timing with 1024- and 512-wide regret networks on the same roots (untrained weights are fine for timing).

**B. Width distillation probe (one to two GPU hours).** Can a narrower network represent what W2048 learned?
- From the W2048 checkpoint, generate histories from one traversal at K = 16,384 with W2048's current policy, per player. Hold out 20%.
- **Teacher targets:** W2048's regret outputs.
- **Students:** fresh 512-, 1024- and 2048-wide networks, each fitted to convergence (for example 20,000 steps, batch 16,384, cosine learning rate). The fresh 2048 student is the reference for what a fit can reach.
- **Also:** fit each width to the checkpoint's regret buffer itself, and compare held-out loss.
- **Measured on held-out rows:** visit-weighted total variation between the student's and teacher's regret-matched policies, and relative error. Reported per player and by claim depth.
- **Pass:** the 1024 student's held-out policy distance is within about 1.25× that of the fresh 2048 student. This tests representation, not training dynamics. A pass justifies (C); a fail keeps W2048.
- **Keep the W2048 checkpoint** until this is done. It was on the list of deletion candidates.

**C. If B passes: a paired 30-claim pilot.** W1024 against W2048, both with the decay and rebalanced roots and without call averaging, for a matched number of measured minutes (several hours each). Run **one arm at a time.** At this width the GPU is saturated, so concurrent arms only split it. Score with the exact best response from section 3 if it is ready, otherwise the precise depth-2 screen.

### Other settings for the next run

- **Average network:** fold the [C\* test](../18_claim/2026-10-05_05-00-00_18_claim_average_network_width_and_features.md) into the 30-claim run as shadow averagers: 512 and 1024 wide, with and without claim features. They share the traversal and cost a few percent each.
- **Regret-fit batch:** at 30 claims the fit is small next to the traversal, so batch 4,096 is nearly free. The [probe](../18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md) found it helps at `1e-3` and adds little at low learning rates.
- **Reservoirs:** RAM is not the limit. Packed records take about 75 bytes each, so 100M records per player is about 15 GB. Disk is the limit: keep one rolling full checkpoint, and keep reservoirs out of the snapshot policies.
- **Learning-rate schedule:** a schedule set in iterations does not carry over from 18 claims. Use the [adaptive controller](../18_claim/2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md), or set the decay from n and m measured early in the run. Either way, log n, m and e every iteration.
- **Root rebalancing:** recheck the player-1 to player-2 regret-record ratio at 30 claims before reusing 0.6K and 3K.
- **Idle CPU cores:** use them for evaluation (section 3) and for CPU-only 18-claim probes, without touching training.

## 3. Exact exploitability at 30 claims

### Why

The precise depth-2 screen has about ±0.005 uncertainty, gives only a lower bound, and misses an unknown share of the exploitability at 30 claims; depth 3 matched depth 2 under the current leaf rule. It can separate policies near 0.02. If the new recipe moves 30-claim policies toward 0.002–0.005, as it did at 18 claims, the screen will no longer resolve them.

### Feasibility

- **The tree is small enough to walk.** Claims strictly increase, so the public tree contains every subset of the 30 claims: 2³⁰ ≈ 1.07 billion histories. With 35 hand types, a best response for both seats needs the evaluated policy at every history for all 35 hands, once. That is about 3.8 × 10¹⁰ queries.
- **Arithmetic.** The O4 average network is 512 wide, about 0.6 MFLOP per query, so about 2 × 10¹⁶ FLOP in total. That is **on the order of an hour on the GPU, or a few hours on the idle CPU cores**, before pruning. Benchmark both.
- **It must be streamed.** A full policy table would be about 1 TB, so walk the tree depth-first:
  - pass down the opponent's reach for each opponent hand (35 values);
  - pass back up the best responder's value for each of its hands (35 values);
  - at calls, combine the two with the 35 × 35 joint deal weights (prior times card-removal adjustment) and the truth of the claim.
  - At the best responder's nodes, take the maximum over actions for each hand; at the opponent's nodes, sum.
- **Chunking.** A history whose last claim is c has 2^(29−c) descendants. Split subtrees by prefix until each holds at most about 2²⁴ histories. Process each chunk level by level in large batches; at 35 floats per history, a 2²⁴ chunk needs about 2.3 GB.
- **Pruning with a certificate.** Skip a subtree when the joint deal mass entering it, Σ over pairs (i, j) of w(i,j) × r(j), is below ε. Payoffs are win probabilities in [0, 1], so a skipped subtree changes the result by at most that mass. Report exploitability as an interval [value with skipped subtrees scored 0, value with them scored at their mass]. The average policy concentrates its claims, so pruning should remove most of the tree. Measure how much.
- **Same definition as at 18 claims:** p_first + p_second − 1, split by seat, with the policy queried through the same wrapper the precise screen uses.

### Steps

1. **Prototype and validate at 18 claims** (2¹⁸ histories × 10 hands). It must match the existing exact evaluator to rounding error on several saved policies, including O_inverse 17000 (0.000881).
2. **Benchmark at 30 claims** on GPU and CPU, with and without pruning, on W2048 at 1,440 minutes.
3. **Score the first run's final W2048 and W512 policies exactly.** This also measures how much the depth-2 screen misses at 30 claims.
4. **Then score every 30-claim snapshot** on the idle CPU cores. Score the current regret policy (2048 wide, about 14× the cost) only occasionally.

Search players are not a fixed network, so they still need the approximate responder.

## Order of work

1. **C_inverse_P at 18 claims** after the combined run; it decides whether call averaging ever comes back.
2. **Profile (A)** and the **width distillation probe (B)** on the W2048 checkpoint.
3. **Streamed exact best response:** validate at 18 claims, then score W2048 and W512 at 30 claims.
4. **The 30-claim width pilot (C)** if B passes, then the long 30-claim run with:
   - no call averaging;
   - the decay or the controller;
   - rebalanced roots;
   - the chosen width;
   - shadow averagers;
   - exact scoring.
