# Making the best response better

**Status: explainer and plan (5 October 2026).** It covers what our approximate best response (BR) does now, what has already been sped up, where it can still fall short, and what to try next, in order. Background:
- the [non-exact BR methods note](non_exact_best_response_methods.md);
- the [18-claim calibration](../experiments/18_claim/2026-10-03_03-16-56_18_claim_approximate_best_response_calibration.md);
- the [30-claim precise screen](../experiments/30_claim/2026-10-03_17-30-00_30_claim_precise_checkpoint_br.md).

## 1. What we have now

**The responder.** Depth-limited expectimax with **exact beliefs** over the opponent's hand. At each of its decisions it looks d of its own moves ahead. Opponent replies with total probability below ε = 10⁻⁴ are pruned. At the horizon it assumes it **calls the opponent's next raise** (the leaf rule). It is a real, playable strategy, so its win rate is a **lower bound** on exploitability.

**The scoring.** Play the responder against the policy and average:
- one game per responder hand type per sweep, weighted by exact deal probability (stratified);
- at each terminal call, the payoff is averaged over the opponent's possible hands, weighted by the exact posterior (terminal belief averaging);
- identical random inputs across policies, so comparisons are **paired**.

60,900 games per seat give about ±0.005 at 95%.

**What we know about its accuracy:**

| Check | Result |
| --- | --- |
| 18 claims, against exact BR, 12 policies spanning 0.001–0.03 | d=2, ε=10⁻⁴: 92–100% of exact (median 99%). d=3: 99–100%. Ranks all test pairs correctly; d=2 mis-ranks near-ties by up to about 9%. |
| 30 claims, d=3 against d=2 (paired, final snapshots) | No significant difference (+0.0014 ± 0.0065 for W2048, +0.0003 ± 0.0043 for W512). Depth has converged *under the current leaf rule*. |
| 30 claims, against the fitted-return responder | Fitted-return found about 0 where d=2 finds about 0.02. Search is far stronger. |

## 2. Speed: what is done and what is left

**Done (4 October):** [`BatchedLimitedBestResponse`](../../liars_poker/algo/br_limited_batched.py). It returns identical values to the original solver.
- **It collects queries before searching.** Before each decision, it gathers every opponent history the search will reach, applying the same pruning, and evaluates them in a few large network batches. The opponent queries can run on the **GPU**. At depth 2 this cut 69,835 network calls to 71.
- **It vectorises the innermost search.** The opponent step and the last planning level each take one matrix product, instead of one dot product per legal reply.
- **Results:** depth 2 is **12× faster** (24 s per 2,030-game shard against 290 s). Depth 3 became feasible at about 18 minutes per shard, where the original didn't finish one sweep in 20 minutes.

**Left to do:**

| Idea | Gain | Notes |
| --- | --- | --- |
| Share opponent-probability caches across shards of the same policy | Fewer repeated queries | Currently each shard process starts cold |
| Half-precision opponent network on the GPU | About 2× on network time | Small rounding; validate against fp32 |
| Vectorise the remaining planning levels (depth ≥ 2 responder nodes) | Large at depth 3 | The same pattern as the innermost level |
| Memory: cap or compress caches | More parallel depth-3 workers | Depth-3 workers needed 13–15 GB each at a 1M-entry cache, and ten of them exhausted RAM and GPU memory |

## 3. Where it can still fall short

1. **The leaf rule.** "Call at the next opportunity" undervalues lines where continuing to raise is better. Depth 2 and depth 3 share this rule, so their agreement does not rule out a shared blind spot. This is the main suspected limitation.
2. **Pruning.** Opponent replies below 10⁻⁴ relative mass are never planned through. Scoring still includes them, so values stay honest, but exploits that start with a rare opponent reply are not looked for.
3. **Lower bound only.** Nothing tells us how far the true BR is above our number. At 18 claims we can check against exact; at 30 we can only check consistency between methods.
4. **The game value is unknown at 30 claims,** so per-seat numbers can't be split exactly. The self-play value (about 0.50 at 30 claims) is a reference point, not v*.

## 4. Making it stronger

### 4a. Better leaf values (the priority)

Replace "call next" at the horizon with an estimate of how much the responder can still win from there. Whatever the leaf, **the reported number stays a valid lower bound**, because scoring plays out complete games. Leaves only change which actions the responder picks.

1. **A continuation value (cheap and safe).** The leaf becomes the larger of "call now" and "the value of continuing with a fixed strategy", for example the policy σ itself in the responder's seat, or the depth-1 responder. It is learned by plain supervised regression on the outcomes of those continuations; no bootstrapping. The value is *achievable*, so it never makes a leaf optimistic. Cost: a few GPU minutes per target policy, and it can warm-start across snapshots of one run.
2. **A learned best-response value (stronger).**
   - **Train a value network V(hand, history)** for the best responder against σ, by **expert iteration**: compute targets from one exact search step (exact beliefs, batched queries), using the current V at the leaves, then refit V; repeat.
   - **It converges towards the true BR value,** so search with these leaves approaches the exact BR.
   - **Risk:** maximising over noisy values makes leaves optimistic. Mitigations: clamp each leaf at the call-now value, and use small ensembles.
   - **Cost:** about 5–15 GPU minutes per policy.

**How to calibrate:**
- **18 claims:** depth 2 with each leaf type, against depth 2, depth 3 and exact BR, on the 12-policy calibration set.
- **30 claims:** paired against depth 2 on the final snapshots of both arms.

Watch the **first-seat responder** in particular: it has been flat at 0.512–0.516 throughout the 30-claim run.

### 4b. Other strength levers

- **Selective deepening.** Search one level deeper only at decisions where the top two depth-2 values are within a margin. Most of depth 3's benefit, at a fraction of the cost, if depth matters at all with better leaves.
- **Smaller ε at the root only.** Plan through rarer opponent replies at the first level, where it is cheap, while keeping deeper levels pruned.
- **Monte Carlo tree search** over the responder's information states, with a simulations-per-move dial that converges smoothly. It can also serve as the extrapolation dial (method 5 of the methods note).
- **Per-seat maximum across methods.** Each seat's best method gives a valid bound, so their sum is too. Confirm on fresh games to avoid selection bias.

## 5. Precision

- **Done:** stratified responder hands, terminal belief averaging, paired comparisons.
- **More games** are now cheap at depth 2 with the batched solver: at 24 s per 2,030-game shard, 200k games per seat take about 40 GPU-assisted CPU minutes.
- **A control variate.** A value estimate of the responder's game value (from 4a) correlates with each sampled game's outcome. Subtracting its prediction and adding back its mean reduces variance without bias. It reuses the value network built for leaves.
- **Pairing across depths helped less than across policies.** Different depths choose differently, so outcomes decorrelate (about ±0.005 on depth differences).

## 6. Evaluating search players

If we add [search at play time](search_at_play_time.md), the policy is defined implicitly by a re-solve at each state. A BR against it must run that re-solve at every state it explores. Our sampled responder can do this in principle, by querying the search player instead of the network. The cost is the number of queried states times the re-solve cost. At 18 claims, exact evaluation of a search player means a re-solve per public state with all hands at once: expensive but possibly feasible for shallow re-solves.

## 7. Recommended order

1. **Continuation-value leaves (4a.1)**, calibrated at 18 claims, then applied to the 30-claim final snapshots. This tests the leaf-rule hypothesis directly.
2. **Speed items** that unlock routine depth 3 or more games: shared caches, half precision, more vectorisation.
3. **Learned BR value (4a.2)**, if continuation leaves show the leaf rule matters.
4. **Selective deepening or MCTS** with a convergence dial, for the final reported numbers.
5. **Control variates** once a value network exists.
