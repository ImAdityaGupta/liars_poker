# What moved the neural recipe at 18 claims, and how to carry it to 30 claims

**Status: explainer and plan (5 October 2026, evening; final numbers added 6 October).** The schedule arms and P have finished; the combined arm is running. The **6 October update** at the end of section 2 gives the final results; the earlier text reflects the 7,500-iteration snapshot.

Sources:
- [neural recipe ablations](../experiments/18_claim/2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md): C, F, O, P;
- [regret learning-rate schedules](../experiments/18_claim/2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md): O_sqrt, O_inverse;
- [regret-fit probe](../experiments/18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md);
- [C continuation forks](../experiments/18_claim/2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md);
- [exact reference comparison](claim_exact_reference_comparison.md).

## 1. Where we started: the recipe before 5 October (arm C)

### What CFR+ needs, and what the networks replace

CFR+ keeps two things per information set I (a player's hand plus the public claim history):
- the **cumulative regret** of each action, which decides the **current policy** by regret matching: play each action in proportion to its positive regret;
- the **average policy** over all iterations, weighted by iteration number t (linear averaging) and by how likely the player was to reach I. **The average, not the current policy, is what converges to equilibrium,** and it is the policy we evaluate.

A table stores both exactly. Neural CFR+ replaces each with a network:
- the **regret network** stores cumulative regrets;
- the **average network** stores the average policy.

### One iteration of arm C

1. **Traversal (sampling).**
   - K deals are sampled for each player as "traverser". K ramps by iteration from 512 to 16,384 over 20,000 iterations and never decreases.
   - The traverser tries every legal action at its own decisions; at the opponent's decisions, one action is sampled from the opponent's current policy.
   - Values are backed up from the calls at the leaves (+1 win, −1 loss).
2. **Regret records.** At each traverser decision visited, one row is written:
   - the target is relu(old network output) + this visit's advantage (action value minus the node's value);
   - after the traversal, rows for the same information set are averaged and clipped at zero ("aggregate then clip").
3. **Regret fit.** 24 Adam steps at `1e-3`, batch 1,024, plain masked MSE on those rows. The network is its own memory of the cumulative regrets ("bootstrapped").
4. **Strategy records** (input to the average). At every **opponent** decision visited, one row is written:
   - the information set;
   - the opponent's current regret-matched policy there;
   - a weight equal to the iteration number t.

   The opponent's actions are sampled from its own policy and every traverser branch is followed, so a set appears in these records in proportion to its owner's own reach × the chance of the deal. That is exactly the weighting a CFR average needs. Each player's records come from the other player's traversals.
5. **Reservoir.**
   - Strategy records go into a **reservoir of 8M records per player** using Algorithm R: once full, each new record replaces a random old one with probability capacity / records seen so far.
   - So the reservoir is always a **uniform random sample of every strategy record ever produced**. Combined with the stored weight t, sampling from it estimates the linear average.
   - Because records per iteration grow with K, iteration t's total weight is proportional to t × K_t. That leans the average towards later, cleaner iterations.
   - The reservoir lives in CPU memory: 187 bytes per record, about 3 GB per run.
6. **Online average network.** A 256×256 MLP takes **six Adam steps per iteration** (`1e-3`, batch 1,024) on records drawn from the reservoir. Its loss is cross-entropy between its output distribution and each record's policy, weighted by the record's t (weights normalised to mean 1 per batch). Over many iterations it tracks the average policy.

### O4 averaging: the refit we evaluate

The online network alone is a poor average: 2–5× worse than the exact average. It only ever takes a few small, noisy steps per iteration, at a constant learning rate. So at every snapshot (every 500 iterations) we run **O4**, a separate, thorough refit:
- **Warm start:** copy the online network's weights *and* its Adam state.
- **Fit:** 5,000 Adam steps per player at **batch 16,384**, with the learning rate on a **cosine schedule from `1e-3` down to `1e-5`**. The loss is the same weighted cross-entropy, on records sampled from the frozen reservoir.
- **The result is the "O4 average", the policy we score.** The online network carries on training unchanged; O4 is a side copy.

**Why both stages are needed:**
- **The online network carries memory the reservoir has lost.** Late in a run, most records ever produced have been evicted. The online network trained on them while they were present, so it still reflects them.
- **A fresh fit can't recover that.** Fitting from scratch to the reservoir alone scored 2.30× the exact average late in a long run ([long-run check](../experiments/18_claim/2026-10-02_12-29-46_18_claim_average_fit_long_run_check.md)).
- **The warm-started O4 uses both sources:** the online network's long memory, plus a careful annealed fit to what the reservoir holds now. With a 2M reservoir it costs about 1.2× the exact average. **With 8M, it matches exact averaging when compared by samples.**
- **Cost:** about 20 GPU seconds per refit at 18 claims.

### How C did

C reached 0.0021–0.0022 by about 15,000 iterations, the best fully neural result then. Measured against samples, it was still well behind a table:
- tables fall at about roots^−0.58, while C fell at about roots^−0.32;
- at 100M roots per player, C was **about 3× worse** than the best table run (ramp8m);
- **player 2's strategy got worse late**: its contribution rose from 16,000 iterations on.

Averaging is not the gap: by samples, an 8M reservoir with O4 matches exact averaging. The gap is in the regret network.

## 2. What we learned

![O4 exploitability by samples for the neural arms against two table runs, and each arm's player-2 and player-1 contributions over iterations](../figures/explainer_cfr_plus_18_neural_recipe_lessons.png)

*Left: exact exploitability of the O4 average against cumulative sampled roots per player, with two table runs for reference. Right: the part due to player 2's strategy (solid) and player 1's (dotted). One seed; the schedule arms stop at 7,500 so far. F is omitted for clarity.*

O4 exploitability (×10⁻³), [player-2 strategy / player-1 strategy]:

| Iteration | C | O | P | O_sqrt | O_inverse |
| ---: | --- | --- | --- | --- | --- |
| 4,000 | 5.61 | 3.55 | 5.24 | 3.38 | 3.41 |
| 7,500 | 3.37 [1.35/2.03] | 2.30 [0.96/1.34] | 3.22 | 1.76 [0.74/1.02] | **1.69** [0.73/0.96] |
| 15,000 | 2.19 [1.03/1.16] | 2.11 [1.18/0.94] | **1.82** [0.78/1.04] | | |
| Last | 2.40 (20,000) | 2.01 (17,500) | 1.82 (15,000) | 1.76 (7,500) | 1.69 (7,500) |

### 2.1 The regret network's step size was too large late in training. Strongest result.

**Why.** CFR+ regrets are cumulative, so each iteration's increment is a shrinking fraction of the stored value.
- At iteration 13,000, the targets differ from the network's current outputs by only about **0.25%**.
- A fit of 24 Adam steps at a fixed `1e-3` moves the outputs by roughly the same amount at any stage of training. Late on, that is two to seven times more than needed.

**Evidence from the probe** (one fit, from O's checkpoint at iteration 14,500). The probe compares each fit with the update a perfect table would make in expectation, which can be computed exactly at 18 claims and validated against sampled increments with correlation 0.997.
- **The current fit moved both players away from that update,** at the sets visited that iteration and the ones that weren't.
- At `1e-4`, player 1's network closed a third to a half of the way **even at sets it got no data for**: real generalisation, which a table cannot do.
- Player 2's network moved unvisited sets the wrong way at every setting, least at low rates with few steps.

**Evidence from full runs.** Two arms decay the regret learning rate from iteration 1,000 (`1e-3` before):
- **O_inverse:** like 1/t, floored at `1e-4`;
- **O_sqrt:** like t^−½.

Both beat constant `1e-3` from iteration 2,000 on, and the gap is widening: O_inverse's ratio to O went 0.91 (2–4k), then **0.77** (4.5–7.5k). It improves both players. At 7,500 iterations it is at 1.69 × 10⁻³, below every earlier fully neural result, and **within about 5% of ramp8m**, our best table run, at the same samples (about 26M roots). The runs match O exactly until iteration 1,000, so the differences come from the schedule, not from different random draws.

**A sudden drop is not the same.** Lowering the rate abruptly at iteration 20,000 (C+lo) improved the iterates but worsened the O4 average, through player 2. Decay from the start; don't switch mid-run.

**Still open:**
- whether O_inverse stays level with the table beyond about 40M roots, which is where the old gap opened;
- the best decay shape. Inverse leads sqrt slightly so far.

### 2.2 Exact call averaging (O) removes target noise. Strong.

Every call in a traversal is scored by its exact expectation over the opponent's possible hands, given what the opponent did, rather than 0/1 from one sampled hand. This is unbiased.
- The regret-fit loss falls 2–5×.
- Exploitability is about **0.6–0.7× C's** early on.
- The benefit fades as K grows (about 0.8× by 10,000 iterations), because with 25–40 visits per set, aggregation already averages most of that noise away.
- **At equal time** it roughly broke even at 18 claims: each iteration costs about 1.3×.

### 2.3 Rebalancing roots between the players (P) fixes most of player 2's late problem. Promising, still running.

Player 1's traversals produce about 5× player 2's regret records. P gives player 1 0.6K roots and player 2 3K, equalising records at the same total.
- **Against C**, P's ratio went 0.97 early, 0.92 (8–10k), 0.84 (10.5–12.5k), **0.83** (13–15k).
- **The gain is mostly player 2's:** 0.78 against C's 1.03 at 15,000. Player 1 also improved slightly despite 40% fewer records.
- **Player 2 has not turned up late yet;** C's had by 16,000. The next 5,000 iterations are the test.

### 2.4 Smaller or unresolved

- **Claim-probability features (F):** about 0.92–0.95× C late, a small effect. They may matter more at 30 claims, where generalisation is everything, and they cost nothing.
- **Average-network width:** untested so far (C\* is planned).
- **Ruled out earlier:**
  - bootstrapped targets, since teacher forcing was worse;
  - raw capacity at visited sets;
  - online averaging, which O4 replaces.

### 2.4b Final numbers (6 October)

- **O_inverse finished at 0.00094 at 17,500 iterations, best 0.00088 at 17,000:** 0.45× O over the last 2,000 iterations. Both players improve and there is no late rise. It was the best fully neural policy until the combined arm.
- **It flattens once its learning rate hits the `1e-4` floor at iteration 10,000.** By 130M roots it is 1.5× the best table run (0.00094 against 0.00063), after being level up to about 20M. Next: a lower floor or the adaptive controller.
- **P (rebalanced roots) delayed player 2's late rise but did not prevent it.** Best 0.00156 at 18,000, then player 2 rose (0.75 → 1.54 × 10⁻³ by 20,000) at constant `1e-3`. The decay is what removes the late rise.
- **The combined arm** (decay + call averaging + rebalanced roots, paused at 17,697) is 0.83–0.95× O_inverse at equal traversal work, best **0.000826** at 16,500, now the best fully neural policy. The gain is in player 1's strategy; player 2's is level despite three times the regret records. Rebalancing draws 1.8× the roots but about the same claim edges, so compare it by edges, not roots.
- **At 30 claims, call averaging as implemented costs about 20× per iteration** (18 s against 0.9 s at 512 roots). It needs deduplicated history queries, or the 30-claim recipe goes without it.

### 2.5 What these have in common

All three effective changes reduce the **noise or bias in what the regret network is asked to hold**, especially for player 2:
- call averaging cleans the targets;
- rebalancing gives player 2 enough data;
- the decaying step size stops the fit from overwriting stored regrets with fitting noise.

None of them changes CFR+ itself. They make the network behave more like a table, while keeping the generalisation a table lacks.

## 3. The 18-claim recipe as of now

| Component | Setting | Confidence |
| --- | --- | --- |
| Regret targets | Bootstrapped cumulative conditional regrets, aggregate then clip, plain MSE | Settled |
| Regret learning rate | **`1e-3` to iteration 1,000, then 1e-3 × 1,000/t, floored at `1e-4`**; Adam state kept; 24 steps, batch 1,024 | Strong; shape still open |
| Call values | **Exact expectation over the opponent's hands** | Strong |
| Roots | K ramped by iteration, never decreasing; **player 1 at 0.6K, player 2 at 3K** | Promising |
| Averaging | Online average network plus O4 refits, **8M reservoir per player** | Settled |
| Inputs | Optionally the claim-probability features | Weak |

**It has not been tested as a combination.** The next 18-claim run should be one arm with all of it (decay, call averaging and rebalanced roots, with or without features), next to O_inverse as control, to 20,000 iterations. Two things to watch: whether the gains add up, and whether player 2 still rises late.

## 4. Carrying it to 30 claims

The 30-claim first run used:
- regret networks of 512 and 2,048, constant `1e-3`;
- K ramped by time from 1,024 to 16,384;
- 4M reservoirs per player;
- traversal batch 256.

W2048 reached 15,608 iterations and 90M roots per player in 24 hours, and a depth-2 best response found about 0.017. Each lesson transfers differently.

### 4.1 The learning-rate decay: transfer the principle, not the numbers

A schedule written in iterations won't transfer, because K, visits per set and run length all differ at 30 claims. Two ways to carry it:

- **An adaptive controller (preferred).** Each iteration, on the unique sets visited, measure:
  - the needed change n = Σ|Y − N₀| / Σ|Y| (targets against current outputs);
  - the movement m = Σ|N₁ − N₀| / Σ|Y| after the fit.

  Adjust the learning rate to keep m/n in about 0.7–0.95, the band the 18-claim probe associated with good fits. It needs only the regret buffer and two forward passes, so it works unchanged at 30 claims. See the [proposal](../experiments/18_claim/2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md); it should also be tested at 18 claims against O_inverse.
- **A calibrated decay.** In a short 30-claim pilot at constant `1e-3`, log n and m every iteration. Start the 1/t decay where m/n first rises above about 1.3, the point where the fit starts to overshoot.

### 4.2 Call averaging: expected to matter more, but costs more

- **Why more:** at 30 claims each visited set gets only **2.6–4.5 regret rows per iteration**. That's like the earliest phase at 18 claims, where call averaging gave about 0.6× per iteration.
- **The cost:** the opponent's policy must be queried for **35 hand types** (not 10) at every opponent decision. Wider trees make it worse.
- **Benchmark first.** If it more than doubles iteration time, try:
  - computing the hand part of the first layer once per hand type;
  - chunking the queries;
  - averaging only at calls from depth 2 onward.

### 4.3 Rebalanced roots: re-measure the ratio

The 30-claim first run ended with player 1 producing about 4× player 2's regret records. Set the multipliers so records match at the end of the ramp, for example 0.6K and 2.4K. Log records per player throughout, and check that player 2's reservoir still turns over.

### 4.4 Averaging: much bigger reservoirs

- **Why:** the 30-claim stream is far larger relative to any reservoir, and 8M beat 2M clearly at 18 claims.
- **The plan:** move reservoirs to **CPU memory, packed** at about 47 bytes per record instead of 187 (history as an integer, hand as a byte, policy in half precision). That fits **20–40M records per player** in a few GB of RAM, and it also shrinks checkpoints 4×.
- **O4 stays.** The average network's width is open until C\* runs, but 30 claims probably needs wider than 512.

### 4.5 Width and throughput

- **Regret network:** W2048 beat W512 late in the first run, but cost about 1.5× per iteration. With the decay, a narrower network may suffice; that's untested, so keep W2048 unless a pilot says otherwise.
- **Traversal batch:** it is launch-bound. Benchmark 512–2,048 roots per batch with packed CPU reservoirs, since those free GPU memory. A faster iteration buys a longer K ramp, and samples are what count.

### 4.6 Measurement at 30 claims

- Precise depth-2 best-response screens, paired against the first run's W2048 policies.
- **Per seat, always:** player 2's late behaviour is the thing to watch.
- Log n, m and e for the regret fit, and records per player, every iteration.

## 5. Proposed order

1. **18 claims, combined arm** (decay + call averaging + rebalanced roots, with or without features) against O_inverse, to 20,000 iterations. It confirms the gains add up, and gives a policy to carry forward.
2. **18 claims, controller arm** against O_inverse: does the m/n controller find a schedule as good as 1/t? Can run alongside step 1.
3. **Codex: packed CPU reservoirs and larger traversal batches.** These help every run after this.
4. **30-claim pilot, 2–3 hours:**
   - the call-averaging cost benchmark;
   - n and m logged at constant `1e-3`;
   - the player-1/player-2 record ratio;
   - memory with 20M+ packed reservoirs.
5. **The 30-claim 24-hour run:** the recipe above, with the controller, or the calibrated decay if step 2 says so, against the first run's W2048 as the reference.

## 6. Caveats

- **One seed throughout.** The schedule result is the cleanest, because the arms match O exactly until they diverge. Its size and the widening trend still need a repeat.
- **The schedule arms are at 7,500 of 17,500 iterations.** The old network gap opened mostly beyond 40M roots, and they are at about 26M.
- **Interactions are untested:** P was run without call averaging or the decay, and the decay was run without P.
- **The 18-claim best responses are exact. The 30-claim ones are lower bounds** from a depth-2 search.
