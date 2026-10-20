# Batches, microbatches, roots and training steps

This guide describes the neural CFR+ code and the current 18-arm, 69-claim allocation experiment (14 October 2026). Settings are experiment-specific: a parameter called `batch_size` does not mean the same thing everywhere.

## The short version

**A traversal microbatch contains starting games. A fitting batch contains training records. A fitting step is one optimizer update. These are three different quantities.**

| Quantity | What it counts | Current example |
| --- | --- | --- |
| CFR iteration | One outer round of alternating player updates | Traverse and fit player 1, then player 2 |
| Roots per iteration | Starting games used to produce regret data | Adjusted to target about 200,000 own-claim edges across both players |
| Traversal microbatch | Roots processed together within one player's traversal | 128–1,024, depending on expansion schedule |
| Inference batch | Network input rows evaluated together | Active tree nodes; not necessarily the number of roots |
| Regret fitting batch | Replay rows drawn for one regret optimizer update | 4,096 rows |
| Regret fitting steps | Optimizer updates after that player's traversal | 24 steps per player per iteration |
| Online strategy fitting batch | Strategy-replay rows drawn for one average-network update | 1,024 rows |
| Online strategy fitting steps | Cheap average-network optimizer updates | Six steps per player per iteration |
| O4 fitting batch | Frozen strategy-replay rows drawn for one offline average update | 16,384 rows |
| O4 fitting steps | Offline average-network optimizer updates | 5,000 per player per snapshot |
| Q fitting batch | Action-value records drawn for one Q optimizer update | 1,024 rows |
| Q fitting steps | Q optimizer updates per fitting session | 200, normally every five measured training minutes |
| Replay capacity | Maximum stored records, not records per update | Eight million per player per regret/strategy buffer |
| Evaluation batch | Games scheduled before the evaluator checks its queue again | Up to 200 games per seat |

## One iteration, from roots to updates

```text
CFR iteration
  player 1
    allocated roots
      -> split into traversal microbatches
      -> grow many nodes and action edges from each root
      -> network inference on active nodes
      -> collect regret rows and strategy rows
    -> aggregate regret targets, then clip
    -> 24 regret fitting steps
    -> 6 online average fitting steps
  player 2
    -> same process, against the updated player-1 policy

Separately, at scheduled boundaries:
  Q replay -> 200 Q fitting steps -> updated traversal baseline
  frozen strategy replay -> O4 refit -> policy snapshot -> evaluator VM
```

Traversal uses frozen regret predictions for that player update. It does **not** take a regret optimizer step after each microbatch. There is also no gradient accumulation across traversal microbatches: these microbatches generate data rather than gradients.

### Roots and traversal microbatches

Suppose the actual allocation is 512 roots for player 1 and 2,048 for player 2. With traversal microbatch size 512, traversal makes one microbatch for player 1 and four for player 2. It still makes only one outer CFR iteration, with 24 regret fitting steps for each player.

Each root can generate many records. Full expansion of our actions branches the tree; opponent sampling selects a continuation. Consequently:

- 512 roots do not mean 512 network input rows or 512 regret records.
- A 512-root microbatch can create a much larger frontier deeper in the tree.
- The last microbatch can contain fewer than 512 roots.
- Reducing microbatch size does not reduce the total allocated roots; it divides the same traversal work into smaller pieces.

This explains why memory-safe microbatch sizes depend strongly on expansion. In the current screen, A4 uses 1,024 roots per microbatch, while C30 uses 128. A safe batch for a narrow tree need not be safe for a wide one.

**Beware the label `K`.** In some older runners, nominal K is converted into approximately `0.6K` and `2.4K` roots for the two players: about `3K` total. In the current allocation screen, the edge controller uses a total root budget, split 1:4. Compare the logged `roots_by_player`, not just a label such as “K=4096”.

### Fitting batches and step counts

For the regret network, 24 steps with batch size 4,096 means:

```text
step 1: draw 4,096 replay rows -> forward -> loss -> backward -> Adam update
step 2: draw another 4,096 rows -> another Adam update
...
step 24: draw another 4,096 rows -> another Adam update
```

That is **98,304 row draws per player**, or 196,608 across both players. It is not one draw repeated 24 times, and it is not 24 passes over the whole buffer.

The samplers draw **with replacement**. A row can appear several times, including within a batch; another row may never appear. These are draws, not unique records. Regret and strategy samplers also reduce batch size when fewer rows are available. Q fitting instead waits for enough training and validation data.

The six online strategy steps similarly make 6,144 row draws per player. O4 makes 81,920,000 draws per player at its full batch size. O4 is much more fitting than six online steps, but happens only at snapshot boundaries, not every CFR iteration.

One regret row normally contains targets and a legal-action mask for multiple actions at an information set. It is not simply one selected action edge. In particular, with partial expansion, baseline estimates and corrected sampled returns are used to construct action-value estimates before forming the regret targets.

Increasing roots without increasing fitting steps produces more data but leaves the number of optimizer updates unchanged. That can improve target coverage and aggregation, but does not guarantee that the network uses every new row. Conversely, increasing fitting batch size at fixed steps changes data exposure and optimization; it is **not** merely an implementation speed-up.

## Replay buffers are not batches

The regret buffer holds the current player's iteration data and is cleared for the next update. The strategy reservoir retains records across iterations for learning the historical average. Eight million is a storage limit for each player, not the number of rows fitted at once.

When a strategy reservoir is full, reservoir sampling continues deciding which new records to retain. A full reservoir does not mean traversal stops or fitting consumes the entire reservoir. Storage, generated records and fitting draws are separate budgets.

For O4, the strategy reservoir is frozen so its training data cannot change during the refit. O4 starts from a copy of the online strategy model and optimizer; its result is saved as a separate policy rather than replacing the online trainer's model. In the current screen, O4 uses the same GPU and pauses traversal during fitting. The evaluator runs on another VM. Excluding O4 time from measured training minutes does not make it free in wall-clock time.

## Other batch-like limits

### The Q-record limit of 128

This is a **data-collection limit per traversal layer**, not Q's training batch size and not a maximum of 128 edges in the tree. The current screen normalizes it to the original 128-root grouping:

```text
collection budget = 128 × ceil(actual microbatch roots / 128)
```

A 512-root microbatch therefore has a collection budget of 512 Q records at a layer, subject to available eligible edges. This avoids making a larger traversal microbatch silently collect much less Q data per root. Q later draws batches of 1,024 stored action-value records and makes 200 optimizer updates per fitting session. That is one shared Q fitter, not 200 steps for each player's regret network.

### Evaluation batches and shards

The current depth-one evaluator's `batch_games=200` is a queue scheduling unit. It also checks a time limit, so a batch can end earlier. After a batch it can switch to a higher-priority policy. Increasing this setting does not strengthen the responder; increasing total evaluated games reduces Monte Carlo uncertainty.

Its `max_batch_histories=128` limits histories grouped for opponent-policy queries. It is unrelated to the trainer's 128-root microbatch or 128-record Q collection reference.

Older depth-two evaluation used shards: independently seeded chunks of evaluation work that could run on separate workers. A shard is not a training minibatch. Confidence intervals must use the estimator's appropriate independent sampling unit, not count every network row as an independent game.

### The 500-iteration block

The allocation screen gives each arm 500 CFR iterations before rotating to the next arm and publishing an O4 snapshot. This is a scheduling block, not a fitting batch. On one 5090 the 18 arms are trained sequentially in rotation, not simultaneously.

## Which knobs change learning?

| Change | Main consequence |
| --- | --- |
| More roots per iteration | More sampled data for one policy update; potentially better coverage and lower noise |
| More expansion per root | Different tree estimator and correction variance; more action edges |
| Larger traversal microbatch, same roots | Primarily throughput and memory; not additional regret updates |
| Larger fitting batch, same steps | More row draws and different gradient noise |
| More fitting steps | More optimizer updates on that iteration's data |
| Larger replay capacity | More stored data and memory/checkpoint cost |
| More O4 steps | More accurate average fitting, with additional snapshot cost |

Changing traversal microbatch size is intended to preserve the estimator, but not the exact seeded trajectory. Random-number consumption changes; Q collection must be normalized; time-based Q fitting can occur at different iteration numbers. “Same algorithm” does not imply identical saved weights.

## Where to look in the code

- [69-claim runner](../../scripts/run_cfr_plus_69_sparse_adaptive.py): trainer settings, root allocation, Q fitting and snapshot cadence.
- [Neural CFR+ trainer](../../liars_poker/algo/deep_cfr_plus.py): `run_iteration`, traversal splitting and network fitting.
- [GPU traversal](../../liars_poker/algo/neural_cfr_plus_gpu.py): tree expansion and `action_value_record_budget`.
- [Replay implementation](../../liars_poker/algo/deep_cfr.py): sampling rows with replacement.
- [Q fitter](../../liars_poker/algo/action_value_baseline.py): batch size, optimizer steps and readiness checks.
- [O4 fitter](../../scripts/run_cfr_plus_18_neural_o4_cpu.py): `fit_one`; despite the filename, it also supports GPU fitting.
- [Depth-one queue](../../scripts/evaluate_cfr_plus_69_depth1_call_queue.py): evaluation batches and priorities.

For comparing experiments in roots, edges and fitting exposure, see [Training work units](training_work_units_roots_edges_updates_and_fitting.md).
