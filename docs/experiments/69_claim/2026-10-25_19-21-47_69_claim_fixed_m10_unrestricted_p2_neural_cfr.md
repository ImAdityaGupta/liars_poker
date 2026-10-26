# Fixed M10 P1 opening, unrestricted neural P2

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

**26 October update:** Checkpointed and paused at update **4,157**, last
published average **4,100**. The requested successor is the
[hybrid tabular P2 / neural suffix experiment](2026-10-26_00-37-15_69_claim_hybrid_tabular_p2_neural_suffix.md),
with a new dashboard on port 18797. This run's files and dashboard remain intact.

## Purpose

Replace the experiment that fixed both M10 and R06's first two decisions.
Its paired diagnostic found that update 1100 improved P1 by 0.263 percentage
points against a late D1 attacker with frozen training openings, but regressed
by 0.514 points against unrestricted fresh D1. This motivates exposing P1's
suffix to an opponent that can adapt its early actions and resulting ranges.

See the [previous experiment and diagnostic](2026-10-25_15-52-00_69_claim_m10_r06_neural_suffix_cfr.md).
The old run is checkpointed and paused at update **1267**, with a persistent
`PAUSE` file. Its policies, buffers and logs are preserved. No R/Q/M runs are
resumed and no artifacts are deleted for this experiment.

## The game being trained

| Public depth | Actor | Policy |
|---:|---|---|
| 0 | P1 first decision | Frozen M10 opening table |
| 1 | P2 first decision | Learned neural regret-matching strategy |
| 2 | P1 second decision | Frozen M10 response table |
| 3 | P2 second decision | Learned neural regret-matching strategy |
| 4 onward | Alternating P1/P2 | Learned neural regret-matching strategies |

Only P1's decisions at depths 0 and 2 are fixed. R06 is not loaded or used.
All P2 decisions generate ordinary learning records; P1 starts generating
regret and average-strategy records at depth 4. Fixed actions are sampled
according to M10 and backed up as chance-like transitions in the restricted
game. Their actual sampled probabilities induce the distribution of later
hands and histories; there is no frozen R06 range assumption.

The first **learned** decision gets full legal-raise expansion: P1 at depth 4,
P2 at depth 1. Later own decisions use the D8M 8-raise sampling schedule.
CALL is handled separately. The schedule must be indexed separately by seat;
subtracting two decisions from P2's index would be incorrect.

The deployed P1 policy is M10 for its first two decisions and the published
average neural policy afterward. The learned P2 is an unrestricted adapting
opponent against this constrained P1 family. Its performance against other
P1 policies is informative, but this training objective does not promise a
globally strong standalone P2 policy.

## Initialisation and recipe

Start fresh, using **B behaviour on the first update**, zero inherited regrets,
empty replay buffers, and B initial average-strategy networks. Do not resume
the old M10/R06 suffix checkpoint or inherit its range-specific regrets.

- M10: `artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000`.
- B: `artifacts/cfr69_opening_rollout_bench_20261020/base_policy`.
- J evaluation control: `artifacts/cfr69_opening_rollout_bench_20261020/j_policy`.
- Regret networks: 2048 x 2048; average networks: 1024 x 1024.
- 8M recent regret rows and 8M average-strategy reservoir rows per player.
- Aggregate regret increments before clipping, cumulative regrets, unit
  record weights; fixed regret LR 0.0003.
- 120 regret steps/update, batch 4096; 30 online average steps, batch 1024.
- Learned Q is a variance-reduction baseline, not a continuation cutoff.
  Traversals still continue to terminal play. Refit Q after about 100M
  sampled claim edges, with an initial fit at update 10.
- Target total own-claim edges/update: 1M through update 10, 2M through 25,
  4M through 50, then 8M. Root counts adapt independently for each seat.
- Publish at updates 25, 50, 75, 100, then every 125 updates. Each publication
  uses the existing O4 average-strategy refit: 5,000 steps/player, batch 16,384.
- No fixed stopping time. Checkpoint every 15 minutes and after publications;
  SIGINT or the run's `PAUSE` file requests a checkpointed stop.

## Efficiency and correctness

The initial stress test exposed an oversized inference call after P2's first
learned update: the unrestricted traversal frontier can be much larger than
the frozen-prefix frontier. Network inference is now split into at most
**32,768 rows/call** for this experiment. This changes the execution grouping,
not the decision tree, action sampling or regret formula. The default old
experiment path is unchanged. Chunked and original predictions were compared
on identical inputs within numerical tolerance.

Full 8M replay allocations were retained in the timing test. Three actual
updates preceded the batch sweep, so timings are not limited to B's short
initial trajectories. The three 4,096-root-per-seat updates took about
1.42, 10.29 and 7.96 seconds; their workloads differed substantially as the
current regret strategy changed.

| Traverser | Root batch | Claim edges/sec | Peak allocated GPU memory |
|---|---:|---:|---:|
| P1 | 32,768 | 5.52M | 11.17 GiB |
| P1 | 65,536 | 6.07M | 12.25 GiB |
| P1 | 131,072 | 6.29M | 14.42 GiB |
| P2 | 2,048 | 6.94M | 13.27 GiB |
| P2 | 4,096 | 7.13M | 16.45 GiB |
| P2 | 8,192 | 7.17M | 22.77 GiB |
| P2 | 16,384 | GPU OOM | -- |

These are traversal-only timings for the tested current policy. They exclude
regret aggregation/fitting, reservoir work, Q fitting, publication and
checkpointing, and do not guarantee later-policy speed. The corresponding
8M-edge traversal estimate is approximately 1.2 seconds with large batches.

Start traversal batches at 32,768 for P1 and 2,048 for P2. The existing measured
memory/throughput controller can grow them to 131,072 and 8,192 respectively.
Early root counts can be smaller than those batches. GPU OOM restores the
last complete checkpoint and reduces batches; a partial iteration is not saved.

Checks cover exact M10 lookups, neural P2 rows at every early decision,
fresh-D1 cached probability queries, ranges accumulated from the actual
composite policy, native responder scores versus the direct matrix formula,
absence of learning records at fixed P1 decisions, presence of records at
P2's first decision, and full expansion at each seat's first learned decision.

Artifacts: `artifacts/cfr69_fixed_p1_checks_20261025/`.
Code: `scripts/check_cfr69_fixed_p1.py`.

The end-to-end smoke test published an average policy after two real updates,
evaluated both seats and saved a checkpoint; a separate process then restored
that checkpoint and completed update 3. Artifacts:
`artifacts/cfr69_fixed_p1_smoke_v2_20261025/`. The initial toy smoke used only
two regret-fit steps and a 1M record buffer, which overflowed after the
resulting broad strategy expanded the tree. The successful smoke instead
uses production-size buffers and fitting; only its root budget, evaluation
sample and O4 refit duration are shortened. This did not change production settings.

The larger baseline evaluation also exposed a first-reply cache assumption
in the shared responder. The one-seat-prefix evaluator now materializes the
**current frozen neural P2 policy's** 69 first-reply rows over all hands and
uses those same probabilities for play and responder queries. This is a
derived inference cache, not a frozen training decision or an R06 policy.
Fixed M10 histories are routed separately from neural prefetch so cache
eviction cannot cause them to be evaluated by a neural network. A forced
four-entry-cache eviction test passes, as do range and native-score checks.
The runner now requires a completed baseline status before skipping baseline
evaluation on restart; an interrupted partial metrics file is insufficient.

## Evaluation and dashboard

Primary measurement: **P1 win rate against its own unrestricted fresh D1**,
compared with M10+B. Both the evaluated policy and responder use the actual
M10 opening when computing later probabilities and ranges; P2's attack is
never constrained to an R06 opening.

Each published snapshot and baseline gets 65,536 games per matchup in batches
of 4,096, with matched seeds. Keep individual per-deal payoff arrays and
paired-difference 95% CIs against the baseline, as well as absolute win-rate
CIs. Evaluate both seats against B, J, the frozen reference and fresh D1.
For P1, `prefix_B` duplicates B; for P2 it denotes M10+B. P2's own baseline is
pure B. The main D1 graph is a shallow-attacker diagnostic, not exact
exploitability.

- Dashboard: **http://localhost:18796**.
- Old paused run dashboard remains at http://localhost:18795.
- VM run: `/root/liars_poker/artifacts/cfr69_fixed_p1_20261025/`.
- Launcher: `scripts/start_cfr69_fixed_p1.sh`.
- Training tmux session: `cfr69_fixed_p1`.
- Dashboard tmux session: `cfr69_fixed_p1_dashboard`.
- Local tunnel: `scripts/tunnel_cfr69_fixed_p1_dashboard.ps1`.
- Trainer: `scripts/run_cfr69_neural_suffix.py --prefix-mode p1`.
- Playable policy: `SuffixPolicy(snapshot_average_policy, m10_path, prefix_mode='p1')`.

Each snapshot's `composite.json` identifies `prefix_mode: p1`, fixed public
depths `[0,2]`, the neural policy path and exact M10 file hashes. Both the
average neural networks and M10's `opening.npy` / `response.npy` are needed
to play it correctly. A bare neural export omits P1's required table overlay.

## Launch verification

The completed 65,536-game baseline is:

| Evaluated policy / opponent | Own-seat win rate (95% CI) |
|---|---:|
| M10+B P1 vs fresh unrestricted D1 | 49.0788% [48.7343, 49.4233] |
| M10+B P1 vs B | 50.1400% [49.8494, 50.4307] |
| M10+B P1 vs J | 52.7877% [52.5102, 53.0652] |
| Pure B P2 vs fresh unrestricted D1 | 45.8103% [45.5255, 46.0951] |
| Pure B P2 vs M10+B | 49.8600% [49.5693, 50.1506] |

The initial production updates took 2.43, 8.00, 2.58, 2.94 and 3.40 seconds.
At updates 18-22, updates took 2.87-3.55 seconds at the 2M-edge target.
The batch controller has already exercised larger batches and reverted a
P1 increase when measured throughput worsened. This is expected operation,
not a fixed arbitrary cap. The baseline evaluation, primary graph and numeric
CI table were checked through the actual dashboard HTML and live JSON.

The run was verified advancing through update 25 after the repaired baseline
completed, and performing the first O4 average-policy refit. No claim of policy improvement is
made from these launch checks; the average-policy trajectory is the result
to watch.

Source bundle: `artifacts/cfr69_fixed_p1_source_20261025.tgz`, SHA256
`6f758a4baec815efc6280ae69a242f64eb855b0dea6fdee4ebc0c1e13ce8d7d6`.
Launch results archive: `artifacts/cfr69_fixed_p1_launch_results_20261025.tgz`,
SHA256 `9db3df6c1056cd0c9c35384b58300c3705eb89dd4bcb475153f0d55079fb6ebc`.
This contains correctness/timing checks, smoke/resume logs, the completed
baseline and initial production logs, rather than large training checkpoints.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.

Paused at update **4,157**; final published average **4,100**. All cells below use 65,536 paired deals against the baseline in this run. P1's baseline is M10+B; P2's baseline is B. P2 prefix_B means the frozen M10+B opponent, while P1 prefix_B is B in this particular run.

Scores are from the **seat named in the metric**, higher is better. Changes are percentage points.

| Metric | Seat win rate [95% CI] | Paired change from same-run baseline [95% CI], pp |
|---|---|---|
| P1_B | 50.2747% [49.9844, 50.5650] | +0.1347 [+0.0943, +0.1750] |
| P1_J | 52.8695% [52.5920, 53.1470] | +0.0818 [+0.0444, +0.1192] |
| P1_fresh_D1 | 49.0102% [48.6670, 49.3534] | -0.0686 [-0.1977, +0.0605] |
| P1_prefix_B | 50.2747% [49.9844, 50.5650] | +0.1347 [+0.0943, +0.1750] |
| P2_B | 47.9575% [47.6635, 48.2514] | -2.1740 [-2.4428, -1.9052] |
| P2_J | 49.2478% [48.9474, 49.5482] | -4.1448 [-4.4048, -3.8849] |
| P2_fresh_D1 | 30.0567% [29.7514, 30.3619] | -15.7536 [-16.1479, -15.3594] |
| P2_prefix_B | 50.0429% [49.7278, 50.3580] | +0.1830 [-0.0708, +0.4367] |

### Interpretation and next decision

P1 gained against fixed B and J, but its fresh-D1 change remained statistically unresolved and slightly negative at the last publication. Allowing a fully neural P2 to adapt did not produce the hoped-for clear P1 gain by 4,100. P2's poor standalone D1 score is contextual, not the phase's success criterion: it trains against restricted M10 early play. The successor uses updatable early P2 tables to test whether representing those strategically important choices explicitly helps.

[Concrete follow-up experiment plan](2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md). The [frozen cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md) separates learned suffix improvement from fresh-responder performance.
