# Six-rank 2v2: batching and publication checks

## Status

**Main run launched with user approval, 27 October 23:24 UTC.** Verified
advancing through update 50, with the edge controller reaching roughly 200k
edges/update. Evaluation is **1,048,576 games per seat at every publication**.
Dashboard: **http://localhost:18804** (verified live). The benchmarks below
are diagnostics, not a trained Showdown policy result. Original rho VM untouched.

New VM: **58022207**, RTX 5090, approximately 64 GB RAM, 150 GB disk,
**$0.575/hour**. Direct SSH: `180.70.178.129:60921`, explicit `arena_key`.
Code: `/root/liars_poker`; Python: `/venv/main/bin/python`.

## Game and planned recipe

Six ranks, four suits, two cards each, no EXACT/straight/flush. There are
**21 rank-multiset private hands per seat and 39 legal claims**: 6 high,
6 pair, 15 two pair, 6 trips and 6 quads. The existing catalogue has 69 slots;
its 30 full-house claims are masked illegal because only four cards are dealt.

The recipe starts from scratch, borrowing the earlier small-update phase of
the neural CFR+ lineage rather than applying late D8M's 8M edges immediately:

| Setting | Planned value |
| --- | --- |
| Intended own-claim edges/update | 200,000 total, adaptive root count |
| Root allocation | 1:1 between players |
| Traverser expansion | Full first own action, then 8/8; opponent actions sampled |
| Regret updates | 24/player, batch 4,096, LR 0.001 |
| Online average updates | 6/player |
| Regret / strategy widths | 2048×2048 / 1024×1024 |
| Replay capacity | 8M per player, for each replay type |
| Targets | Cumulative, aggregate then clip, unit record weights |
| Traversal microbatch | 512 roots, limited by roots actually requested |
| Q recording | 512 rows/layer per 512 roots; preserves D8M's 128-per-128 density |
| Q baseline fit | Every ~100M intended edges: 500 updates at this edge target |
| O4 | Warm frozen-reservoir refit, 5,000 steps/player, batch 16,384 |
| Publication updates | 250, 500, 1,000, 1,500, 2,000 |
| Evaluation | 1,048,576 games/seat at every publication |
| Checkpoints | Every 10 training minutes, publications and clean exits; Zstandard |

Config: `configs/neural_cfr_plus/showdown_rank6_2v2.json`. This is an initial
recipe, not evidence that 200k remains sufficient late in training.

## What changed in evaluation

The generic reference batched some network inference but still created one RNG
per game and ran Python per trajectory and decision. The new
`liars_poker/eval/gpu_sampled_best_response.py` keeps histories, posterior hand
weights, D1 scoring, action sampling and terminal integration on the GPU.

At a responder decision it evaluates CALL and **every legal raise**. After
each candidate raise it integrates every target reply, with CALL at the
planning horizon. During actual play it recomputes D1 at every responder
decision. This is the existing receding D1 attacker, not a cheaper attacker.

Opponent hands are integrated exactly using blocker-aware weights and Bayesian
updates after observed target actions. Shared public histories share inference
across games and private hands. Terminal scores are conditional win probabilities;
we do not unnecessarily sample an opponent hand or terminal win/loss.

Network inference stays float32; posterior and score reductions use float64.
Probability rows are renormalized in float64, and a 1e-12 tie tolerance avoids
spurious raises over an already certain win. Illegal full houses remain masked.

Vectorized SplitMix64 counter draws replace per-game RNG objects. Stream identity
is explicitly new (`tensor_d1_call_splitmix64_v1`), disjoint by seat and invariant
to batch/shard boundaries. Existing reference evaluator results are not mixed
with these score shards. The tensor backend currently supports neural CALL
games, including unequal hand sizes; EXACT/deeper search retain the reference.

## Measured throughput

### Traversal batching

Full production network widths and replay capacities; 512 roots per seat per
update, three diagnostic updates per setting. These update counts exceed the
planned initial root count. The table uses updates 2–3, excluding initialization.
Changing batching changes sampled trajectories, so edge counts are reported too.

| Roots/microbatch | Seconds/update, roughly | Sampled edges/update |
| ---: | ---: | ---: |
| 8 | 5.05–5.22 | 390k–408k |
| 32 | 1.68–1.74 | 417k–463k |
| 512 | 0.60–0.61 | 371k–405k |
| 1,024 configured | 0.59–0.61 | Same as 512: only 512 roots available per seat |

The sweep also included 128. We choose 512. The 1,024 setting was **not** a
test of 1,024 simultaneous roots: available roots capped it at 512. At the
initial 200k edge budget, batching already absorbs large fractions of each
seat's work. Revisit the ceiling if the edge budget grows substantially.

At batch 512, traversal took roughly 0.38–0.40 s combined, regret fitting
0.17 s, and online averaging 0.04 s. Peak allocated GPU memory was about
11.6–11.8 GiB after initialization (13.6 GiB during the first update).

### GPU evaluator

Measured on the 25-update diagnostic O4 policy, both seats, **65,536 games
per seat**, after warm-up; wall timings include sampling and score transfer,
but exclude interpreter startup, policy loading and writing summaries.

| Game batch | Inference row cap | Seconds for both seats | Peak allocated GPU GiB |
| ---: | ---: | ---: | ---: |
| 8,192 | 65,536 | 0.600 | 0.75 |
| 16,384 | 65,536 | 0.400 | 0.89 |
| **32,768** | **65,536** | **0.319** | **1.59** |
| 65,536 | 65,536 | 0.365 | 3.12 |

The sweep covered inference caps 4,096, 16,384 and 65,536 and game batches
256 through 65,536 across the untrained and briefly trained cases. Larger is
not automatically faster: use **32,768 games / 65,536 inference rows**.

After the final numerical normalization change, an actual **524,288 games per
seat** took **2.595 seconds** of evaluator compute at the selected setting.
These early policies are still weak; a later policy can induce longer games
and more distinct histories. Do not treat this as a guaranteed late-run rate.
The generic cached reference scored 128 games/seat in ~0.15 s; its small-batch
timing is contextual, not a matched full-workload speedup claim.

### O4 and end-to-end checks

A bounded 25-update run published at updates 20 and 25, fitted O4, evaluated,
and **resumed from update 20 after its evaluation**. Its 25 training updates
took 10.85 measured training seconds; root allocation was still ramping toward
the 200k target, so this is not a steady-budget throughput estimate.

O4 at 250 steps/player took **7.5 and 8.1 seconds**. Extrapolation suggests
roughly **2–3 minutes** at 5,000 steps/player with these small buffers; a full
reservoir can increase data-access and loading costs. O4, checkpoint I/O and
process startup will matter much more than early D1 scoring at publication.
The smoke used Q fits every 10 updates to exercise that path; production uses
500. Its Q-record cap was 128/512; the prepared recipe restores historical
record density to 512/512. Neither change to the smoke is a new policy result.

## Publication orchestration and monitor

`scripts/run_showdown_publication_loop.py` runs one stage at a time:

1. Train up to the next publication and fit O4.
2. Exit the trainer after checkpointing, releasing its GPU allocations.
3. Evaluate that publication in resumable 65,536-game score shards.
4. Resume training from its checkpoint.

Errors stop the loop; a `PAUSE` file is honored between stages and evaluation
blocks. Each publication has its own explicit sample target.
`publication_loop.json` and the evaluator queue expose the active stage.

The generic monitor now displays **target** P1/P2 win percentages with correctly
reversed seat CIs: P1 wins = 1 − responder-as-P2 wins, and vice versa.
Its gap is `1 − (target P1 wins + target P2 wins)`, with independent-seat
Monte Carlo uncertainty. This remains a D1 diagnostic, not exact exploitability.

Launch command (executed via `scripts/start_showdown_rank6_2v2.sh`):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /venv/main/bin/python -u \
  scripts/run_showdown_publication_loop.py \
  --config configs/neural_cfr_plus/showdown_rank6_2v2.json \
  --run-dir artifacts/showdown_rank6_2v2_20261027 \
  --games 1048576 --final-games 1048576
```

Monitor module: `liars_poker.eval.neural_run_monitor`, port **18804**,
pointed at the production run. Tmux sessions `showdown_r6_2v2` and
`showdown_r6_monitor`. Tunnel: `scripts/tunnel_showdown_rank6_2v2.ps1`.
Score graph is empty until the first O4 publication at update 250.

### Dashboard update, 27 October

The read-only monitor was redesigned to use the 18801 dashboard's dark layout,
stage cards, progress bars and canvas charts. It now shows the sampled gap,
both target-seat win rates with 95% intervals, and per-seat sampled edges per
training update. The publication table reports numerical CIs and sample counts;
live cards show CFR iteration, evaluation progress, GPU utilization and free
disk. Raw status remains available under a collapsible details section.

Only the monitor session was restarted. Training continued; the dashboard and
API were verified live at update 380, and the first O4 evaluation at update 250
had completed all **1,048,576 games per seat**. The embedded JavaScript passed
`node --check`; the target-seat conversion test passed. The update-250 sampled
gap was **0.109820 [0.108895, 0.110744]**, measuring only the frozen receding
depth-one attacker.

### Axis controls and completion, 28 October

The 2,000-update run reached its planned end and published all five evaluations.
The dashboard now lets the reader set the shared x axis to **CFR+ update** or
**cumulative sampled edges**, with a separate **log x** checkbox. The gap,
target-seat win-rate and per-update edge charts use log y axes. The publication
table also shows the recorded cumulative edge count, so the plotted score
positions can be checked directly. All four x-axis combinations rendered in
the browser-script smoke check; the live page returned HTTP 200 with five score
rows and 400 edge-indexed training points. Only the dashboard session restarted.

## Correctness and evidence

- Reference action values and actual sampled trajectories checked for both
  seats, unequal hands, neural softmax and regret-matching policies.
- GPU six-rank trajectory scores agree with scalar reference within
  **1.90e-7** on the final briefly trained-policy check.
- Masking, physical hand weights, batch/shard invariance, reference evaluation,
  O4 publication and checkpoint resume covered by **32 passing tests**, plus
  a passing monitor test for target-seat percentages and reversed CIs.
- Regret networks near zero required float32-level comparison tolerance (1e-6);
  impossible zero-reach histories are excluded from posterior comparisons.
- The existing reference remains available for independent comparisons.

Remote evidence: `artifacts/showdown_checks/{eval_sweep,training_sweep,
trained_eval_sweep,final_eval_timing}.json`; full bounded run in
`artifacts/showdown_checks/publication_smoke/`. Small timing/test records are
also copied to laptop `artifacts/showdown_rank6_2v2_planning/`. No model or
checkpoint was loaded on the laptop and no rho work was paused or modified.
