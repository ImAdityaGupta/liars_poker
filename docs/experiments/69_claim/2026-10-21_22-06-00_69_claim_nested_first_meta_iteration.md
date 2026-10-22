# 69 claims: first full-table nested meta iteration

**21 October 2026.** This is the first 69-claim shallow nested solve using a
complete stored B/J continuation table. The run completed on Vast instance
`55757575`. Its [live dashboard](http://127.0.0.1:18789/) is forwarded to the
laptop on port 18789; if the tunnel is absent, run
[`tunnel_cfr69_nested_dashboard.ps1`](../../../scripts/tunnel_cfr69_nested_dashboard.ps1).
The instance is to remain rented after this run, per the user's instruction.

## Game and cut

The chance deal follows the game's exact ordered hand-pair distribution. P1
chooses its opening claim. P2 may call or raise. P1 may call or raise. After a
third claim `(c,r,a)`, P2 chooses among three continuations: B, J, or immediate
call. In B and J continuations, P1 follows B for the rest of the game, and P2
follows the selected fixed policy. Immediate-call payoff is exact. CFR+ solves
P1's opening and first response alongside P2's first reply and continuation
menu. The resulting playable P1 policy uses its saved average strategy at the
first two P1 decisions and B afterward. It does not observe P2's hand.

## Value table and solve

[`build_cfr69_leaf_table_shard.py`](../../../scripts/build_cfr69_leaf_table_shard.py)
enumerates 52,394 public three-claim histories and 14,160 valid ordered
hand-type pairs. Each B/J continuation value averages 16 independent suffix
rollouts, with call probability integrated exactly at each later decision.
The two columns are stored as float16, approximately 2.76 GiB total, in
`artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/` on the 5090. The
table took **3,740 s**: 3,685 s suffix rollouts, 49.7 s value writes, and
3.3 s random draws. It was checkpointed every 200 histories.

[`run_cfr69_nested_table_first.py`](../../../scripts/run_cfr69_nested_table_first.py)
uses GPU batched external-sampling CFR+ with 32.768 million sampled deals per
traverser in 1,000 batches of 32,768, regret increments aggregated by information set
before nonnegative projection, and linearly weighted average strategies.
Unvisited rows fall back to B; P2's continuation-menu fallback is uniform.
It saved checkpoints, ten playable policy snapshots (every 100 iterations),
and progress in `artifacts/cfr69_nested_meta_20261021/solve/`. The 1,000
iterations used **133.7 s** of measured solve time after initialization.

## Evaluation and interpretation

[`evaluate_cfr69_nested_first.py`](../../../scripts/evaluate_cfr69_nested_first.py)
compared the final P1 policy to B on paired whole games against fixed B and
fixed J (262,144 games each), calculated its value against an always-call P2
exactly, then built a **fresh full-game depth-one P2 responder** to the
candidate and scored 8 batches of 8,192 whole games. The depth-one result is
an approximate discovered exploitability, not a Nash-exploitability proof.
Metrics and logs are in
`artifacts/cfr69_nested_meta_20261021/evaluation/` on the VM and on the
dashboard. The initial B/J/Call menu is deliberately limited; a newly found
responder is a candidate for the next meta iteration, not part of this solve.

| P1 policy | Versus fixed B | Versus fixed J | Versus its own fresh P2 depth-one responder |
| --- | ---: | ---: | ---: |
| Pure B control | 49.8686% | 53.4196% | 45.7154% (historical corrected run) |
| Nested CFR+ iteration 1,000 | **50.6880%** | **54.0003%** | **44.6693%** [44.5436, 44.7951] (64 × 8,192 games) |

The nested policy gained **+0.8195 pp** [0.7056, 0.9333] against fixed B
and **+0.5807 pp** [0.4705, 0.6908] against fixed J on paired games.
The 64-replicate rescore found **5.3307% discovered depth-one loss**
[5.2049, 5.4564]. This is worse than pure B's historical
4.2846% and P22+B's 4.0775% under the same corrected responder method.
The fixed-opponent improvements are real on this sample, but the first
three-option menu has not yielded a less depth-one-exploitable P1 policy.
The historical depth-one baselines use different deal seeds, so these
baseline comparisons are unpaired.

[`rescore_cfr69_nested_snapshots.py`](../../../scripts/rescore_cfr69_nested_snapshots.py)
built a separate fresh responder for each of the nine earlier saved snapshots,
with the same 8 × 8,192 game seeds originally used for iteration 1,000. The result is on
the [dashboard](http://127.0.0.1:18789/) and in the figure below. Across all
ten checkpoints, the score ranged from **5.331%** (iteration 1,000, rescored
at 64 × 8,192 games) to **5.684%** (iteration 400, 8 × 8,192 games).
The point intervals overlap;
there is no clear monotonic improvement after iteration 100. All points exceed
the historical corrected pure-B and P22+B levels. The weakness was already
present at the first saved snapshot, so more CFR+ iterations against the same
three-option menu did not repair it. There is only one meta iteration so far;
the right panel will gain additional points if the menu is expanded later.

The dashboard now accepts snapshot scores while a CFR+ solve is running and
shows the game-sampling interval and game count for each point. Only the final
snapshot was retained for high-sample rescoring; the intermediate points remain
at eight replicates. The final point uses 64 replicates and is saved in
`artifacts/cfr69_nested_meta_20261021/snapshot_sweep/`.
These intervals
condition on the generated responder and cover game-sampling noise only.
The plotted quantity is `P2 win rate - 50%` against a newly generated P2
depth-one responder to each P1 snapshot. It is one-sided and is not exact
Nash exploitability; the game's equilibrium value is not known here.

![Fresh depth-one exploitability across CFR+ iterations and meta iterations](../../figures/cfr69_nested_first_meta_d1_trend.png)

The full-table target is noisy: 16 suffix rollouts per B/J leaf, followed by
float16 storage. CFR+ can exploit frozen value noise, so whole-game evaluation
and an independent value audit matter more than the solve's own objective.
The preliminary 64-root solver smoke used an incomplete table solely to check
runtime, checkpointing, export, and playable evaluation; its scores are not
performance evidence.

## Throughput checks before the full solve

A controlled one-deal scalar check matched the batched P1 and P2 action values
and regret increments. A live-regret GPU batch sweep tested 512 through 65,536
sampled deals per traverser; 32,768 and 65,536 both reached roughly
190,000–220,000 deals/s in short repeated batches. The 32,768 setting uses
about 6.2 GiB peak GPU allocation, versus 9.2 GiB for 65,536, and was used for
the completed run. Model and table initialization takes roughly 25–40 seconds
before these batches. The complete table builder is doing approximately
12 public histories/s, or more than five million hand-pair/replicate/option
suffix evaluations per second. Its GPU utilization was 88–91%; the measured
time is overwhelmingly policy inference, not file writing or random draws.
At 23,400 histories, measured builder time was 1,820 s in suffix rollouts,
22 s writing values, and 1.5 s generating GPU random draws (1,844 s total).

A TF32-capable precision trial shortened six representative rollouts by about
25% on average, but occasionally changed a sampled suffix outcome after a
small probability shift crossed its random draw. Since the full table was
already under construction in standard FP32 and restarting would lose the
completed work, the running table keeps one precision mode throughout.

## Second meta iteration (started)

The completed final P1 snapshot is frozen. A full P2 depth-one responder against that complete
P1 policy is being added as a **fixed** continuation option at the third-claim cut.
The B/J value columns remain valid because P1 still follows B beyond that cut.
The new responder needs its own continuation-value column over all 52,394
three-claim histories and 14,160 ordered hand pairs; the whole-game evaluation
only cached choices on histories it visited, so it is not that column. Once the
column is complete, the queued runner starts another 1,000 CFR+ iterations and
scores the saved snapshots with fresh P2 responders. It then builds a fresh
responder to the new P1 snapshot; the menu responder must not change during a
CFR+ solve.

The measured B/J table cost gives a roughly 31-minute floor for one similarly
cheap 16-rollout column, while the CFR+ solve itself took 134 seconds. A
depth-one responder continuation needs extra choice computation. An earlier
100-root, eight-rollout first-decision-only responder column took 22.5 minutes
over 75.8 million supported entries; scaling that work to the full 741.9
million-entry table and 16 rollouts suggests roughly 7 hours on the old path.
Precomputing first choices measured a 1.6–2.1× speedup on sampled roots, so a
few hours is plausible but unverified for the full table. Replanning depth one
at every later P2 decision is materially dearer: the old 100-root work was
about two hours. A naive size-and-rollout extrapolation is on the order of
**40 hours** for a full column, but this mixes summed root work with wall time
and omits batching improvements. The three-history full-responder pilot at
public indices 0, 20,000 and 52,393 completed in 31.6 seconds, with the early
history accounting for 25.4 seconds. It verified exact agreement between the
precomputed first P2 choices and the ordinary full-responder rollout on the
same rows and random draws. The complete 16-rollout column is running under
`artifacts/cfr69_nested_meta_20261021/leaf_table_r1_full_16/`; the dashboard
shows its progress. The queued solve and evaluation use `solve_m02/` and
`evaluation_m02/` under the same run root. Its first 20 public histories,
all with very early first claims, took 232 seconds; this is not a representative
whole-table rate because late third claims have much shorter continuations.
The VM remains rented.

At 200 full-column histories, the builder had used 605 seconds and queried
roughly 577 million P1 policy rows to generate later depth-one P2 choices.
It used about one CPU core continuously and 15% GPU utilization. The first
200 histories are lexicographically early; per-ten-history time ranged from
about one second for late third claims to 75 seconds when enumeration reset
to early third claims. Public-history count is therefore a poor linear ETA.

### Parallel full-responder column

The single-worker builder was paused after flushing 330/52,394 histories.
Independent workers now write disjoint rows of the same continuation table;
the existing rows and B/J columns are preserved. Each worker uses bounded
responder and later-choice caches (50,000 entries each). A three-history
correctness check exactly reproduced the saved single-worker pilot values.

On the same ten sampled public histories, worker counts 1, 2, 4, and 8 took
68.7, 37.1, 32.1, and 27.3 seconds respectively. All resulting float16 rows
matched exactly. Eight workers were chosen for the resumed run. Shortly after
restart, GPU memory was 24.7/32.6 GiB; other VM jobs left about 22-24 GiB
of system RAM available after the first 270 parallel histories. These timings include startup
and duplicate first-row correctness checks in each worker, so they are not a
whole-table speed estimate. Progress and per-worker logs are under
`artifacts/cfr69_nested_meta_20261021/leaf_table_r1_full_16/` on the 5090 VM.

### Runtime estimate and further speed checks (22 October)

At 2,535 completed histories, fitting eight-worker checkpoint times by the
third (latest) claim projected about 70-85 minutes of parallel table work from
the 330-history restart; a practical range is 1-2 hours because the fit still
leans heavily on early public histories. The eight striped partitions have
similar projected total work (under two minutes between the fastest and slowest
in the fitted model), so an idle-worker tail is unlikely. The live count and
memory readings remain more useful than a single linear history-rate ETA.

First P2-choice computation is a small share of worker time. The suffix
rollouts dominate; the remaining work includes constructing 16 by 14,160 by
69 random-draw arrays per history. Flushing the full-size memmap every five
histories took less than 0.01 seconds over 20 isolated flushes, so changing the
checkpoint interval offers no meaningful gain. Under concurrent VM load,
NumPy generation of one draw array took about 0.60 seconds, while GPU-side
generation took about 0.0005 seconds in a bounded comparison.

A three-history GPU-draw pilot passed the precomputed-versus-direct responder
check. The live eight-worker GPU-draw trial then grew to 31.3 of 32.6 GiB GPU
memory. A subsequent CPU-draw restart also approached the VRAM limit, showing
that long-lived CUDA allocator reservations were the issue. Releasing idle CUDA
cache at every five-history checkpoint brought observed GPU use back to about
21-24 GiB while the table advanced. The roughly 500 GPU-draw histories use valid
independent uniform samples; the other rows use NumPy draws. Both modes seed
each public history independently. Before using GPU draws at scale, benchmark
fewer GPU workers against eight CPU workers on the same representative histories
and account for peak VRAM, not just the isolated random-kernel time.

Across the first several thousand CPU-draw histories, timed first-choice work
was about 4% of worker time and timed rollouts about 68%; all other work,
including random generation, was about 28%. Even eliminating that whole remainder
would speed up the full builder by at most roughly 1.4x. Claim-adjusted timings
from the short GPU-draw interval did not establish a clear end-to-end speedup.

