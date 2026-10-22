# 69 claims: first-only R1 batching and parallel-root pilot

**21 October 2026, RTX 5090 instance 55757575.** The clean cheap-responder
main worker was paused in place with `SIGSTOP` after P01 and while collecting
R1. Its PID was `645962`, process state `Tl+`, with 32 complete R1 root columns
on disk. The dashboard at `http://127.0.0.1:18787/` now says `paused`.
The VM remains running. No benchmark changed the main worker or its saved
columns.

## Question and test

The production collector processes public roots sequentially. For each P1
raise and eight Monte Carlo replicates it traverses all supported hand pairs
as one GPU batch (about 14,000 pairs at these roots). Its first-only R1 policy
needs a depth-one P2 choice at the next public history. The current code caches
each choice but still packs histories, looks up the Python cache, and transfers
choices between CPU and GPU in every replicate.

The candidate computes one P2 choice per `(next claim, P2 hand)` once, puts the
small table on the GPU, and indexes it during all eight rollouts. The optional
table path was added to
[`run_prefix`](../../../scripts/benchmark_cfr69_first_response_leaves.py);
the main worker continues to use the original path. We used the exact P01
response tables, P22 opening, B continuation, seeds, and eight replicates of
the live R1 run. Every candidate was compared with the already saved R1
column. Root timings exclude model loading and process startup.

| Root | Actions | Hand pairs | Current path | Precomputed P2 choices | Speedup | Max value difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(10,11)` | 57 | 14,020 | 22.294 s | 10.771 s (5.777 choice + 4.995 rollout) | 2.07× | **0** |
| `(1,5)` | 63 | 14,160 | 17.262 s | 10.783 s (4.989 choice + 5.794 rollout) | 1.60× | **0** |

The precomputed path matched every saved value **exactly** at both roots. It
also matched all four saved roots in the parallel pilot. This is a real CPU
overhead reduction, not a change of opponent or leaf estimator.

Batching all eight replicates into larger GPU calls took **12.632 s** at
`(10,11)` including choice precomputation, slower than the 10.771 s candidate.
Batching four P1 actions together took **26.320 s**. Both changed a very small
number of sampled outcomes through batch-shape floating-point effects: maximum
absolute value difference 0.01854, mean absolute difference below `1e-7`.
Neither is justified by its measured speed.

## Parallel processes

Two independent precomputed-choice root jobs took **41.035 s sequentially**
and **19.271 s concurrently**, measured from process launch through completion.
Both concurrent jobs reproduced saved values exactly. A four-process pilot
completed four roots in **24.605 s**; each job still reproduced its saved values
exactly. Individual jobs slowed to 15.7–20.0 s under four-way GPU contention,
but aggregate throughput improved. These short pilots include separate Python
and model startup for each root; a persistent worker pool should amortize that
cost, but has not been built or measured yet.

## Recommendation

First integrate the precomputed P2-choice table for **first-only R1+ columns**.
Its exact-value check and 1.6–2.1× root speedup make it the simple, low-risk
change. Then try a persistent **two-worker** root pool; four workers show more
aggregate throughput in this small pilot, but need a full-column RAM/VRAM and
I/O check before becoming the default. Workers should own disjoint roots,
retain their model/cache across roots, write columns atomically, and preserve
the current seeds and source hashes. The 32 existing R1 columns can be reused.

Raw local measurements are in
`artifacts/cfr69_r1_batching_pilot_20261021/`. To resume the untouched main
process without incorporating an optimization, remove its
`PAUSED_FOR_OPTIMIZATION` marker and send `SIGCONT` to PID `645962`. The
optimized paths have **not** been switched into the main run.
