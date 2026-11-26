# Preserving and accelerating own-D1 evaluation

## Goal

Preserve every completed opening calculation and score from the HALF0 / GSG /
A011 campaign, then make the evaluator materially cheaper. The attacker still
integrates the complete current-block iterate mixture and does not observe the
defender's private scoring draw. A011 retains its archived numerical policy.

## Starting point

At 14:32 UTC, elapsed work was approximately 165 minutes shared opening setup,
53 minutes HALF0 scoring, 53 minutes A011 scoring and 321 minutes GSG scoring.
Three long GSG trajectories required 320–360 block queries each and took
81–127 minutes. The main cost is evaluating all hypothetical D1 raises through
the search policy, with up to eight hidden-history belief states per boundary.

## Preservation

Worker 82989 was suspended without termination; all three opening banks stayed
in RAM. This container rejects debugger attachment, so the attempted CPython
checkpoint callback was not installed by that route. A backed-up next-trajectory
checkpoint now contains an explicit one-shot migration hook. The worker resumes
to that normal load boundary, losslessly compresses its opening tensors, verifies
SHA256 after decompression, and stops itself. Existing scores, query SQLite
databases and trajectory checkpoints are retained. **At this point durable
opening preservation is pending, not yet claimed complete.**

The helper limits compression to bounded chunks and retains an 8 GiB disk
reserve. No experiment artifacts or VM disks are deleted.

## Optimization checks

1. Reuse solver workspaces and captured graphs at unchanged batch shapes.
2. Execute independent single-PBS solves on independent CUDA streams, including
   independently captured cuBLAS workspaces. Do not merge GSG trees/supports or
   silently switch A011 to a larger numerical batch.
3. Test a fused segmented regret update for GSG. It implements the same centered
   CFR+ update, but changes floating-point reduction order, so full-budget policy
   comparison is required before adoption.
4. Reuse prepared GSG trees and prefetch/cache policy rows to avoid solving the
   same block again merely for another exported row.

### Initial findings

- Single-workspace A011 replay matched all tested moments, sampled rows and
  belief rows exactly. Reuse alone gave a modest improvement.
- The first concurrent pilot failed in its isolated child process because graph
  captures used a shared capture stream/workspace. The original evaluator was
  preserved and resumed. Explicit private capture streams fixed this pilot.
- At latest claim index 35, A011's full 2048-update queries were bit-identical at
  concurrency 1/2/4. Measured solve time per PBS was 1.60/1.36/1.22 seconds,
  compared with approximately 1.65–1.81 seconds including fresh setup in the
  original path. This is useful but not an order-of-magnitude gain.
- HALF0 already benefits from larger numerical batches. Independent batch-one
  streams showed little gain; they should not replace the existing batched path.

All figures above are local-query benchmarks, not whole-campaign speedups.
Further checks, preservation receipts and deployment results follow below.

## Full-budget findings, 15:20 UTC

The proposed implementation retains every CFR iterate, private draw and belief
update. It prefetches the whole policy for small blocks, or a bounded three-ply
prefix for large blocks, and keeps the exported rows in a bounded CPU cache.
A011 uses reused single-PBS workspaces, with two independent streams. HALF0
retains its existing tensor batches. GSG remains sequential: parallel streams
did not improve its measured throughput.

The test below asks for two different decision nodes in each of two PBS blocks.
It demonstrates the benefit **when blocks are queried again**, not a measured
whole-game speedup. All requested mean, sampled-policy and belief-policy rows
matched the original exactly (maximum absolute difference zero).

| Policy | Latest claim index | Original, seconds | New, seconds | Speedup |
|---|---:|---:|---:|---:|
| GSG | 35 | 108.63 | 50.30 | 2.16x |
| GSG | 50 | 24.50 | 12.60 | 1.94x |
| A011, 4096 updates | 20 | 15.14 | 7.42 | 2.04x |
| A011, 2048 updates | 35 | 6.65 | 2.79 | 2.38x |
| A011, 512 updates | 50 | 14.00 | 6.96 | 2.01x |
| A011, other block orientation | 50 | 14.06 | 6.82 | 2.06x |
| HALF0 | 35 | 4.58 | 2.34 | 1.96x |
| HALF0 | 50 | 23.20 | 11.78 | 1.97x |
| HALF0, terminal solve | 66 | 1.51 | 0.58 | 2.61x |

### Arithmetic optimizations accepted and rejected

- **Accepted for GSG:** reuse the best one-reply leaf choice between player
  updates when its opponent reach has not changed. Handle zero-reach fallback
  separately. At indices 29/35/50 this was bit-identical at 512 updates,
  including approximately 1,024 off-path rows. Solve time fell from
  45.89/26.36/6.43 seconds to 41.21/24.46/6.23 seconds.
- **Rejected:** flattening the leaf matrix multiplication changed floating-point
  reduction order. Even with almost identical opening averages, some sampled
  off-path rows differed substantially. This is unsuitable for rescoring the
  same frozen policy.
- **Rejected:** the fused regret kernel gained only about 4%, with small
  numerical changes. It is not deployed.
- **Rejected for GSG:** concurrent independent solves. Two streams were no
  faster per PBS than one. The separate A011 concurrency test did help.

### Preservation and restart design

The original worker stays alive. At its next normal trajectory-load boundary,
the installed hook writes all three opening banks with streaming Zstandard
compression, verifies every array by decompressed byte count and SHA256, and
retains a manifest of the frozen policy and draw bank. A subsequent process
restart can load these arrays directly instead of repeating the opening solves.
Three local unit tests passed for archive roundtrip/identity/checksum validation,
prefetch coverage, and an end-to-end live-generator checkpoint/migration with
tiny banks. The full GPU query gate passed ten cases, including terminal solves.

If preservation and the GPU gate both pass, the live worker switches its query
scheduler in place, retaining existing banks, states, scores and caches. If
either fails, it stops with the RAM banks intact. The one-shot migration hook
is removed from the saved trajectory after successful migration.

Remaining limitation: a genuinely new GSG PBS still requires an expensive
full-budget solve. Prefetch cannot eliminate that cost. New hit/miss and timing
counters distinguish reused blocks from genuinely new queries.


## Preservation verified and optimized evaluator activated

2026-11-19 15:59 UTC: all three opening banks verified by decompressed SHA256. 63.83 GiB raw, 27.82 GiB compressed. The original worker continued in place; no opening replay or scoring restart. Receipt: `artifacts/pbs_own_d1_20261119/optimization/deployment.json`.
