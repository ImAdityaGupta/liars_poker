# 5v5: broad CFR-AVG correctness and throughput

## Scope

Finite validation and tuning on GPU A (Vast55757575), before authorizing a new
long learner. GPU B is untouched. A's previous representation learner is paused
at saved round21. Its completed evaluation pool is retained; the incomplete
second pool was stopped. No artifacts were deleted and no VM was stopped.

The proposed learner starts with fresh weights, Adam and replay, using exactly
current A's 2,664-input augmented-density representation and fixed P1/P2 outputs:
exact immediate CALL plus signed neural residual, with bounded zero-sum projection.
This test does not establish playing strength or exploitability.

## Proposed depth schedule

| Block root | Depth | Training CFR updates |
|---|---:|---:|
| Empty opening, shared across the batch | 4 | 512 |
| More than20 legal raises remain | 2 | 1,024 |
| 9-20 legal raises remain | 3 | 512 |
| At most8 legal raises remain | Up to4 | 512 |

CALL branches terminate exactly. A maximum claim receives its forced CALL even
if it occurs at the nominal depth boundary. Every legal action is retained.
Residual refresh interval4. No hybrid proposal queries are needed by this broad
arm. A three-ply surviving block changes which player starts the next block.

## Correctness changes

`pbs_broad_avg.py` extends modified CFR-AVG beyond the two-ply shortcut:

- Each alternating half-step has its own average and previous leaf CFV history.
- Average action weights are `t * own_local_reach * current_probability`.
  Fixed root factors cancel from the behavioral average and are excluded,
  preserving well-defined counterfactual rows even for zero-own-support hands.
- Neural inputs use average-policy beliefs. Effective leaf counterfactual
  values are `((t+1)/2)*Qbar_t - ((t-1)/2)*Qbar_(t-1)`; no utility clipping
  is applied to that finite difference. Actual terminal CALL values are exact.
- Play samples the pre-update current iterate with probability proportional
  to its iteration number. The matching average profile supplies boundary
  beliefs. Labels use the final average profile with fresh neural leaves.
- Network residuals alone are cached; CALL, compatibility masses and output
  projection remain current. Residual buffer addresses remain stable when
  eager callback steps interleave with CUDA graph replay.

Two integration details needed explicit correction in the isolated new path:

1. The old evaluator assumed a P1 start at every block. The new evaluator
   groups by latest claim **and actor**, and recognizes actual boundaries.
2. The old streaming collector ignored the separate belief-profile argument.
   The new collector propagates it, reconstructing only the sampled path.
   Materializing full opening reach arrays for each trajectory cohort would
   be unnecessarily large.

The existing running implementations are not replaced by these test modules.

## Validation

Six CPU tests cover terminal CFR agreement, a double-precision fixed-payoff
finite-difference identity at depths3/4, average realization plans, sparse hand
support, current/average profile sampling, two-ply reference agreement, odd-block
evaluation equivalence, and streamed-versus-retained opening profiles.

GPU checks use the actual5v5 game with246 hands per player, both actors,
nonzero neural residuals and sparse factors. Deterministic eager and CUDA-graph
execution give identical sampled policies in the tested3/4-ply solves.
Fresh average-policy targets match independent generic backups. Handoff checks
explicitly force surviving nonterminal paths and compare path-only beliefs
against full-tree reach reconstruction.

The specialized and generic two-ply engines have root-value discrepancies below
1.8e-6 in the GPU check. Action probabilities can differ substantially on a
small number of degenerate/tied rows due to floating-point operation ordering;
bitwise policy parity across these different engines is not claimed. The
generic engine's eager/graph parity is exact with production's deterministic
setting. An initial probe omitted that setting; corrected before speed tests.

## Preliminary timings

RTX5090; production float32 matrix precision, deterministic operations, actual
A architecture. Later solve timings initially use32 updates after setup; full
collection is measured separately below. Rates for32 updates must not be read
as rates for512-update training labels.

At latest-claim index48 (20 raises, depth3), CUDA graphs reduce a batch-one
32-update solve from1.726s to0.301s. At index60 (8 raises, depth4), the same
comparison is1.078s to0.173s. These are approximately5.7x/6.2x improvements
within the new implementation, not comparisons against the old complete learner.

| Last index / depth | Batch | Seconds /32 updates | Projected seconds /512 updates |
|---|---:|---:|---:|
| 48 /3 | 128 | 2.320 | 37.12 |
| 48 /3 | 256 | 4.436 | 70.97 |
| 55 /3 | 128 | 0.609 | 9.75 |
| 55 /3 | 512 | 2.394 | 38.30 |
| 55 /3 | 1,024 | 4.720 | 75.52 |
| 60 /4 | 128 | 0.286 | 4.57 |
| 60 /4 | 512 | 0.894 | 14.31 |
| 60 /4 | 1,024 | 1.764 | 28.22 |

The high-side sweep reached1,024 roots on smaller trees. A512-root batch at
index48 exceeded memory during graph setup. Larger batches have diminishing
returns: provisional caps are256 for depth3 and512 for depth4, with actual
occupancy retained rather than padding sparse groups to these caps.

The complete four-ply opening has919,311 public nodes,1,024,235 edges and814,385
neural leaves. A16-update trace took8.85s at neural chunk4,096,7.79s at16,384,
and7.79s at32,768. Peak allocated memory23.0-23.3GiB. Choose16,384: doubling
again showed no material benefit. The projected512-update solve is about4.2min;
this projection includes short-trace overhead and is not a final collection time.

A lock-path error in two initially queued probes could have allowed overlapping
timing. Both were stopped, the shared lock made explicit, and these results use
the subsequent `high_serial` and `opening_serial` measurements only.

## Artifacts and code

VM and local evidence root: `artifacts/pbs55_broad_validation_20261111`.
New isolated code: `pbs_broad_avg.py`, `pbs_broad_collection.py`,
`pbs_broad_eval.py`, `probe_pbs_broad_avg.py`.
Tests: `tests/test_pbs_broad_avg.py`.

Follow-up completed: the full512-update opening took247.0s, and512-episode
collection took299.2s total. It produced60 block-root labels, motivating more
internal-query supervision. Complete-match, query-label/fitting and checkpoint
reload integration passed. Both new long runs and their final configuration
are documented in [the cold broad/selective experiment](2026-11-11_01-56-31_5v5_cold_broad_and_selective_cfr_avg.md).
