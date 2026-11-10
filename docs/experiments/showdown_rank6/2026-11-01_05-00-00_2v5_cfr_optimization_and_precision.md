# 2v5: million-game evaluation and CFR optimization

1 November 2026. Extends existing scores, preserves continuation estimates, sampling streams, target policies and frozen attackers. Baseline direct-D1 scores already had1,048,576 games and were retained. No new continuation columns were needed for rescoring.

## Higher-precision results

| Target | Policy | Own D1 win rate [95% CI] | Optimized early + own D1 win rate [95% CI] |
|---|---|---:|---:|
| P1 | Frozen baseline | 33.5462% [33.4792%, 33.6132%] | 33.3795% [33.3072%, 33.4517%] |
| P1 | Candidate 1 | 33.5795% [33.5152%, 33.6437%] | 33.8143% [33.7463%, 33.8823%] |
| P2 | Frozen baseline | 65.4239% [65.3706%, 65.4773%] | 63.0417% [62.9766%, 63.1067%] |
| P2 | Candidate 1 | 65.4388% [65.3931%, 65.4844%] | 62.1206% [62.0606%, 62.1807%] |
| P2 | Candidate 2 | 65.3072% [65.2586%, 65.3558%] | Pending |

![Million-game results](../../figures/showdown_meta_million_20261101.png)

The small direct-D1 gains at65,536 games mostly disappear. P1 candidate1 gains0.0333percentage points; P2 candidate1 gains0.0149points. P2 candidate2 is0.1167points below baseline against direct D1. Under optimized early play, P2 candidate1 is0.9210points below baseline. P1 candidate1 still scores better against its optimized attacker than against direct D1, confirming this is not just the previous wide sampling interval. A finite noisy-leaf solve need not produce a dominating attacker.

Seven existing score sets were extended to one million games. Full per-set runtime, including policy initialization, was about16–40seconds; this is small relative to training and continuation construction. CIs cover evaluation sampling, not leaf estimation or attacker optimization error.

## Real-table profile and optimization

- Four menu columns, actual retained P1 checkpoint,32,768 deals per traverser/update, same microbatch and parent chunk settings as production.
- Baseline update: approximately2.64–2.68s. CPU gathers consumed about2.04s, index transfers0.044s and value uploads0.054s. Approximately21.3million leaf queries/update.
- GPU-resident synthetic leaves had understated this cost. This measurement uses the actual saved continuation arrays.
- Separate-column gather medians:0 workers2.678s;2 workers2.006s;4 workers1.426s;8 workers1.084s;16 workers0.923s;32 workers0.954s.16 workers is the best measured setting in this sweep.
- Values remain FP16 in storage and FP32 when gathered. Independent output slices preserve ordering and do not change the samples, menu, regret clipping or averaging rule. Bitwise leaf-lookup tests passed.
- CUDA atomic reductions can vary in summation order; one alternate-layout comparison exceeded the initial2e-5 relative tolerance at one entry. A deterministic full-state comparison is required before production deployment; see completion notes below.
- Single-column diagnostic solves are being checked for GPU-resident values. Multi-column candidate solves use parallel host gathers.

## Compressed resumable state

New rolling checkpoints stream directly through lossless Zstandard compression. Saving hashes the uncompressed stream and then decompresses/verifies every byte before atomically replacing the previous checkpoint. Restore uses a temporary disk file for Torch ZIP seeking, so the entire decompressed archive is not also held as Python bytes. The Zstandard frame checksum validates restoration; the sidecar hash is audit metadata, avoiding a two-file atomicity dependency.

The same solve’s legacy uncompressed checkpoint is removed only after verified compressed replacement. No playable policy snapshots or continuation tables are pruned by this change. Conservative disk checks still reserve room for an uncompressed-size temporary allocation and8GiB headroom.

[Numerical evidence](../../data/showdown_meta_million_20261101.json). [Original experiment](2026-10-31_13-00-00_2v5_four_claim_meta.md).

## Completed checks and deployed settings

- **Selected:** original column layout with16 gather workers. Ordinary real-checkpoint updates fell from2.678s to0.923s (2.90×).32 workers gave0.954s and were not selected. Interleaving did not establish a better result and is not enabled.
- **Correctness:** actual FP16 leaf values match bit-for-bit. Repeating the actual retained checkpoint update with deterministic CUDA aggregation produced bitwise-identical regret, average and menu arrays between0 and16 gather workers. This distinguishes arithmetic-order variation in ordinary CUDA atomic reductions from a changed algorithm. Eight local tests also passed, including compressed round-trip/corruption handling and the existing asymmetric solver checks.
- **Attacker solves:** a matched real-column check measured1.099s/update for parallel CPU gathering versus0.663s with the single continuation column on GPU. First deterministic updates matched exactly. Peak GPU allocation was15.9GiB. This does not compare the same trained state as the earlier26–35min historical solves, so it is not an exact historical speedup estimate. Enable GPU residency only when a single column and8GiB reserve fit; otherwise retain the CPU path.
- **Compression:** retained P1 candidate2 checkpoint at update1,659 changed from5,221,094,842 serialized bytes (4.86GiB) to419,005,150 bytes (0.39GiB), approximately12.46× smaller. Save plus full-stream verification took15.34s. Loading the compressed file reproduced every tensor, RNG state and iteration exactly before the legacy file was removed. Future rolling saves use the same format.
- **Production configuration:**2,000 updates,32,768 deals/traverser, microbatch32,768 and parent chunk524,288 unchanged;16 gather workers; original column layout; single-column GPU staging enabled; compressed checkpoints enabled;1,048,576 evaluation games. Meta-only coordinator restarted;4v4 remains parked.

No continuation values, menus, chance weights, CFR clipping or average-policy
rules changed. The measured candidate-update speedup is approximately3×, not a
3× speedup of the whole meta iteration: continuation building is unchanged.
Compressed checkpoints reduce storage significantly, but intermediate playable
exports still accumulate; the disk guard remains necessary.
