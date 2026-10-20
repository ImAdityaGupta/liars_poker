# 69-claim precision comparison

## Question

Can reduced-precision regret inference or FP32 matmul acceleration improve complete-iteration throughput without worsening the learned average policy?

The frozen 30-claim traversal profile found a large BF16 inference gain, but excluded record saving and fitting. Its 200-iteration 18-claim pilot did not establish long-run quality or a whole-iteration speedup. This comparison uses real 69-claim training from one common checkpoint.

## Method

Stage A was paused. Four sequential continuations start from its unit-weight full/8/8 checkpoint at iteration 10,000. Each runs 500 more iterations at a target of 200,000 sampled own-claim edges per update, with the same seed, regret LR `3e-4`, 24 regret-fit steps, adaptive traversal microbatches, Q baseline and O4 recipe. They differ only in arithmetic precision:

| Arm | Regret inference | FP32 matmuls in trainer process | Regret fitting |
| --- | --- | --- | --- |
| FP32 | FP32 | highest precision | FP32 |
| BF16 | BF16 autocast | highest precision | FP32 |
| TF32 | FP32 | `torch.set_float32_matmul_precision("high")` | FP32 tensors, accelerated internal matmuls allowed |
| Combined | BF16 autocast | `high` | FP32 tensors, accelerated internal matmuls allowed |

The TF32 setting is process-wide: it also affects eligible inference and Q matmuls, not just the regret fit. O4 fits run in a separate process with their previous FP32 settings. Thus the TF32 comparison tests the trainer process, not TF32 O4 fitting. FP32 and BF16 outputs are cast back to FP32 before regret matching.

Each arm saves an O4 policy at iteration 10,500. The existing depth-one CALL evaluator scores these policies. Compare traversal, regret-fit and complete-iteration times, actual sampled edges, peak VRAM, fit losses, and depth-one discovered exploitability with its confidence interval. Same-seed forks are not identical trajectories after the precision change; small policy-score differences need uncertainty-aware interpretation. A 500-iteration continuation is a screen, not evidence of long-run equivalence.

## Interpretation

- Faster frozen-network inference but little complete-iteration gain would indicate other traversal costs, fitting, or record handling dominate.
- Faster training with comparable policy scores would justify a longer BF16/TF32 quality check before changing production defaults.
- A score difference larger than evaluation uncertainty would require replication before attributing it to precision rather than trajectory divergence.

## Status and partial result

Stopped at the user's request before all four arms completed. FP32 and BF16 inference each finished 500 training iterations; TF32 stopped partway through, and the combined arm did not start. The depth-one evaluator was paused. No production precision default changed.

Complete-iteration training averaged about 0.292 s for FP32 and 0.281 s for BF16 inference, a roughly 4% gain. This short continuation is not a quality verdict, and the four-way comparison is incomplete. Trainer output remains under `artifacts/cfr69_precision_comparison_20261015/` on the first RTX 5090 VM.
