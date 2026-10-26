#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_r_meta_20261024
out=$root/evaluation_b/optimized_early_b_call
mkdir -p "$out"
nice -n 10 /venv/main/bin/python -u scripts/optimize_cfr69_b_call_reference.py --root "$root" >> "$out/optimize.log" 2>&1
/venv/main/bin/python -u scripts/evaluate_cfr69_r.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --snapshot artifacts/cfr69_r_checks_20261024/b_equivalent \
  --m02 artifacts/cfr69_nested_meta_20261021/solve_m02/snapshot_01000 \
  --latest-m artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
  --early "$out/early_policy.npz" --early-continuation b-call \
  --output "$out/replay" --games 65536 --batch 2048 --seed 20267000 \
  >> "$out/replay.log" 2>&1
