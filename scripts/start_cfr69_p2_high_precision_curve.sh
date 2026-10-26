#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0

root=artifacts/cfr69_p2_nested_meta_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
run_root=artifacts/cfr69_nested_meta_20261021
seed=20261124

for meta in 1 2; do
  printf -v tag 'q%02d' "$meta"
  curve="$root/evaluation_$tag/checkpoint_curve"
  backup="$root/evaluation_$tag/checkpoint_curve_before_high_precision"
  if [[ ! -d "$backup" ]]; then
    cp -a "$curve" "$backup"
  fi
  /venv/main/bin/python -u scripts/rescore_cfr69_p2_snapshots.py \
    --blueprint "$blueprint" --j-policy "$j_policy" \
    --run-root "$run_root" --experiment-root "$root" --meta "$meta" \
    --games 65536 --final-games 524288 --seed "$seed" \
    >> "$root/high_precision_curve.log" 2>&1
done
