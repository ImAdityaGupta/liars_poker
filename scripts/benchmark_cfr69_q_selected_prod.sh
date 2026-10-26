#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_selected_prod_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"

for tag in gpu_features gpu_features_matmul_reset; do
  extra=()
  if [[ "$tag" == gpu_features_matmul_reset ]]; then
    extra=(--choice-kernel matmul --cache-mode reset)
  fi
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" --base-table "$base_table" \
    --output "$root/$tag" --indices 198 199 200 201 202 203 204 205 \
    --reps 16 --workers 8 --checkpoint-every 1 \
    --max-new-items-per-worker 0 --max-batch-histories 512 \
    --fetch-mode gpu_features "${extra[@]}" \
    > "$root/$tag.log" 2>&1
  cat "$root/$tag/metrics.json"
done
