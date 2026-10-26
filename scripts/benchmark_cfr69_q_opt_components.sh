#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_opt_components_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"

for tag in baseline touch owned reset safe matmul gpu_features; do
  extra=()
  case "$tag" in
    touch|owned|reset|safe) extra=(--cache-mode "$tag") ;;
    matmul) extra=(--choice-kernel matmul) ;;
    gpu_features) extra=(--fetch-mode gpu_features) ;;
  esac
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" --base-table "$base_table" \
    --output "$root/$tag" --indices 198 20000 50000 \
    --reps 1 --workers 1 --worker-id 0 --checkpoint-every 1 \
    --max-new-items-per-worker 0 --max-batch-histories 512 "${extra[@]}" \
    > "$root/$tag.log" 2>&1
  cat "$root/$tag.log"
done
