#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_native_real_20261023
mkdir -p "$root"
common=(
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy
  --snapshot artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
  --base-table artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
  --reps 16 --checkpoint-every 1 --max-new-items-per-worker 0
  --max-batch-histories 512 --fetch-mode gpu_features --cache-mode reset
)

run_case() {
  local tag="$1" workers="$2" kernel="$3"
  shift 3
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    "${common[@]}" --output "$root/$tag" --workers "$workers" \
    --choice-kernel "$kernel" --indices "$@" > "$root/$tag.log" 2>&1
  grep seconds_wall_parallel "$root/$tag/metrics.json"
}

run_case selected_198 1 matmul 198
run_case native_198 1 native 198

frontier=()
for ((i=12950; i<13014; i++)); do frontier+=("$i"); done
run_case native_frontier 8 native "${frontier[@]}"

current=()
for ((i=30770; i<30898; i++)); do current+=("$i"); done
run_case selected_current 8 matmul "${current[@]}"
run_case native_current 8 native "${current[@]}"
