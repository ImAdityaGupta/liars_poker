#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_chunked_workers_20261023
indices=()
for ((i=12950; i<13014; i++)); do indices+=("$i"); done
mkdir -p "$root"
for workers in 8 10 12 16; do
  echo "Starting chunked P2 forward with $workers workers"
  if /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
    --snapshot artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000 \
    --base-table artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16 \
    --output "$root/w$workers" --indices "${indices[@]}" \
    --reps 16 --workers "$workers" --checkpoint-every 1 \
    --max-new-items-per-worker 0 --max-batch-histories 512 \
    --fetch-mode gpu_features --choice-kernel matmul --cache-mode reset \
    --p2-forward-batch 32768 > "$root/w$workers.log" 2>&1; then
    cat "$root/w$workers/metrics.json"
  else
    echo "Worker count $workers failed" >&2
    break
  fi
done
