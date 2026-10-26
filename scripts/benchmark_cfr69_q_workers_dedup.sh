#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_workers_dedup_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
indices=()
for ((i=198; i<262; i++)); do indices+=("$i"); done
mkdir -p "$root"

worker_counts=("$@")
if (( ${#worker_counts[@]} == 0 )); then worker_counts=(8 10 12 16); fi
for workers in "${worker_counts[@]}"; do
  echo "Starting $workers workers with first-P2 deduplication"
  if /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" --base-table "$base_table" \
    --output "$root/w$workers" --indices "${indices[@]}" \
    --reps 16 --workers "$workers" --checkpoint-every 1 \
    --max-new-items-per-worker 0 --max-batch-histories 512 \
    --fetch-mode gpu_features --choice-kernel matmul --cache-mode reset \
    --dedup-first-p2 > "$root/w$workers.log" 2>&1; then
    cat "$root/w$workers/metrics.json"
  else
    echo "Worker count $workers failed; inspect $root/w$workers.log" >&2
    break
  fi
done
