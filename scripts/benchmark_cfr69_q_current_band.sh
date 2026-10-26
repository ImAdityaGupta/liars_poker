#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

root=artifacts/cfr69_q_current_band_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
indices=()
for ((i=12950; i<13014; i++)); do indices+=("$i"); done
mkdir -p "$root"

for tag in baseline selected first_p2 shared_p2; do
  extra=()
  if [[ "$tag" != baseline ]]; then
    extra=(--fetch-mode gpu_features --choice-kernel matmul --cache-mode reset)
  fi
  if [[ "$tag" == first_p2 ]]; then extra+=(--dedup-first-p2); fi
  if [[ "$tag" == shared_p2 ]]; then extra+=(--reuse-p2-rows); fi
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" --base-table "$base_table" \
    --output "$root/$tag" --indices "${indices[@]}" \
    --reps 16 --workers 8 --checkpoint-every 1 \
    --max-new-items-per-worker 0 --max-batch-histories 512 "${extra[@]}" \
    > "$root/$tag.log" 2>&1
  cat "$root/$tag/metrics.json"
done
