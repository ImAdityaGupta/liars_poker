#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker

root=artifacts/cfr69_q_opt_variants_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"

for tag in cache_safe gpu_features first_p2 vectorized_keys combined; do
  extra=()
  case "$tag" in
    cache_safe) extra=(--cache-mode safe) ;;
    gpu_features) extra=(--fetch-mode gpu_features) ;;
    first_p2) extra=(--dedup-first-p2) ;;
    vectorized_keys) extra=(--vectorized-responder-keys) ;;
    combined) extra=(--cache-mode safe --fetch-mode gpu_features --dedup-first-p2 --vectorized-responder-keys) ;;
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
