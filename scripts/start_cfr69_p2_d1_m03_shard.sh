#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
shard=${1:?shard number required}
case "$shard" in
  1|2) ;;
  *) echo "shard must be 1 or 2" >&2; exit 2 ;;
esac
output="artifacts/cfr69_nested_meta_20261021/p2_p1d1_m03_shard${shard}_20261022"
mkdir -p "$output"
exec /venv/main/bin/python -u scripts/evaluate_cfr69_p2_fresh_p1_d1.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --p2-export artifacts/cfr69_nested_meta_20261021/p2_m03_export \
  --run-root artifacts/cfr69_nested_meta_20261021 \
  --output "$output" --policies M03 --games 1024 --batch 32 \
  --seed "$((20261026 + shard))"
