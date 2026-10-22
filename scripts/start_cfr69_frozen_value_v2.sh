#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
out=artifacts/cfr69_frozen_value_benchmark_v2_20261022
mkdir -p "$out"
exec /venv/main/bin/python -u scripts/build_cfr69_frozen_value_benchmark_v2.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --snapshot artifacts/cfr69_nested_meta_20261021/solve_m03/snapshot_02000 \
  --output "$out" --on-policy 20000 --roots 24 --early-roots 8 \
  --p1-hands 4 --p2-hands 4 --triples-per-root 3 --coverage 4000 \
  --reps 128 --batch 256 --seed 20261024
