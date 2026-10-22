#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
out=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$out"
/venv/main/bin/python -u scripts/build_cfr69_leaf_table_shard.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --output "$out" --histories 0 --reps 16 \
  --random-device cuda --dtype float16 --checkpoint-every 200 \
  > "$out/run.log" 2>&1
