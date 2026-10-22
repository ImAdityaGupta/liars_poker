#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
evaluation=$root/evaluation_m02
/venv/main/bin/python -u scripts/evaluate_cfr69_nested_first.py \
  --blueprint "$blueprint" --j-policy "$j_policy" \
  --snapshot "$root/solve_m02/snapshot_01000" --output "$evaluation" \
  --games 262144 --batch 2048 --seed 20261021 \
  --d1-replicates 64 --d1-games 8192 \
  >> "$evaluation/run.log" 2>&1
/venv/main/bin/python -u scripts/promote_cfr69_nested_final_score.py \
  --trend "$root/snapshot_sweep/trend.json" \
  --metrics "$evaluation/metrics.json" --meta-iteration 2 \
  >> "$evaluation/run.log" 2>&1
