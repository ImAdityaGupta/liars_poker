#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_third_meta_expansion_20261022
mkdir -p "$run"
exec /venv/main/bin/python -u scripts/run_cfr69_third_meta_expansion.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --snapshot artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000 \
  --r7-snapshot artifacts/cfr69_nested_meta_20261021/solve_m07/snapshot_02000 \
  --start-sparse artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500 \
  --initial-status artifacts/cfr69_fixed_third_20261022/coverage_run/status.json \
  --output "$run" --device cuda \
  --meta-iterations 4 --new-roots 100 --refresh-roots 100 \
  --fixed-discovery-games 65536 --d1-discovery-games 8192 \
  --reps 4 --heldout-reps 8 --cfr-iterations 500 \
  --value-batch 131072 \
  --guard-tolerance 0.002 --snapshot-every 100 \
  --eval-games 131072 --d1-replicates 8 --d1-games 8192 \
  >> "$run/launcher.log" 2>&1
