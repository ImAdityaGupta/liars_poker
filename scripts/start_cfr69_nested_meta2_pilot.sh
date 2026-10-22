#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
final_score=$root/snapshot_sweep/score_m01_01000_r64_g8192.json
while [[ ! -f "$final_score" ]]; do sleep 5; done
pilot=$root/leaf_table_r1_full_pilot
mkdir -p "$pilot"
exec /venv/main/bin/python -u scripts/build_cfr69_nested_full_d1_column.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --snapshot "$root/solve/snapshot_01000" \
  --base-table "$root/leaf_table_bj_16" \
  --output "$pilot" --reps 16 --indices 0 20000 52393 \
  --checkpoint-every 1 >> "$pilot/run.log" 2>&1
