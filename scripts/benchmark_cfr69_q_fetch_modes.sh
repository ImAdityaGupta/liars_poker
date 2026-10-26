#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_p2_q_fetch_pilot_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
mkdir -p "$root"
for mode in original vectorized; do
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column_fast.py \
    --blueprint "$blueprint" --snapshot "$snapshot" \
    --base-table "$base_table" --output "$root/$mode" \
    --indices 198 1000 --reps 1 --workers 1 --checkpoint-every 1 \
    --fetch-mode "$mode" --max-batch-histories 4096 \
    > "$root/$mode.log" 2>&1
done
/venv/main/bin/python scripts/compare_cfr69_q_fetch_modes.py \
  "$root/original" "$root/vectorized"
