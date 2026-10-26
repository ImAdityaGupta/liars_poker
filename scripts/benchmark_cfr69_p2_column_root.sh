#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
snapshot=artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
root=artifacts/cfr69_p2_prefetch_profile_20261023
mkdir -p "$root"
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_prefetch.py \
  --blueprint "$blueprint" --snapshot "$snapshot" --histories 512 \
  > "$root/prefetch.jsonl" 2>&1
for batch in 32 256; do
  /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
    --blueprint "$blueprint" --snapshot "$snapshot" \
    --base-table "$base_table" --output "$root/root0_batch$batch" \
    --indices 0 --reps 1 --workers 1 --worker-id 0 \
    --checkpoint-every 1 --prefetch-histories "$batch" \
    > "$root/root0_batch$batch.log" 2>&1
done
