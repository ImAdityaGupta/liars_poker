#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker

root=artifacts/cfr69_q_perf_sweep_20261023
mkdir -p "$root"
/venv/main/bin/python -m py_compile \
  scripts/build_cfr69_p2_p1_d1_column.py scripts/sweep_cfr69_q_column_perf.py
/venv/main/bin/python -u scripts/sweep_cfr69_q_column_perf.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --snapshot artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000 \
  --m-snapshot artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000 \
  --base-table artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16 \
  --output "$root/cases" --pilot-index 198 --production-index 198 \
  --repeats 2 --production-reps 16 --top 3 \
  2>&1 | tee "$root/sweep.log"
