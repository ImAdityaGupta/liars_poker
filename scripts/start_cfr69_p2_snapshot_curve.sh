#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
root=artifacts/cfr69_p2_nested_meta_20261023
/venv/main/bin/python -u scripts/rescore_cfr69_p2_snapshots.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --run-root artifacts/cfr69_nested_meta_20261021 \
  --experiment-root "$root" --meta 1 \
  > "$root/evaluation_q01/checkpoint_curve.launch.log" 2>&1
