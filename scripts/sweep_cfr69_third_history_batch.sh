#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_third_meta_diagnostics_20261023
for history_batch in 64 128; do
  target="$root/history_$history_batch"
  /venv/main/bin/python scripts/run_cfr69_third_meta_round.py \
    --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
    --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
    --snapshot artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000 \
    --r7-snapshot artifacts/cfr69_nested_meta_20261021/solve_m07/snapshot_02000 \
    --start-sparse artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500 \
    --response-source artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500 \
    --discovery "$root/one_root.json" --output "$target" \
    --device cuda --new-roots 1 --refresh-roots 0 \
    --reps 4 --heldout-reps 8 --cfr-iterations 500 \
    --guard-tolerance 0.002 --snapshot-every 100 \
    --seed 20261023 --value-batch 131072 \
    --history-batch-size "$history_batch" \
    > "$root/history_$history_batch.log" 2>&1
  echo "Finished history batch $history_batch"
done
