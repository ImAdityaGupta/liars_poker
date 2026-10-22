#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

# The listed M04 worker PIDs were suspended for this evaluation. Always resume
# them, including if the evaluator fails. This launcher is for one VM session.
resume_pids=("$@")
resume_workers() {
  if (( ${#resume_pids[@]} )); then
    kill -CONT "${resume_pids[@]}" 2>/dev/null || true
  fi
}
trap resume_workers EXIT

output=artifacts/cfr69_nested_meta_20261021/p2_m03_crossplay_20261022
mkdir -p "$output"
/venv/main/bin/python -u scripts/evaluate_cfr69_nested_p2.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  --p1-snapshot artifacts/cfr69_nested_meta_20261021/solve_m03/snapshot_02000 \
  --p2-export artifacts/cfr69_nested_meta_20261021/p2_m03_export \
  --run-root artifacts/cfr69_nested_meta_20261021 \
  --output "$output" --games 32768 --batch 1024 --seed 20261025 \
  > "$output/run.log" 2>&1
