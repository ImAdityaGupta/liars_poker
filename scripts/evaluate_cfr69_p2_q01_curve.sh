#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

root=artifacts/cfr69_p2_nested_meta_20261023
curve=$root/evaluation_q01/checkpoint_curve
mkdir -p "$curve"
for update in $(seq 200 200 2000); do
  printf -v tag '%05d' "$update"
  output=$curve/snapshot_$tag
  if [[ -f "$output/metrics.json" ]]; then
    continue
  fi
  echo "Scoring Q01 snapshot $tag on 16,384 matched deals" >> "$curve/run.log"
  /venv/main/bin/python -u scripts/evaluate_cfr69_p2_first_crossplay.py \
    --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
    --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
    --m10-snapshot artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
    --p2-snapshot "$root/solve_q01/snapshot_$tag" \
    --output "$output" --games 16384 --batch 1024 \
    --seed 20261111 --device cpu >> "$curve/run.log" 2>&1
done
