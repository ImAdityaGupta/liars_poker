#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

python_bin=/venv/main/bin/python
run=artifacts/cfr69_fixed_third_20261022/coverage_run
base=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
m08=artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000
m07=artifacts/cfr69_nested_meta_20261021/solve_m07/snapshot_02000
mkdir -p "$run"

"$python_bin" -u scripts/discover_cfr69_third_roots.py \
  --blueprint "$base" --j-policy "$j" --snapshot "$m08" \
  --r7-snapshot "$m07" --output "$run/discovery.json" \
  --opponents B J R7 --games 65536 --r7-games 8192 \
  --batch 4096 --device cuda --seed 20261022 \
  > "$run/discovery.log" 2>&1

"$python_bin" -u scripts/run_cfr69_fixed_third_batch.py \
  --blueprint "$base" --j-policy "$j" --snapshot "$m08" \
  --r7-snapshot "$m07" --discovery "$run/discovery.json" \
  --output "$run" --max-roots 500 --max-hours 8 \
  --reps 4 --heldout-reps 8 --cfr-iterations 500 \
  --eval-every 100 --games 131072 --device cuda --seed 20261022 \
  > "$run/batch.log" 2>&1

"$python_bin" -u scripts/finalize_cfr69_fixed_third.py \
  --run "$run" --blueprint "$base" --j-policy "$j" \
  --snapshot "$m08" --games 131072 \
  --d1-replicates 8 --d1-games 8192 \
  > "$run/final_evaluation.log" 2>&1
