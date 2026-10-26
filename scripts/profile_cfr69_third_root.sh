#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_third_meta_diagnostics_20261023
mkdir -p "$root"
cat > "$root/one_root.json" <<'JSON'
{"results":{"B":{"roots":[{"history":[10,25,31,32],"mass":1.0}]}}}
JSON
for batch in 32768 65536 131072; do
  target="$root/batch_$batch"
  if test -f "$target/status.json"; then
    echo "Already ran batch $batch"
    continue
  fi
  common=(
    --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy
    --j-policy artifacts/cfr69_opening_rollout_bench_20261020/j_policy
    --snapshot artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000
    --r7-snapshot artifacts/cfr69_nested_meta_20261021/solve_m07/snapshot_02000
    --start-sparse artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500
    --response-source artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500
    --discovery "$root/one_root.json"
    --output "$target"
    --device cuda --new-roots 1 --refresh-roots 0
    --reps 4 --heldout-reps 8 --cfr-iterations 500
    --guard-tolerance 0.002 --snapshot-every 100
    --seed 20261023 --value-batch "$batch"
  )
  echo "Profiling batch $batch"
  if test "$batch" = 32768; then
    /venv/main/bin/python -m cProfile -o "$root/baseline.prof" \
      scripts/run_cfr69_third_meta_round.py "${common[@]}" \
      > "$root/baseline.log" 2>&1
  else
    /venv/main/bin/python scripts/run_cfr69_third_meta_round.py \
      "${common[@]}" > "$root/batch_$batch.log" 2>&1
  fi
done
