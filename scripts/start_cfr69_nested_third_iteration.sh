#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
table=$root/leaf_table_r2_full_16
solve=$root/solve_m03
evaluation=$root/evaluation_m03
mkdir -p "$table" "$solve" "$evaluation" "$root/snapshot_sweep"

tmux respawn-window -k -t cfr69_nested_dashboard:0 \
  "/venv/main/bin/python -u scripts/monitor_cfr69_nested_meta.py --run-root $root --table-dir $table --solve-dir $solve --evaluation-dir $evaluation --port 18789"

if [[ ! -f "$table/progress.json" ]]; then
  /venv/main/bin/python -u scripts/build_cfr69_nested_full_d1_column.py \
    --blueprint "$blueprint" --snapshot "$root/solve_m02/snapshot_01000" \
    --base-table "$root/leaf_table_bj_16" --output "$table" \
    --reps 16 --initialize-only >> "$table/run.log" 2>&1
fi
if [[ ! -f "$table/metrics.json" ]]; then
  /venv/main/bin/python -u scripts/parallel_build_cfr69_nested_full_d1.py \
    --blueprint "$blueprint" --snapshot "$root/solve_m02/snapshot_01000" \
    --base-table "$root/leaf_table_bj_16" --output "$table" \
    --reps 16 --workers 8 --checkpoint-every 5 \
    --responder-cache-size 50000 --later-choice-cache-size 50000 \
    --draw-device cpu >> "$table/run.log" 2>&1
fi

if [[ ! -f "$solve/snapshot_02000/complete.json" ]]; then
  resume_args=()
  if [[ -f "$solve/checkpoint.pt" ]]; then
    resume_args+=(--resume)
  fi
  /venv/main/bin/python -u scripts/run_cfr69_nested_table_first.py \
    --blueprint "$blueprint" --table "$root/leaf_table_bj_16" \
    --extra-column "$root/leaf_table_r1_full_16/values.npy" \
    --extra-column "$table/values.npy" --output "$solve" \
    --roots-per-player 131072000 --batch 32768 --microbatches-per-iteration 2 \
    --value-batch 500000 --seed 778 --checkpoint-every 50 \
    --log-every 5 --snapshot-every 200 "${resume_args[@]}" \
    >> "$solve/run.log" 2>&1
fi

if [[ ! -f "$root/snapshot_sweep/score_m03_02000_r8_g8192.json" ]]; then
  /venv/main/bin/python -u scripts/rescore_cfr69_nested_snapshots.py \
    --blueprint "$blueprint" --run-root "$root" --solve-dir "$solve" \
    --meta-iteration 3 --replicates 8 --games 8192 \
    --max-iteration 2000 --snapshot-every 200 \
    >> "$root/snapshot_sweep/run_m03.log" 2>&1
fi

if [[ ! -f "$evaluation/metrics.json" ]]; then
  /venv/main/bin/python -u scripts/evaluate_cfr69_nested_first.py \
    --blueprint "$blueprint" --j-policy "$j_policy" \
    --snapshot "$solve/snapshot_02000" --output "$evaluation" \
    --games 262144 --batch 2048 --seed 20261021 \
    --d1-replicates 64 --d1-games 8192 \
    >> "$evaluation/run.log" 2>&1
fi
/venv/main/bin/python -u scripts/promote_cfr69_nested_final_score.py \
  --trend "$root/snapshot_sweep/trend.json" \
  --metrics "$evaluation/metrics.json" --meta-iteration 3 \
  >> "$evaluation/run.log" 2>&1
