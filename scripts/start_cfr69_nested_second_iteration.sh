#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
pilot=$root/leaf_table_r1_full_pilot
table=$root/leaf_table_r1_full_16
solve=$root/solve_m02
evaluation=$root/evaluation_m02
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy

while [[ ! -f "$pilot/metrics.json" ]]; do
  if ! tmux has-session -t cfr69_nested_meta2_pilot 2>/dev/null; then
    echo 'Full-responder pilot ended without metrics' >&2
    exit 1
  fi
  sleep 10
done

mkdir -p "$table" "$solve" "$evaluation"
tmux respawn-window -k -t cfr69_nested_dashboard:0 \
  "/venv/main/bin/python -u scripts/monitor_cfr69_nested_meta.py --run-root $root --table-dir $table --solve-dir $solve --evaluation-dir $evaluation --port 18789"

if [[ ! -f "$table/metrics.json" ]]; then
  /venv/main/bin/python -u scripts/parallel_build_cfr69_nested_full_d1.py \
    --blueprint "$blueprint" --snapshot "$root/solve/snapshot_01000" \
    --base-table "$root/leaf_table_bj_16" --output "$table" \
    --reps 16 --workers 8 --checkpoint-every 5 \
    --responder-cache-size 50000 --later-choice-cache-size 50000 \
    --draw-device cpu \
    >> "$table/run.log" 2>&1
fi

tmux new-session -d -s cfr69_nested_meta2_scores \
  "/venv/main/bin/python -u scripts/rescore_cfr69_nested_snapshots.py --blueprint $blueprint --run-root $root --solve-dir $solve --meta-iteration 2 --replicates 8 --games 8192 --follow >> $root/snapshot_sweep/run_m02.log 2>&1"

/venv/main/bin/python -u scripts/run_cfr69_nested_table_first.py \
  --blueprint "$blueprint" --table "$root/leaf_table_bj_16" \
  --extra-column "$table/values.npy" --output "$solve" \
  --roots-per-player 32768000 --batch 32768 --value-batch 500000 \
  --seed 777 --checkpoint-every 50 --log-every 5 --snapshot-every 100 \
  >> "$solve/run.log" 2>&1

while tmux has-session -t cfr69_nested_meta2_scores 2>/dev/null; do sleep 10; done
grep -q '"status": "complete"' "$root/snapshot_sweep/progress.json"

/venv/main/bin/python -u scripts/evaluate_cfr69_nested_first.py \
  --blueprint "$blueprint" --j-policy "$j_policy" \
  --snapshot "$solve/snapshot_01000" --output "$evaluation" \
  --games 262144 --batch 2048 --seed 20261021 \
  --d1-replicates 64 --d1-games 8192 \
  >> "$evaluation/run.log" 2>&1

/venv/main/bin/python -u scripts/promote_cfr69_nested_final_score.py \
  --trend "$root/snapshot_sweep/trend.json" \
  --metrics "$evaluation/metrics.json" --meta-iteration 2 \
  >> "$evaluation/run.log" 2>&1
