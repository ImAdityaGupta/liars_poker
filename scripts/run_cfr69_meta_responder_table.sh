#!/usr/bin/env bash
set -euo pipefail
meta_index="${1:?usage: run_cfr69_meta_responder_table.sh META_INDEX}"
printf -v meta_label '%02d' "$meta_index"
response_index=$((meta_index + 1))
run_root=/root/liars_poker/artifacts/cfr69_meta_20261020
data_root=/root/liars_poker/artifacts/cfr69_opening_rollout_bench_20261020
session="cfr69_meta_r${response_index}"
policy="$run_root/iteration_${meta_label}/opening_policy.npy"
output="$run_root/table_R${response_index}_grouped_h32_8"
mkdir -p "$output"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session is already running"
    exit 1
fi
tmux new-session -d -s "$session" \
    "cd /root/liars_poker && /venv/main/bin/python -u scripts/collect_cfr69_opening_table_batched.py --base $data_root/base_policy --depth1-responder --batch-responder --responder-history-batch-size 32 --opening-policy $policy --opening-stop 69 --reps 8 --output $output > $output/run.log 2>&1"
echo "$output"
