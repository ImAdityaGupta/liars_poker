#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run_root=artifacts/cfr69_opening_rollout_bench_20261020
output="$run_root/table_depth1_R0_grouped_h32_8"
mkdir -p "$output"
if tmux has-session -t cfr69_r0_grouped 2>/dev/null; then
    echo "cfr69_r0_grouped is already running"
    exit 1
fi
tmux new-session -d -s cfr69_r0_grouped \
    "cd /root/liars_poker && /venv/main/bin/python -u scripts/collect_cfr69_opening_table_batched.py --base $run_root/base_policy --depth1-responder --batch-responder --responder-history-batch-size 32 --opening-stop 69 --reps 8 --output $output > $output/run.log 2>&1"
echo "$output"
