#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
output=artifacts/cfr69_average_weight_study_20261016
source=artifacts/cfr69_unit_weight_overnight_20261015/A2_L3_FORK/latest_checkpoint.pt.zst
python_bin=/venv/main/bin/python

if [[ ${1:-} == worker ]]; then
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py prepare \
        --source "$source" --output "$output"
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py fit \
        --output "$output" --device cuda --steps 5000 --batch-size 16384 --threads 2
    exit
fi

test -f "$source"
mkdir -p "$output"
if tmux has-session -t cfr69_average_weight_study 2>/dev/null; then
    echo "Study session already exists: cfr69_average_weight_study"
    exit 1
fi
tmux new-session -d -s cfr69_average_weight_study \
    "bash scripts/start_cfr69_average_weight_study.sh worker >> '$output/run.log' 2>&1"
echo "Started study in tmux: cfr69_average_weight_study"
echo "Log: $output/run.log"
