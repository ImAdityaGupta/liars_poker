#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
output=artifacts/cfr69_average_weight_study_20261016
python_bin=/venv/main/bin/python

if [[ ${1:-} == worker ]]; then
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py evaluate \
        --output "$output" --arms W P U --eval-steps 5000 --games 65000 --device cuda
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py evaluate \
        --output "$output" --arms W P U --eval-steps 1000 2000 --games 10000 --device cuda
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py report --output "$output"
    exit
fi

if tmux has-session -t cfr69_average_weight_eval 2>/dev/null; then
    echo "Wait for the initial evaluator session before starting this extension" >&2
    exit 1
fi
tmux new-session -d -s cfr69_average_weight_eval_extended \
    "bash scripts/start_cfr69_average_weight_eval_extended.sh worker >> '$output/evaluate_extended.log' 2>&1"
echo "Started extended scoring in tmux: cfr69_average_weight_eval_extended"
echo "Log: $output/evaluate_extended.log"
