#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
output=artifacts/cfr69_average_weight_study_20261016
python_bin=/venv/main/bin/python

if [[ ${1:-} == worker ]]; then
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py evaluate \
        --output "$output" --arms W P U --eval-steps 5000 --games 10000 --device cuda
    "$python_bin" -u scripts/run_cfr69_average_weight_study.py report --output "$output"
    exit
fi

for arm in W P U; do
    test -f "$output/fits/$arm/READY.json"
done
if tmux has-session -t cfr69_average_weight_eval 2>/dev/null; then
    echo "Evaluator session already exists: cfr69_average_weight_eval"
    exit 1
fi
tmux new-session -d -s cfr69_average_weight_eval \
    "bash scripts/start_cfr69_average_weight_eval.sh worker >> '$output/evaluate.log' 2>&1"
echo "Started scoring in tmux: cfr69_average_weight_eval"
echo "Log: $output/evaluate.log"
