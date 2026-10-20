#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
python_bin=/venv/main/bin/python
sweep=artifacts/cfr69_o4_schedule_sweep_20261016
reference=artifacts/cfr69_average_weight_study_20261016

if [[ ${1:-} == worker ]]; then
    test -f "$reference/frozen_input.pt"
    test -f "$reference/fits/W/READY.json"
    test -f "$reference/evaluations/W/05000/games.jsonl"
    mkdir -p "$sweep"
    for peak in 1000 300 100; do
        for steps in 1000 2000 5000; do
            name=$(printf 'p%04d_s%04d' "$peak" "$steps")
            if [[ $name == p1000_s5000 ]]; then
                continue
            fi
            output="$sweep/$name"
            mkdir -p "$output"
            if [[ ! -L "$output/frozen_input.pt" ]]; then
                ln -s "$(realpath "$reference/frozen_input.pt")" "$output/frozen_input.pt"
            fi
            lr=$(awk -v peak="$peak" 'BEGIN { printf "%.7f", peak / 1000000 }')
            echo "[sweep] fitting $name peak_lr=$lr steps=$steps"
            "$python_bin" -u scripts/run_cfr69_average_weight_study.py fit \
                --output "$output" --device cuda --arms W --steps "$steps" \
                --peak-lr "$lr" --end-lr 0.00001 --batch-size 16384 --threads 2
            echo "[sweep] evaluating $name"
            "$python_bin" -u scripts/run_cfr69_average_weight_study.py evaluate \
                --output "$output" --device cuda --arms W --eval-steps "$steps" \
                --games 20000 --seed 417
            "$python_bin" -u scripts/run_cfr69_o4_schedule_sweep.py \
                --sweep "$sweep" --reference "$reference" --games 20000 > "$sweep/report.log"
            echo "[sweep] complete $name"
        done
    done
    echo "[sweep] all eight arms complete"
    exit
fi

mkdir -p "$sweep"
if tmux has-session -t cfr69_o4_schedule_sweep 2>/dev/null; then
    echo "O4 schedule sweep is already running" >&2
    exit 1
fi
tmux new-session -d -s cfr69_o4_schedule_sweep \
    "bash scripts/start_cfr69_o4_schedule_sweep.sh worker >> '$sweep/run.log' 2>&1"
echo "Started O4 schedule sweep in tmux: cfr69_o4_schedule_sweep"
echo "Log: $sweep/run.log"
