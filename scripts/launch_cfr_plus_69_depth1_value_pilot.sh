#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
output=$repo/artifacts/cfr69_depth1_value_pilot
mkdir -p "$output"
if tmux has-session -t cfr69_depth1_value 2>/dev/null; then
  echo "Pilot session already exists" >&2
  exit 1
fi
tmux new-session -d -s cfr69_depth1_value \
  "cd '$repo' && /venv/main/bin/python -u scripts/run_cfr_plus_69_depth1_value_pilot.py --target '$repo/artifacts/cfr69_lr_screen_eval/opponents/J' --responder '$repo/artifacts/cfr69_depth1_value_source/policy' --output '$output' --fit-minutes 5 --games 2000 --eval-budget-seconds 600 >> '$output/run.log' 2>&1"
echo "Pilot: tmux attach -t cfr69_depth1_value"
