#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
python_bin=/venv/main/bin/python
root=/root/liars_poker/artifacts/cfr69_regret_weight_stage_a_20261015

while tmux has-session -t cfr69_stage_a_train 2>/dev/null; do
  sleep 5
done

if [[ -f "$root/PAUSE" ]]; then
  exit 0
fi

for arm in W1-8 Wsqrt-8 W1-42; do
  ready="$root/$arm/snapshots/00002500i/READY.json"
  checkpoint="$root/$arm/latest_checkpoint.pt.zst"
  if [[ ! -f "$ready" || ! -f "$checkpoint" ]]; then
    echo "Cannot continue: $arm has not completed iteration 2500" >&2
    exit 1
  fi
done

tmux new-session -d -s cfr69_stage_a_train \
  "$python_bin -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_regret_weight_stage_a_arms.json --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json --edge-target 200000 --start-iteration 2500 --block-iterations 2500 --snapshot-iterations 2500 >> '$root/rotation.log' 2>&1"
