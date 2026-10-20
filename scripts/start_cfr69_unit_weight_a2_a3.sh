#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_unit_weight_overnight_20261015
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
python_bin=/venv/main/bin/python

case ${1:-} in
worker)
  if tmux has-session -t cfr69_unit_overnight_train 2>/dev/null; then
    echo 'Original nine-arm queue is still running' >&2
    exit 1
  fi
  for arm in A2_L10 A3_F48; do
    test -f "$root/$arm/latest_checkpoint.pt.zst"
    jq -e '.iteration >= 5000' "$root/$arm/summary.json" >/dev/null
  done
  rm -f "$root/PAUSE"
  for arm in A2_L10 A3_F48; do
    "$python_bin" -u scripts/queue_cfr69_allocation_screen.py \
      --root "$root" --recipes scripts/cfr69_unit_weight_overnight_arms.json \
      --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json \
      --edge-target 200000 --arm "$arm" --start-iteration 5000 --max-rounds 3
  done
  ;;
train)
  if ! tmux has-session -t cfr69_unit_a2_a3 2>/dev/null; then
    tmux new-session -d -s cfr69_unit_a2_a3 \
      "bash scripts/start_cfr69_unit_weight_a2_a3.sh worker >> '$root/continuation.log' 2>&1"
  fi
  if ! tmux has-session -t cfr69_unit_overnight_publish 2>/dev/null; then
    tmux new-session -d -s cfr69_unit_overnight_publish \
      "$python_bin -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root '$eval_root' >> '$root/publisher.log' 2>&1"
  fi
  ;;
*) echo 'Usage: start_cfr69_unit_weight_a2_a3.sh train|worker' >&2; exit 2 ;;
esac
