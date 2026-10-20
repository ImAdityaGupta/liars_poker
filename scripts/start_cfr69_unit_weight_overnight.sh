#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_unit_weight_overnight_20261015
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
python_bin=/venv/main/bin/python
mkdir -p "$root"
case ${1:-} in
train)
  if ! tmux has-session -t cfr69_unit_overnight_train 2>/dev/null; then
    tmux new-session -d -s cfr69_unit_overnight_train "$python_bin -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_unit_weight_overnight_arms.json --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json --edge-target 200000 >> '$root/rotation.log' 2>&1"
  fi
  if ! tmux has-session -t cfr69_unit_overnight_publish 2>/dev/null; then
    tmux new-session -d -s cfr69_unit_overnight_publish "$python_bin -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root '$eval_root' >> '$root/publisher.log' 2>&1"
  fi
  ;;
dashboard)
  mkdir -p artifacts/cfr69_allocation_calibration_20261014
  tmux has-session -t cfr69_calibration_dashboard 2>/dev/null && tmux kill-session -t cfr69_calibration_dashboard
  tmux new-session -d -s cfr69_calibration_dashboard "$python_bin -u scripts/monitor_cfr69_allocation_calibration.py --root artifacts/cfr69_allocation_calibration_20261014 --training-root artifacts/cfr69_allocation_screen_20261014 --extra-training-root artifacts/cfr69_expansion_fit_screen_mirror_20261014 --extra-training-root artifacts/cfr69_regret_weight_stage_a_20261015 --extra-training-root '$root' --port 18783 >> artifacts/cfr69_allocation_calibration_20261014/dashboard.log 2>&1"
  ;;
*) echo 'Usage: start_cfr69_unit_weight_overnight.sh train|dashboard' >&2; exit 2 ;;
esac
