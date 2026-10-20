#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
python_bin=/venv/main/bin/python
root=/root/liars_poker/artifacts/cfr69_allocation_screen_20261014
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
case ${1:-} in
trainer)
  mkdir -p "$root"
  if ! tmux has-session -t cfr69_screen_publish 2>/dev/null; then
    tmux new-session -d -s cfr69_screen_publish "$python_bin -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root '$eval_root' >> '$root/publisher.log' 2>&1"
  fi
  if ! tmux has-session -t cfr69_screen_train 2>/dev/null; then
    tmux new-session -d -s cfr69_screen_train "$python_bin -u scripts/queue_cfr69_allocation_screen.py --root '$root' --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json --edge-target 200000 >> '$root/rotation.log' 2>&1"
  fi
  ;;
evaluator)
  if ! tmux has-session -t cfr69_call_queue 2>/dev/null; then
    tmux new-session -d -s cfr69_call_queue "$python_bin -u scripts/evaluate_cfr_plus_69_depth1_call_queue.py --root '$eval_root' --continuous >> '$eval_root/depth1_call.log' 2>&1"
  fi
  ;;
dashboard)
  if tmux has-session -t cfr69_calibration_dashboard 2>/dev/null; then
    tmux kill-session -t cfr69_calibration_dashboard
  fi
  tmux new-session -d -s cfr69_calibration_dashboard "$python_bin -u scripts/monitor_cfr69_allocation_calibration.py --root artifacts/cfr69_allocation_calibration_20261014 --training-root '$root' --extra-training-root artifacts/cfr69_expansion_fit_screen_mirror_20261014 --port 18783 >> artifacts/cfr69_allocation_calibration_20261014/dashboard.log 2>&1"
  ;;
*) echo 'Usage: start_cfr69_allocation_screen.sh trainer|evaluator|dashboard' >&2; exit 2 ;;
esac
