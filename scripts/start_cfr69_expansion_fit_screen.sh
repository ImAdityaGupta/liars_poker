#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
python_bin=/venv/main/bin/python
root=/root/liars_poker/artifacts/cfr69_expansion_fit_screen_20261014
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
mkdir -p "$root"
if ! tmux has-session -t cfr69_fit_publish 2>/dev/null; then
  tmux new-session -d -s cfr69_fit_publish "$python_bin -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_screen_publish --eval-root '$eval_root' --monitor-host 175.155.64.241 --monitor-port 19239 --monitor-root /root/liars_poker/artifacts/cfr69_expansion_fit_screen_mirror_20261014 >> '$root/publisher.log' 2>&1"
fi
if ! tmux has-session -t cfr69_fit_train 2>/dev/null; then
  tmux new-session -d -s cfr69_fit_train "$python_bin -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_expansion_fit_arms.json --calibration artifacts/cfr69_expansion_fit_pilot_20261014/calibration.json --edge-target 200000 >> '$root/rotation.log' 2>&1"
fi
