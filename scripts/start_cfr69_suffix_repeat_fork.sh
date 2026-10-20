#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_suffix_repeat_fork_20261018
mkdir -p "$root"
if tmux has-session -t cfr69_suffix_repeat_train 2>/dev/null; then
  echo 'cfr69_suffix_repeat_train already exists'
  exit 0
fi
tmux new-session -d -s cfr69_suffix_repeat_train \
  "PYTHON=/venv/main/bin/python /venv/main/bin/python -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_suffix_repeat_fork_arms.json --start-iteration 46336 --block-iterations 128 --snapshot-iterations 128 --resume-each-arm --arm S8X2 >> '$root/rotation.log' 2>&1"
echo 'Started cfr69_suffix_repeat_train; create PAUSE in the run root to stop after the current child exits.'
