#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo 'Usage: start_cfr_plus_69_edge_allocation.sh RUN_ROOT EVAL_HOST EVAL_PORT SSH_KEY EVAL_ROOT' >&2
  exit 2
fi
root=$1
python_bin=${PYTHON:-/venv/main/bin/python}
mkdir -p "$root"
if ! tmux has-session -t cfr69_edge_publish 2>/dev/null; then
  tmux new-session -d -s cfr69_edge_publish \
    "cd /root/liars_poker && exec '$python_bin' -u scripts/publish_cfr_plus_69_edge_allocation.py --run-root '$root' --eval-host '$2' --eval-port '$3' --ssh-key '$4' --eval-root '$5' >> '$root/publisher.log' 2>&1"
fi
if ! tmux has-session -t cfr69_edge_train 2>/dev/null; then
  tmux new-session -d -s cfr69_edge_train \
    "cd /root/liars_poker && exec '$python_bin' -u scripts/queue_cfr_plus_69_edge_allocation.py --run-root '$root' >> '$root/rotation.log' 2>&1"
fi
echo "Rotation: tmux attach -t cfr69_edge_train; graceful pause: touch '$root/PAUSE'"
