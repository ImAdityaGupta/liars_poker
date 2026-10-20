#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "Usage: $0 RUN_ROOT EVAL_HOST EVAL_PORT SSH_KEY EVAL_ROOT" >&2
  exit 2
fi

run_root=$1
eval_host=$2
eval_port=$3
ssh_key=$4
eval_root=$5
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
if tmux has-session -t cfr69_lr_continue 2>/dev/null; then
  echo "Continuation queue already exists" >&2
  exit 1
fi
tmux new-session -d -s cfr69_lr_continue \
  "cd '$repo' && /venv/main/bin/python -u scripts/queue_cfr_plus_69_lr_continuations.py --run-root '$run_root' --eval-host '$eval_host' --eval-port '$eval_port' --ssh-key '$ssh_key' --eval-root '$eval_root' >> '$run_root/continuation_queue.log' 2>&1"
echo "Continuation queue: tmux attach -t cfr69_lr_continue"
