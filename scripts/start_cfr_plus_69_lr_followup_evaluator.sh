#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 EVAL_ROOT" >&2
  exit 2
fi

root=$1
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
mkdir -p "$root"
if ! tmux has-session -t cfr69_lr_select 2>/dev/null; then
  tmux new-session -d -s cfr69_lr_select \
    "cd '$repo' && /venv/main/bin/python -u scripts/select_cfr_plus_69_lr_continuations.py --root '$root' >> '$root/continuation_selector.log' 2>&1"
fi
if tmux has-session -t cfr69_lr_dashboard 2>/dev/null; then
  tmux kill-session -t cfr69_lr_dashboard
fi
tmux new-session -d -s cfr69_lr_dashboard \
  "cd '$repo' && /venv/main/bin/python -u scripts/monitor_cfr_plus_69_lr_screen.py --root '$root' --port 18782 >> '$root/dashboard.log' 2>&1"
echo "Selector: tmux attach -t cfr69_lr_select"
echo "Dashboard: http://127.0.0.1:18782/"
