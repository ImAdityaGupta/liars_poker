#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
run=${1:-/root/liars_poker/artifacts/cfr_plus_69_sparse_adaptive/20261013-024345}
python=${PYTHON:-/venv/main/bin/python}
session=cfr69_dashboard

if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session already running"
    exit 0
fi

tmux new-session -d -s "$session" \
    "$python -u scripts/monitor_cfr_plus_69_sparse_adaptive.py --run-dir '$run' --port 18781 >> '$run/dashboard.log' 2>&1"
echo "Started $session on VM loopback port 18781"
