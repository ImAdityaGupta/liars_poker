#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_v_screen_20261026
mkdir -p "$root"
if ! tmux has-session -t cfr69_v_dashboard 2>/dev/null; then
    tmux new-session -d -s cfr69_v_dashboard "/venv/main/bin/python -u scripts/monitor_cfr69_v_screen.py --root $root --port 18799 >> $root/dashboard.log 2>&1"
fi
if ! tmux has-session -t cfr69_v_screen 2>/dev/null; then
    tmux new-session -d -s cfr69_v_screen "flock -n $root/run.lock /venv/main/bin/python -u scripts/run_cfr69_v_screen.py --root $root >> $root/run.log 2>&1"
fi
