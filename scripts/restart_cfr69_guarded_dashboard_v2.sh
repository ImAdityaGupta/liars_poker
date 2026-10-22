#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_first_response_v2_20261020
tmux kill-session -t cfr69_guarded_dashboard_v2 2>/dev/null || true
sleep 1
tmux new-session -d -s cfr69_guarded_dashboard_v2 \
  "/venv/main/bin/python -u scripts/monitor_cfr69_guarded_resolve.py --run-root '$run' --port 18785 >> '$run/dashboard.log' 2>&1"
echo 'V2 dashboard restarted; experiment worker was not touched'
