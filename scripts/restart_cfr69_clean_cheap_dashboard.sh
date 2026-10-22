#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_first_response_clean_cheap_20261021
tmux kill-session -t cfr69_guarded_clean_cheap_dashboard 2>/dev/null || true
tmux new-session -d -s cfr69_guarded_clean_cheap_dashboard \
  "/venv/main/bin/python -u scripts/monitor_cfr69_clean_cheap.py --run-root '$run' --port 18787 >> '$run/dashboard.log' 2>&1"
echo 'Clean cheap dashboard restarted on port 18787; worker unchanged'
