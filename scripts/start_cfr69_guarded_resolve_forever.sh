#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_first_response_v2_20261020
if tmux has-session -t cfr69_guarded_resolve_forever 2>/dev/null; then
  echo 'Unbounded worker already running' >&2
  exit 2
fi
tmux kill-session -t cfr69_guarded_resolve_v2 2>/dev/null || true
tmux kill-session -t cfr69_guarded_dashboard_v2 2>/dev/null || true
tmux new-session -d -s cfr69_guarded_resolve_forever \
  "CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_RESUME=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
tmux new-session -d -s cfr69_guarded_dashboard_forever \
  "/venv/main/bin/python -u scripts/monitor_cfr69_guarded_resolve.py --run-root '$run' --port 18785 >> '$run/dashboard.log' 2>&1"
echo 'Unbounded run resumed from saved iteration; no deadline; VM unchanged'
