#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_first_response_v2_20261020
mkdir -p "$run"
if tmux has-session -t cfr69_guarded_resolve_v2 2>/dev/null; then
  echo 'V2 worker already running' >&2
  exit 2
fi
tmux kill-session -t cfr69_guarded_resolve_fixed 2>/dev/null || true
tmux kill-session -t cfr69_guarded_dashboard_fixed 2>/dev/null || true
tmux new-session -d -s cfr69_guarded_resolve_v2 \
  "CFR69_RUN='$run' CFR69_DEADLINE_UTC='2026-10-20T16:33:28.616242+00:00' /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
tmux new-session -d -s cfr69_guarded_dashboard_v2 \
  "/venv/main/bin/python -u scripts/monitor_cfr69_guarded_resolve.py --run-root '$run' --port 18785 >> '$run/dashboard.log' 2>&1"
echo 'V2 guarded run started; original deadline retained; dashboard port 18785'
