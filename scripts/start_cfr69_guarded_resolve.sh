#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_first_response_run_20261020
mkdir -p "$run"
if tmux has-session -t cfr69_guarded_resolve 2>/dev/null; then
  echo 'cfr69_guarded_resolve already exists' >&2
  exit 2
fi
if ! tmux has-session -t cfr69_guarded_dashboard 2>/dev/null; then
  tmux new-session -d -s cfr69_guarded_dashboard \
    "/venv/main/bin/python -u scripts/monitor_cfr69_guarded_resolve.py --run-root '$run' --port 18785 >> '$run/dashboard.log' 2>&1"
fi
tmux new-session -d -s cfr69_guarded_resolve \
  "/venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
echo "started cfr69_guarded_resolve; dashboard on 127.0.0.1:18785"
