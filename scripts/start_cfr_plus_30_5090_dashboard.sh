#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker_20261001
run_name=cfr30_5090_inverse_rebalanced_20261006
session=cfr30_5090_dashboard
log=/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations/dashboard.log

if tmux has-session -t "$session" 2>/dev/null; then
  echo "$session is already running"
  exit 0
fi
mkdir -p "$(dirname "$log")"
tmux new-session -d -s "$session" \
  "cd '$repo' && .venv/bin/python -u scripts/monitor_cfr_plus_30_5090.py --run-name '$run_name' --port 8774 >> '$log' 2>&1"
echo "Started $session; log: $log"
