#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
test -f artifacts/pbs55_20261105/main/PAUSE
if pgrep -f '^/venv/main/bin/python scripts/run_pbs55.py' >/dev/null; then
  echo 'Training has not exited yet' >&2
  exit 1
fi
if tmux has-session -t pbs55_depth_compare 2>/dev/null; then
  echo 'Comparison is already running' >&2
  exit 1
fi
if tmux has-session -t pbs55_monitor 2>/dev/null; then tmux kill-session -t pbs55_monitor; fi
tmux new-session -d -s pbs55_monitor '/venv/main/bin/python scripts/monitor_pbs55.py --out artifacts/pbs55_20261105/main --port 18810'
tmux new-session -d -s pbs55_depth_compare '/venv/main/bin/python scripts/run_pbs55_depth_comparison.py --games 512 --cohort 128 > artifacts/pbs55_depth_comparison_20261106/run.log 2>&1'
tmux list-sessions
