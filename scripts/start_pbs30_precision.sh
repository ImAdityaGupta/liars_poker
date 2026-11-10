#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs30.py
if tmux has-session -t pbs30_precision 2>/dev/null; then
  echo 'Precision queue already exists; refusing duplicate launch.'
  exit 1
fi
tmux new-session -d -s pbs30_precision 'cd /root/liars_poker && exec /venv/main/bin/python -u scripts/run_pbs30_eval_precision.py >> artifacts/pbs30_20261104/main/precision_eval.log 2>&1'
tmux kill-session -t pbs30_monitor
tmux new-session -d -s pbs30_monitor 'cd /root/liars_poker && exec /venv/main/bin/python -u scripts/monitor_pbs30.py --port 18808 >> artifacts/pbs30_20261104/main/monitor.log 2>&1'
tmux ls
