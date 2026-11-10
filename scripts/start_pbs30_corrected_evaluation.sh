#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
if tmux has-session -t pbs30_corrected_eval 2>/dev/null; then
  echo 'Corrected evaluation already has a session; refusing duplicate launch.'
  exit 1
fi
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs30_corrected_evaluation.py tests/test_pbs30_response_service.py tests/test_pbs30_range_eval.py tests/test_pbs30.py
tmux new-session -d -s pbs30_corrected_eval 'cd /root/liars_poker && exec /venv/main/bin/python -u scripts/run_pbs30_corrected_evaluation.py >> artifacts/pbs30_20261104/main/corrected_eval.log 2>&1'
if tmux has-session -t pbs30_monitor 2>/dev/null; then
  tmux kill-session -t pbs30_monitor
fi
tmux new-session -d -s pbs30_monitor 'cd /root/liars_poker && exec /venv/main/bin/python -u scripts/monitor_pbs30.py --port 18808 >> artifacts/pbs30_20261104/main/monitor.log 2>&1'
tmux list-sessions
