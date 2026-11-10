#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
if tmux has-session -t showdown_r6_monitor 2>/dev/null; then
  tmux kill-session -t showdown_r6_monitor
fi
tmux new-session -d -s showdown_r6_monitor "/venv/main/bin/python -u -m liars_poker.eval.neural_run_monitor --run-dir artifacts/showdown_rank6_2v2_2m_20261028 --history-run-dir artifacts/showdown_rank6_2v2_1m_20261028 --target-iteration 4250 --port 18804 >> artifacts/showdown_rank6_2v2_2m_20261028/monitor.log 2>&1"
if tmux has-session -t showdown_r6_2v2_2m 2>/dev/null; then
  echo 'Dashboard restarted; training session is running.'
else
  echo 'Dashboard restarted; no active training session. Check the run summary for completion.'
fi
