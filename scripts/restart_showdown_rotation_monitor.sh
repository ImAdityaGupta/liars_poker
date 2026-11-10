#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
RUN=artifacts/showdown_rank6_rotation_20261028
if tmux has-session -t showdown_r6_monitor 2>/dev/null; then
    tmux kill-session -t showdown_r6_monitor
fi
tmux new-session -d -s showdown_r6_monitor "/venv/main/bin/python -u scripts/monitor_showdown_rotation.py --root $RUN --port 18804 >>$RUN/monitor.log 2>&1"
