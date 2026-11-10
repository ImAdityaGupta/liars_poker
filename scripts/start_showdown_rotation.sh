#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
PYTHON=/venv/main/bin/python
RUN=artifacts/showdown_rank6_rotation_20261028
mkdir -p "$RUN"
if tmux has-session -t showdown_r6_rotation 2>/dev/null; then
    echo 'Rotation already has a session; inspect it before relaunching.'
    exit 1
fi
tmux new-session -d -s showdown_r6_rotation "$PYTHON -u scripts/run_showdown_rotation.py --root $RUN --visit-minutes 75 >>$RUN/rotation.log 2>&1"
if tmux has-session -t showdown_r6_monitor 2>/dev/null; then
    tmux kill-session -t showdown_r6_monitor
fi
tmux new-session -d -s showdown_r6_monitor "$PYTHON -u scripts/monitor_showdown_rotation.py --root $RUN --port 18804 >>$RUN/monitor.log 2>&1"
