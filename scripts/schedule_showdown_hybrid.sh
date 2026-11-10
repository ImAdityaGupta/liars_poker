#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
RUN=artifacts/showdown_rank6_rotation_20261028
if tmux has-session -t showdown_hybrid_insert 2>/dev/null; then
    echo 'Insertion already scheduled'; exit 1
fi
tmux new-session -d -s showdown_hybrid_insert "/venv/main/bin/python -u scripts/insert_showdown_hybrid_after_visit.py >>$RUN/hybrid_insertion.log 2>&1"
# Refresh only the read-only monitor; training keeps its existing deadline.
tmux kill-session -t showdown_r6_monitor
tmux new-session -d -s showdown_r6_monitor "/venv/main/bin/python -u scripts/monitor_showdown_rotation.py --root $RUN --port 18804 >>$RUN/monitor.log 2>&1"
