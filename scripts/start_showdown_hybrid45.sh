#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
PYTHON=/venv/main/bin/python
RUN=artifacts/showdown_rank6_hybrid45_20261031
mkdir -p "$RUN"
if tmux has-session -t showdown_hybrid45 2>/dev/null; then
    echo 'Queue already exists; inspect before relaunching.'
    exit 1
fi
test ! -e "$RUN/active_allocations.json"
printf '%s\n' '{"allocations":["5v4-hybrid","4v5-hybrid"]}' > "$RUN/active_allocations.json"
printf '%s\n' '{"tune_inference":true}' > "$RUN/efficiency.json"
tmux new-session -d -s showdown_hybrid45 "$PYTHON -u scripts/run_showdown_rotation.py --root $RUN --visit-minutes 60 >>$RUN/rotation.log 2>&1"
tmux new-session -d -s showdown_hybrid45_monitor "$PYTHON -u scripts/monitor_showdown_rotation.py --root $RUN --port 18806 --games 5v4-hybrid 4v5-hybrid --visit-minutes 60 >>$RUN/monitor.log 2>&1"
