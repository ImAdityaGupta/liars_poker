#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
PYTHON=/venv/main/bin/python
RUN=artifacts/showdown_rank6_hybrid34_20261029
mkdir -p "$RUN"
if tmux has-session -t showdown_hybrid34 2>/dev/null; then
    echo 'Queue already exists; inspect before relaunching.'
    exit 1
fi
printf '%s\n' '{"allocations":["3v4-hybrid","4v3-hybrid"]}' > "$RUN/active_allocations.json"
printf '%s\n' '{"tune_inference":true}' > "$RUN/efficiency.json"
tmux new-session -d -s showdown_hybrid34 "$PYTHON -u scripts/run_showdown_rotation.py --root $RUN --visit-minutes 60 --preflight-only >>$RUN/rotation.log 2>&1 && $PYTHON -u scripts/run_showdown_rotation.py --root $RUN --visit-minutes 60 >>$RUN/rotation.log 2>&1"
if ! tmux has-session -t showdown_hybrid34_monitor 2>/dev/null; then
    tmux new-session -d -s showdown_hybrid34_monitor "$PYTHON -u scripts/monitor_showdown_rotation.py --root $RUN --port 18805 --games 3v4-hybrid 4v3-hybrid --visit-minutes 60 >>$RUN/monitor.log 2>&1"
fi
