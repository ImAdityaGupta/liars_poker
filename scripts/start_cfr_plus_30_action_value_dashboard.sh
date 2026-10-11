#!/usr/bin/env bash
set -euo pipefail

session=cfr30_av_dashboard
if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session is already running"
    exit 0
fi

tmux new-session -d -s "$session" /root/liars_poker/.venv/bin/python -u \
    /root/liars_poker/scripts/monitor_cfr_plus_30_action_value_fork.py --port 8779
echo "$session started on VM port 8779"
