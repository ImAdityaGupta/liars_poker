#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=artifacts/cfr69_plateau_forks_20261016
session=cfr69_recent_observer

test -f "$root/D8M/current_policy_observer.json"
if tmux has-session -t cfr69_plateau_train 2>/dev/null; then
    echo "Original trainer session is still running" >&2
    exit 1
fi
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Recent-policy observer is already running" >&2
    exit 1
fi
rm -f "$root/PAUSE"
tmux new-session -d -s "$session" \
    "cd /root/liars_poker && /venv/main/bin/python -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_plateau_fork_arms.json --start-iteration 33000 --resume-each-arm --max-rounds 1 --arm D8M >> '$root/recent_observer.log' 2>&1"
