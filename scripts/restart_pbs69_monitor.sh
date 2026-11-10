#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
tmux kill-session -t pbs69_monitor
tmux new-session -d -s pbs69_monitor '/venv/main/bin/python scripts/monitor_pbs69.py --out artifacts/pbs69_20261105/main --port 18809 > artifacts/pbs69_20261105/monitor.log 2>&1'
