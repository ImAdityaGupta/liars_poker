#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PBS_TERMINAL_BACKEND=${PBS_TERMINAL_BACKEND:-fused}
exec >> artifacts/pbs18_20261103/iterative/overnight.log 2>&1
exec 8> artifacts/pbs18_20261103/overnight_queue.lock
flock -n 8
exec /venv/main/bin/python -u scripts/queue_pbs18_overnight.py
