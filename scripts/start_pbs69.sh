#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=artifacts/pbs69_20261105
mkdir -p "$OUT/main"
if tmux has-session -t pbs69_main 2>/dev/null; then exit 1; fi
/venv/main/bin/python -m pytest -q tests/test_pbs69.py tests/test_pbs30_range_eval.py
tmux new-session -d -s pbs69_monitor "/venv/main/bin/python scripts/monitor_pbs69.py --out $OUT/main --port 18809 > $OUT/monitor.log 2>&1"
tmux new-session -d -s pbs69_main "/venv/main/bin/python -u scripts/run_pbs69.py --hours 10 > $OUT/main/run.log 2>&1"
