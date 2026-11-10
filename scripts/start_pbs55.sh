#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=artifacts/pbs55_20261105
mkdir -p "$OUT/main"
test -s "$OUT/tuning.json"
if tmux has-session -t pbs69_main 2>/dev/null; then echo 'Old research trainer still running'; exit 1; fi
if tmux has-session -t pbs55_main 2>/dev/null; then echo '5v5 research already running'; exit 1; fi
/venv/main/bin/python -m pytest -q tests/test_pbs55.py tests/test_pbs_match_controls.py
if ! tmux has-session -t pbs55_monitor 2>/dev/null; then
  tmux new-session -d -s pbs55_monitor "/venv/main/bin/python scripts/monitor_pbs55.py --out $OUT/main --port 18810 > $OUT/monitor.log 2>&1"
fi
tmux new-session -d -s pbs55_main "/venv/main/bin/python -u scripts/run_pbs55.py >> $OUT/main/run.log 2>&1"
