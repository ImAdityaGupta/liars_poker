#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/venv/main/bin/python
OUT=artifacts/pbs30_20261104/recipe_screen
mkdir -p "$OUT"
if tmux has-session -t pbs30_recipe_screen 2>/dev/null; then
  echo 'Recipe session already exists'; exit 1
fi
if tmux has-session -t pbs30_corrected_eval 2>/dev/null; then
  echo 'Old evaluator still active; refusing to overlap'; exit 1
fi
$PY -m pytest -q tests/test_pbs30_recipe_screen.py tests/test_pbs30_response_service.py tests/test_pbs30_range_eval.py tests/test_pbs30.py
tmux kill-session -t pbs30_monitor 2>/dev/null || true
tmux new-session -d -s pbs30_monitor "$PY scripts/monitor_pbs30_recipe_screen.py --out $OUT --port 18808 > $OUT/monitor.log 2>&1"
tmux new-session -d -s pbs30_recipe_screen "bash scripts/run_pbs30_recipe_screen_gate.sh > $OUT/run.log 2>&1"
echo 'Recipe screen queued behind GPU correctness gate; monitor on 18808'
